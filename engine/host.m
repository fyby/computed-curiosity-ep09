// host.m: EP09 2D MPM engine host (Objective-C + Metal). Particles and grid on the GPU (float32, fixed-point grid sums, so
// a run is bit-reproducible); terrain distance field, statistics and output on the CPU (double).
// usage: mpm RUN_DIR      (reads RUN_DIR/config.json and RUN_DIR/init.bin; see ../README.md)
// init.bin: per particle float32 x, y, vx, vy, J0 and uint32 material (0 water, 1 slide) = 24 bytes.
// Outputs in RUN_DIR: stats.jsonl (one line per output frame), prof.bin (float32 water column height per profile column per
//   output frame), film/c_<chunk>.bin (output frames inside the film window, 30 per chunk; record = 32-byte header + per particle
//   uint16 qx, uint16 qy, uint8 material, uint8 speed (0.5 m/s units), uint8 local fill (node mass / nominal, %), uint8 0),
//   ckpt/k_<frame>.bin (full state), progress.json, done.json.
// Code style rule: never put code after a '//' on the same line as live code.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  uint32_t n, nx, ny, step;
  float dx, inv_dx, dt, g;
  float x0, y0, K, vmax;
  float mu_s, la_s, alpha_dp, visc;
  float SM, SP, wall_mu, jmin;
  float rho_s, drag_k, fill_spray, pad2;
  float cf_wall, q0, q1, q2;
} Params;
_Static_assert(sizeof(Params) == 112, "params layout");

typedef struct { int64_t step, frame, n, pad; } CkHead;

static void die(NSString* m) { fprintf(stderr, "mpm: %s\n", m.UTF8String); exit(2); }
static double now(void) { return [[NSDate date] timeIntervalSince1970]; }
static NSDictionary* CFG;
static double cfgd(NSString* k, double d) { id v = CFG[k]; return v ? [v doubleValue] : d; }

// signed distance from point to the terrain polyline (positive above the ground)
static void terrain_sd(const double* px, const double* py, int np, double x, double y, double* phi, double* nx, double* ny) {
  double best = 1e30, bx = 0, by = 1;
  for (int k = 0; k + 1 < np; k++) {
    double ax = px[k], ay = py[k], ex = px[k + 1] - ax, ey = py[k + 1] - ay;
    double L2 = ex * ex + ey * ey;
    double t = L2 > 0 ? ((x - ax) * ex + (y - ay) * ey) / L2 : 0;
    if (t < 0) t = 0;
    if (t > 1) t = 1;
    double cx = ax + t * ex, cy = ay + t * ey, dx = x - cx, dy = y - cy;
    double d = sqrt(dx * dx + dy * dy);
    if (d < best) { best = d; bx = dx; by = dy; }
  }
  // inside/outside: compare with the ground height at x (terrain is a height field y = h(x))
  double hx = py[0];
  if (x >= px[np - 1]) hx = py[np - 1];
  for (int k = 0; k + 1 < np; k++) if (x >= px[k] && x <= px[k + 1]) { double t = (px[k + 1] > px[k]) ? (x - px[k]) / (px[k + 1] - px[k]) : 0; hx = py[k] + t * (py[k + 1] - py[k]); break; }
  double s = y >= hx ? 1.0 : -1.0;
  if (best < 1e-9) { *phi = 0; *nx = 0; *ny = 1; return; }
  *phi = s * best; *nx = s * bx / best; *ny = s * by / best;
}

int main(int argc, const char** argv) {
  @autoreleasepool {
    if (argc < 2) die(@"usage: mpm RUN_DIR");
    NSString* dir = [NSString stringWithUTF8String:argv[1]];
    NSString* eng = [[NSString stringWithUTF8String:argv[0]] stringByDeletingLastPathComponent];
    NSData* cj = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"config.json"]];
    if (!cj) die(@"no config.json");
    CFG = [NSJSONSerialization JSONObjectWithData:cj options:0 error:nil];
    Params B; memset(&B, 0, sizeof B);
    B.n = (uint32_t)cfgd(@"n", 0); B.nx = (uint32_t)cfgd(@"nx", 0); B.ny = (uint32_t)cfgd(@"ny", 0);
    B.dx = cfgd(@"dx", 2); B.inv_dx = 1.0 / B.dx; B.dt = cfgd(@"dt", 1e-3); B.g = cfgd(@"g", 9.81);
    B.x0 = cfgd(@"x0", 0); B.y0 = cfgd(@"y0", 0); B.K = cfgd(@"K", 9e4); B.vmax = cfgd(@"vmax", 300);
    double E = cfgd(@"E_s", 1e5), nu = cfgd(@"nu_s", 0.3), phi_f = cfgd(@"phi_s", 35) * M_PI / 180;
    B.mu_s = E / (2 * (1 + nu)); B.la_s = E * nu / ((1 + nu) * (1 - 2 * nu));
    double sp = sin(phi_f); B.alpha_dp = sqrt(2.0 / 3.0) * 2 * sp / (3 - sp);
    B.visc = cfgd(@"visc", 0); B.SM = cfgd(@"SM", 1 << 20); B.SP = cfgd(@"SP", 1 << 14);
    B.wall_mu = cfgd(@"wall_mu", 0); B.jmin = cfgd(@"jmin", 0.6); B.rho_s = cfgd(@"rho_s", 1.61); B.drag_k = cfgd(@"drag_k", 0); B.fill_spray = cfgd(@"fill_spray", 0.35); B.pad2 = cfgd(@"mu_below_y", 1e9);
    { double n_m = cfgd(@"manning", 0); B.cf_wall = B.g * n_m * n_m / cbrt(cfgd(@"manning_h", 10.0)); }
    B.q0 = cfgd(@"smag_cs", 0);
    const uint32_t N = B.n, G = B.nx * B.ny;
    const int spf = (int)cfgd(@"steps_per_frame", 20);
    const int64_t nframes = (int64_t)cfgd(@"frames", 60);
    const double fps = cfgd(@"fps", 30);
    const int ck_every = (int)cfgd(@"ckpt_every", 0);
    const int64_t film0 = (int64_t)cfgd(@"film_f0", -1), film1 = (int64_t)cfgd(@"film_f1", -1);
    const int64_t fchunk = (int64_t)cfgd(@"film_chunk", 30);
    const double fq = cfgd(@"film_q", 0.06), fqx0 = cfgd(@"film_x0", B.x0), fqy0 = cfgd(@"film_y0", B.y0);
    const double vol_w = cfgd(@"vol_w", B.dx * B.dx / 4), ppc = cfgd(@"ppc", 4);
    // run-up line (far slope): toe at (rx, 0), angle rb (deg)
    const double rx = cfgd(@"runup_x", 0), rb = cfgd(@"runup_beta", 45) * M_PI / 180;
    const double cb = cos(rb), sb = sin(rb);
    NSArray* gauges = CFG[@"gauges"] ?: @[];
    const double px0 = cfgd(@"prof_x0", 0), px1 = cfgd(@"prof_x1", 0), pdx = cfgd(@"prof_dx", 4);
    const int nprof = px1 > px0 ? (int)floor((px1 - px0) / pdx) : 0;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:[eng stringByAppendingPathComponent:@"mpm.metal"] encoding:NSUTF8StringEncoding error:&err];
    if (!src) die(@"no mpm.metal next to the binary");
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) die([NSString stringWithFormat:@"metal compile: %@", err]);
    NSMutableDictionary* PS = [NSMutableDictionary new];
    for (NSString* k in @[@"k_clear", @"k_p2g", @"k_grid", @"k_g2p"]) {
      id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:k] error:&err];
      if (!ps) die([NSString stringWithFormat:@"pipeline %@: %@", k, err]);
      PS[k] = ps;
    }
    MTLResourceOptions SH = MTLResourceStorageModeShared;
    id<MTLBuffer> bX = [dev newBufferWithLength:8 * N options:SH], bV = [dev newBufferWithLength:8 * N options:SH];
    id<MTLBuffer> bC = [dev newBufferWithLength:16 * N options:SH], bF = [dev newBufferWithLength:16 * N options:SH];
    id<MTLBuffer> bM = [dev newBufferWithLength:4 * N options:SH], bPm = [dev newBufferWithLength:4 * N options:SH];
    id<MTLBuffer> bgm = [dev newBufferWithLength:4 * G options:SH], bgx = [dev newBufferWithLength:4 * G options:SH], bgy = [dev newBufferWithLength:4 * G options:SH];
    id<MTLBuffer> bgv = [dev newBufferWithLength:8 * G options:SH], bT = [dev newBufferWithLength:16 * G options:SH];
    id<MTLBuffer> bcl = [dev newBufferWithLength:4 options:SH], bgs = [dev newBufferWithLength:4 * G options:SH];
    memset(bcl.contents, 0, 4);
    float* X = bX.contents; float* V = bV.contents; float* Cm = bC.contents; float* Fm = bF.contents;
    uint32_t* M = bM.contents; float* Pm = bPm.contents;

    // terrain distance field
    {
      NSArray* tp = CFG[@"terrain"];
      int np = (int)tp.count;
      double* tx = malloc(sizeof(double) * np); double* ty = malloc(sizeof(double) * np);
      for (int k = 0; k < np; k++) { tx[k] = [tp[k][0] doubleValue]; ty[k] = [tp[k][1] doubleValue]; }
      float* T = bT.contents;
      dispatch_apply(B.ny, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
        for (uint32_t i = 0; i < B.nx; i++) {
          double phi, nx_, ny_;
          terrain_sd(tx, ty, np, B.x0 + i * B.dx, B.y0 + j * B.dx, &phi, &nx_, &ny_);
          float* t = T + 4 * (j * B.nx + i);
          t[0] = phi; t[1] = nx_; t[2] = ny_; t[3] = 0;
        }
      });
      free(tx); free(ty);
    }

    NSFileManager* fm = [NSFileManager defaultManager];
    for (NSString* d in @[@"film", @"ckpt"]) [fm createDirectoryAtPath:[dir stringByAppendingPathComponent:d] withIntermediateDirectories:YES attributes:nil error:nil];
    int64_t frame0 = 0, step0 = 0;
    NSString* ck = nil;
    {
      NSArray* cks = [[fm contentsOfDirectoryAtPath:[dir stringByAppendingPathComponent:@"ckpt"] error:nil] sortedArrayUsingSelector:@selector(compare:)];
      int64_t lim = (int64_t)cfgd(@"resume_max_frame", 1e18);
      for (NSString* f in cks) if ([f hasPrefix:@"k_"] && [f hasSuffix:@".bin"]) {
        int64_t fr = [[f substringWithRange:NSMakeRange(2, f.length - 6)] longLongValue];
        if (fr <= nframes && fr <= lim) ck = [[dir stringByAppendingPathComponent:@"ckpt"] stringByAppendingPathComponent:f];
      }
    }
    const size_t PB = 8 + 8 + 16 + 16 + 4 + 4;
    if (ck) {
      NSData* d = [NSData dataWithContentsOfFile:ck];
      if (!d || d.length != sizeof(CkHead) + PB * (size_t)N) die([@"bad checkpoint " stringByAppendingString:ck]);
      CkHead hd; memcpy(&hd, d.bytes, sizeof hd);
      if (hd.n != N) die(@"checkpoint N mismatch");
      frame0 = hd.frame; step0 = hd.step;
      const char* q = (const char*)d.bytes + sizeof hd;
      memcpy(X, q, 8 * N); q += 8 * N; memcpy(V, q, 8 * N); q += 8 * N; memcpy(Cm, q, 16 * N); q += 16 * N;
      memcpy(Fm, q, 16 * N); q += 16 * N; memcpy(M, q, 4 * N); q += 4 * N; memcpy(Pm, q, 4 * N);
      fprintf(stderr, "mpm: resume %s at frame %lld\n", ck.UTF8String, (long long)frame0);
    } else {
      NSData* d = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"init.bin"]];
      if (!d || d.length != 24 * (size_t)N) die(@"init.bin must be 24 bytes per particle");
      const float* q = d.bytes;
      for (uint32_t p = 0; p < N; p++) {
        X[2 * p] = q[6 * p]; X[2 * p + 1] = q[6 * p + 1]; V[2 * p] = q[6 * p + 2]; V[2 * p + 1] = q[6 * p + 3];
        uint32_t m; memcpy(&m, &q[6 * p + 5], 4);
        M[p] = m;
        memset(&Cm[4 * p], 0, 16);
        if (m == 0) { Fm[4 * p] = q[6 * p + 4]; Fm[4 * p + 1] = 0; Fm[4 * p + 2] = 0; Fm[4 * p + 3] = 0; Pm[p] = vol_w; }
        else { Fm[4 * p] = 1; Fm[4 * p + 1] = 0; Fm[4 * p + 2] = 0; Fm[4 * p + 3] = 1; Pm[p] = vol_w * B.rho_s; }
      }
    }
    NSString* statsPath = [dir stringByAppendingPathComponent:@"stats.jsonl"];
    NSString* profPath = [dir stringByAppendingPathComponent:@"prof.bin"];
    if (frame0 == 0) { [@"" writeToFile:statsPath atomically:NO encoding:NSUTF8StringEncoding error:nil]; [[NSData data] writeToFile:profPath atomically:NO]; }
    else {
      // truncate stats/prof to the checkpoint frame (resume after a crash)
      NSString* s = [NSString stringWithContentsOfFile:statsPath encoding:NSUTF8StringEncoding error:nil] ?: @"";
      NSArray* lines = [s componentsSeparatedByString:@"\n"];
      NSMutableString* keep = [NSMutableString new];
      for (NSUInteger k = 0; k < lines.count && (int64_t)k <= frame0; k++) if ([lines[k] length]) [keep appendFormat:@"%@\n", lines[k]];
      [keep writeToFile:statsPath atomically:NO encoding:NSUTF8StringEncoding error:nil];
      NSData* pd = [NSData dataWithContentsOfFile:profPath];
      size_t want = (size_t)(frame0 + 1) * nprof * 8;
      if (pd.length > want) [[pd subdataWithRange:NSMakeRange(0, want)] writeToFile:profPath atomically:NO];
    }
    FILE* fs = fopen(statsPath.UTF8String, "a");
    FILE* fp = fopen(profPath.UTF8String, "ab");
    id<MTLCommandQueue> q = [dev newCommandQueue];
    double t0w = now();
    const double nominal = ppc * vol_w * 1.0;
    int nb = (int)ceil((cfgd(@"runup_smax", 1500)) / (2 * B.dx));
    int* bins1 = calloc(nb, sizeof(int));
    double runup_max = -1e9, runup_tmax = 0, spray_max = -1e9;
    float* prof = calloc(nprof > 0 ? 2 * nprof : 2, sizeof(float));
    int64_t step = step0;

    // fill the grid mass once before the first record (film fill bytes of the first frame)
    {
      Params P = B; P.step = (uint32_t)step;
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setComputePipelineState:PS[@"k_clear"]]; [en setBuffer:bgm offset:0 atIndex:0]; [en setBuffer:bgx offset:0 atIndex:1];
      [en setBuffer:bgy offset:0 atIndex:2]; [en setBytes:&P length:sizeof P atIndex:3]; [en setBuffer:bgs offset:0 atIndex:4];
      [en dispatchThreads:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [en setComputePipelineState:PS[@"k_p2g"]];
      [en setBuffer:bX offset:0 atIndex:0]; [en setBuffer:bV offset:0 atIndex:1]; [en setBuffer:bC offset:0 atIndex:2]; [en setBuffer:bF offset:0 atIndex:3];
      [en setBuffer:bM offset:0 atIndex:4]; [en setBuffer:bPm offset:0 atIndex:5]; [en setBuffer:bgm offset:0 atIndex:6]; [en setBuffer:bgx offset:0 atIndex:7];
      [en setBuffer:bgy offset:0 atIndex:8]; [en setBytes:&P length:sizeof P atIndex:9]; [en setBuffer:bgs offset:0 atIndex:10];
      [en dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    for (int64_t fr = frame0; fr <= nframes; fr++) {
      // ---------------- statistics of the current state (frame fr)
      const int resumed_here = (fr == frame0 && frame0 > 0);
      {
        const double t = fr / fps;
        memset(bins1, 0, sizeof(int) * nb);
        double sprayH = -1e9, kew = 0, kes = 0, pew = 0, pes = 0, sx = 0, sy = 0, svx = 0, svy = 0, ms = 0, front = -1e9, vmaxp = 0;
        double jsum = 0; int64_t jn = 0, nabove = 0, ns = 0, nsub = 0;
        int ng = (int)gauges.count;
        double gcount[16] = {0}, gtop[16];
        const int GOC = (int)ceil(1400 / B.dx);
        static uint8_t* goc = NULL;
        if (!goc) goc = malloc(16 * GOC);
        memset(goc, 0, 16 * GOC);
        for (int k = 0; k < 16; k++) gtop[k] = -1e9;
        const double bedy = -cfgd(@"h", 122);
        if (nprof) memset(prof, 0, sizeof(float) * 2 * nprof);
        for (uint32_t p = 0; p < N; p++) {
          double x = X[2 * p], y = X[2 * p + 1], vx = V[2 * p], vy = V[2 * p + 1], m = Pm[p];
          double v2 = vx * vx + vy * vy;
          if (v2 > vmaxp) vmaxp = v2;
          if (M[p] == 0) {
            kew += 0.5 * m * v2; pew += m * B.g * y;
            if (y < -1) { jsum += Fm[4 * p]; jn++; }
            if (y > 0) nabove++;
            double s = (x - rx) * cb + y * sb, d = -(x - rx) * sb + y * cb;
            if (d < 12.0 && d > -2 * B.dx && s > 0) {
              int b = (int)(s / (2 * B.dx));
              if (b < nb) bins1[b]++;
              if (y > sprayH) sprayH = y;
            }
            for (int k = 0; k < ng && k < 16; k++) {
              double gx = [gauges[k] doubleValue];
              if (fabs(x - gx) < B.dx) { gcount[k] += 1; int c = (int)floor((y - B.y0) / B.dx); if (c >= 0 && c < GOC) goc[k * GOC + c] = 1; }
            }
            if (nprof) { int c = (int)floor((x - px0) / pdx); if (c >= 0 && c < nprof) prof[c] += m; }
          } else {
            for (int k = 0; k < ng && k < 16; k++) {
              double gx = [gauges[k] doubleValue];
              if (fabs(x - gx) < B.dx) { int c = (int)floor((y - B.y0) / B.dx); if (c >= 0 && c < GOC) goc[k * GOC + c] = 1; }
            }
            kes += 0.5 * m * v2; pes += m * B.g * y; ns++;
            if (nprof) { int c = (int)floor((x - px0) / pdx); if (c >= 0 && c < nprof) prof[nprof + c] += m / B.rho_s; }
            sx += m * x; sy += m * y; svx += m * vx; svy += m * vy; ms += m;
            if (y < 0) nsub++;
            double along = x * cos(cfgd(@"slide_alpha", 45) * M_PI / 180) - y * sin(cfgd(@"slide_alpha", 45) * M_PI / 180);
            if (along > front) front = along;
          }
        }
        if (nprof) { for (int c = 0; c < 2 * nprof; c++) prof[c] /= pdx; if (!resumed_here) fwrite(prof, 4, 2 * nprof, fp); }
        for (int k = 0; k < ng && k < 16; k++) {
          int c = (int)floor((bedy - B.y0) / B.dx) + 1;
          while (c < GOC && (goc[k * GOC + c] || goc[k * GOC + c + 1] || (c + 2 < GOC && goc[k * GOC + c + 2]))) c++;
          gtop[k] = B.y0 + c * B.dx;
        }
        // run-up thresholds: water layer thickness (m) on the far slope, per 2 dx along the slope, within 12 m of the ground
        const double binA = 2 * B.dx;
        int thr = (int)ceil(cfgd(@"runup_thick", 2.0) * binA / vol_w);
        double runup = -1e9, runup_lo = -1e9, runup_hi = -1e9;
        for (int b = 0; b < nb; b++) {
          double h = (b + 1) * 2 * B.dx * sb;
          if (bins1[b] >= thr && h > runup) runup = h;
          if (bins1[b] >= thr / 2 && bins1[b] >= 1 && h > runup_lo) runup_lo = h;
          if (bins1[b] >= thr * 3 && h > runup_hi) runup_hi = h;
        }
        if (runup > runup_max) { runup_max = runup; runup_tmax = t; }
        if (sprayH > spray_max) spray_max = sprayH;
        NSMutableString* gs = [NSMutableString stringWithString:@"["];
        for (int k = 0; k < ng && k < 16; k++) {
          double depth = gcount[k] * vol_w / (2 * B.dx);
          [gs appendFormat:@"%s[%.3f,%.3f]", k ? "," : "", depth, gtop[k]];
        }
        [gs appendString:@"]"];
        uint32_t ncl = *(uint32_t*)bcl.contents;
        if (!resumed_here) fprintf(fs, "{\"f\":%lld,\"t\":%.4f,\"step\":%lld,\"runup\":%.3f,\"runup_lo\":%.3f,\"runup_hi\":%.3f,\"spray\":%.3f,\"gauges\":%s,"
                    "\"ke_w\":%.6e,\"ke_s\":%.6e,\"pe_w\":%.6e,\"pe_s\":%.6e,\"slide_cx\":%.3f,\"slide_cy\":%.3f,\"slide_vx\":%.4f,\"slide_vy\":%.4f,"
                    "\"slide_front\":%.3f,\"slide_sub\":%.5f,\"vmax\":%.3f,\"jmean\":%.6f,\"n_above\":%lld,\"nclamp\":%u}\n",
                (long long)fr, t, (long long)step, runup, runup_lo, runup_hi, sprayH, gs.UTF8String, kew, kes, pew, pes,
                ms > 0 ? sx / ms : 0, ms > 0 ? sy / ms : 0, ms > 0 ? svx / ms : 0, ms > 0 ? svy / ms : 0, front,
                ns ? (double)nsub / ns : 0, sqrt(vmaxp), jn ? jsum / jn : 1, (long long)nabove, ncl);
        fflush(fs); fflush(fp);
        // ---------------- film record
        if (film0 >= 0 && fr >= film0 && fr <= film1) {
          int64_t ci = (fr - film0) / fchunk;
          NSString* cp = [[dir stringByAppendingPathComponent:@"film"] stringByAppendingPathComponent:[NSString stringWithFormat:@"c_%05lld.bin", (long long)ci]];
          FILE* ff = fopen(cp.UTF8String, (fr - film0) % fchunk == 0 ? "wb" : "ab");
          int64_t hd[4] = {fr, (int64_t)N, 0, 0};
          double tt = t; memcpy(&hd[2], &tt, 8);
          fwrite(hd, 8, 4, ff);
          uint8_t* rec = malloc(8 * (size_t)N);
          const int* gmi = bgm.contents;
          for (uint32_t p = 0; p < N; p++) {
            double qx = (X[2 * p] - fqx0) / fq, qy = (X[2 * p + 1] - fqy0) / fq;
            uint16_t ux = (uint16_t)fmin(65535, fmax(0, round(qx))), uy = (uint16_t)fmin(65535, fmax(0, round(qy)));
            double v = sqrt(V[2 * p] * V[2 * p] + V[2 * p + 1] * V[2 * p + 1]);
            int gi = (int)floor((X[2 * p] - B.x0) * B.inv_dx + 0.5), gj = (int)floor((X[2 * p + 1] - B.y0) * B.inv_dx + 0.5);
            double fill = 0;
            if (gi >= 0 && gj >= 0 && gi < (int)B.nx && gj < (int)B.ny) fill = gmi[gj * B.nx + gi] / B.SM / (nominal * (M[p] ? B.rho_s : 1.0));
            memcpy(rec + 8 * p, &ux, 2); memcpy(rec + 8 * p + 2, &uy, 2);
            rec[8 * p + 4] = (uint8_t)M[p]; rec[8 * p + 5] = (uint8_t)fmin(255, round(v * 2));
            rec[8 * p + 6] = (uint8_t)fmin(255, round(fill * 100)); rec[8 * p + 7] = 0;
          }
          fwrite(rec, 8, N, ff); free(rec); fclose(ff);
        }
      }
      // ---------------- checkpoint
      if (ck_every > 0 && fr % ck_every == 0 && fr > frame0) {
        NSString* cp = [[dir stringByAppendingPathComponent:@"ckpt"] stringByAppendingPathComponent:[NSString stringWithFormat:@"k_%06lld.bin", (long long)fr]];
        NSMutableData* d = [NSMutableData dataWithLength:sizeof(CkHead)];
        CkHead hd = {step, fr, N, 0}; memcpy(d.mutableBytes, &hd, sizeof hd);
        [d appendBytes:X length:8 * N]; [d appendBytes:V length:8 * N]; [d appendBytes:Cm length:16 * N];
        [d appendBytes:Fm length:16 * N]; [d appendBytes:M length:4 * N]; [d appendBytes:Pm length:4 * N];
        [d writeToFile:cp atomically:YES];
      }
      if (fr == nframes) break;
      // ---------------- advance one output frame
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      for (int s = 0; s < spf; s++) {
        Params P = B; P.step = (uint32_t)step;
        [en setComputePipelineState:PS[@"k_clear"]]; [en setBuffer:bgm offset:0 atIndex:0]; [en setBuffer:bgx offset:0 atIndex:1];
        [en setBuffer:bgy offset:0 atIndex:2]; [en setBytes:&P length:sizeof P atIndex:3]; [en setBuffer:bgs offset:0 atIndex:4];
        [en dispatchThreads:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [en setComputePipelineState:PS[@"k_p2g"]];
        [en setBuffer:bX offset:0 atIndex:0]; [en setBuffer:bV offset:0 atIndex:1]; [en setBuffer:bC offset:0 atIndex:2]; [en setBuffer:bF offset:0 atIndex:3];
        [en setBuffer:bM offset:0 atIndex:4]; [en setBuffer:bPm offset:0 atIndex:5]; [en setBuffer:bgm offset:0 atIndex:6]; [en setBuffer:bgx offset:0 atIndex:7];
        [en setBuffer:bgy offset:0 atIndex:8]; [en setBytes:&P length:sizeof P atIndex:9]; [en setBuffer:bgs offset:0 atIndex:10];
        [en dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [en setComputePipelineState:PS[@"k_grid"]];
        [en setBuffer:bgm offset:0 atIndex:0]; [en setBuffer:bgx offset:0 atIndex:1]; [en setBuffer:bgy offset:0 atIndex:2]; [en setBuffer:bgv offset:0 atIndex:3];
        [en setBuffer:bT offset:0 atIndex:4]; [en setBuffer:bcl offset:0 atIndex:5]; [en setBytes:&P length:sizeof P atIndex:6]; [en setBuffer:bgs offset:0 atIndex:7];
        [en dispatchThreads:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [en setComputePipelineState:PS[@"k_g2p"]];
        [en setBuffer:bX offset:0 atIndex:0]; [en setBuffer:bV offset:0 atIndex:1]; [en setBuffer:bC offset:0 atIndex:2]; [en setBuffer:bF offset:0 atIndex:3];
        [en setBuffer:bM offset:0 atIndex:4]; [en setBuffer:bgv offset:0 atIndex:5]; [en setBuffer:bT offset:0 atIndex:6]; [en setBytes:&P length:sizeof P atIndex:7]; [en setBuffer:bgm offset:0 atIndex:8];
        [en dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
        step++;
      }
      [en endEncoding];
      [cb commit]; [cb waitUntilCompleted];
      if (cb.error) die([NSString stringWithFormat:@"gpu: %@", cb.error]);
      if (fr % 30 == 0) {
        NSString* pr = [NSString stringWithFormat:@"{\"frame\":%lld,\"frames\":%lld,\"wall\":%.1f}", (long long)fr, (long long)nframes, now() - t0w];
        [pr writeToFile:[dir stringByAppendingPathComponent:@"progress.json"] atomically:YES encoding:NSUTF8StringEncoding error:nil];
      }
    }
    fclose(fs); fclose(fp);
    NSString* dn = [NSString stringWithFormat:@"{\"frames\":%lld,\"steps\":%lld,\"wall_s\":%.2f,\"runup_max_this_segment\":%.3f,\"t_runup_max\":%.4f,\"spray_max\":%.3f,\"nclamp\":%u}",
                    (long long)nframes, (long long)step, now() - t0w, runup_max, runup_tmax, spray_max, *(uint32_t*)bcl.contents];
    [dn writeToFile:[dir stringByAppendingPathComponent:@"done.json"] atomically:YES encoding:NSUTF8StringEncoding error:nil];
    fprintf(stderr, "mpm: done %s\n", dn.UTF8String);
  }
  return 0;
}
