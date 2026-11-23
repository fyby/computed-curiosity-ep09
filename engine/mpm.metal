// mpm.metal: EP09 2D MLS-MPM kernels (water + granular slide on one background grid), compiled at run time by host.m,
// fast math OFF. One step = clear grid -> P2G (particle to grid, fixed-point integer atomics: order independent, so a run is
// bit-reproducible) -> grid update (gravity, terrain boundary) -> G2P (grid to particle, APIC, advect, constitutive update).
// Units: metres, seconds, tonnes (water density 1 t/m^3), stress in kPa.
// Water: weakly compressible, Tait equation of state p = K/7 (J^-7 - 1) for J < 1, no tension (J is clamped at 1, so the
// water can tear apart into spray and leave cavities). Slide: granular (Drucker-Prager, Hencky strain, Klar et al. 2016).
// Code style rule: never put code after a '//' on the same line as live code.
#include <metal_stdlib>
using namespace metal;

struct Params {
  uint n; uint nx; uint ny; uint step;
  float dx; float inv_dx; float dt; float g;
  float x0; float y0; float K; float vmax;
  float mu_s; float la_s; float alpha_dp; float visc;
  float SM; float SP; float wall_mu; float jmin;
  float rho_s; float drag_k; float fill_spray; float pad2;
  float cf_wall; float q0; float q1; float q2;
};

// quadratic B-spline weights
inline void bsp(float fx, thread float* w) {
  w[0] = 0.5f * (1.5f - fx) * (1.5f - fx);
  w[1] = 0.75f - (fx - 1.0f) * (fx - 1.0f);
  w[2] = 0.5f * (fx - 0.5f) * (fx - 0.5f);
}

kernel void k_clear(device atomic_int* gm [[buffer(0)]], device atomic_int* gpx [[buffer(1)]], device atomic_int* gpy [[buffer(2)]],
                    constant Params& P [[buffer(3)]], device atomic_int* gms [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= P.nx * P.ny) return;
  atomic_store_explicit(&gm[i], 0, memory_order_relaxed);
  atomic_store_explicit(&gpx[i], 0, memory_order_relaxed);
  atomic_store_explicit(&gpy[i], 0, memory_order_relaxed);
  atomic_store_explicit(&gms[i], 0, memory_order_relaxed);
}

// 2x2 symmetric eigen / SVD helpers for the granular model
inline void svd2(float2x2 F, thread float2x2& U, thread float2& sig, thread float2x2& V) {
  // polar decomposition F = R S, then S = V diag V^T
  float a = F[0][0] + F[1][1], b = F[0][1] - F[1][0];
  float r = sqrt(a * a + b * b);
  float c = r > 1e-12f ? a / r : 1.0f, s = r > 1e-12f ? b / r : 0.0f;
  float2x2 R = float2x2(float2(c, s), float2(-s, c));
  float2x2 S = transpose(R) * F;
  float s00 = S[0][0], s11 = S[1][1], s01 = 0.5f * (S[1][0] + S[0][1]);
  float th = 0.5f * atan2(2.0f * s01, s00 - s11);
  float cc = cos(th), ss = sin(th);
  float e0 = cc * cc * s00 + 2.0f * cc * ss * s01 + ss * ss * s11;
  float e1 = ss * ss * s00 - 2.0f * cc * ss * s01 + cc * cc * s11;
  V = float2x2(float2(cc, ss), float2(-ss, cc));
  sig = float2(e0, e1);
  U = R * V;
}

kernel void k_p2g(device const float2* X [[buffer(0)]], device const float2* Vv [[buffer(1)]], device const float4* Cm [[buffer(2)]],
                  device const float4* Fm [[buffer(3)]], device const uint* mat [[buffer(4)]], device const float* pm [[buffer(5)]],
                  device atomic_int* gm [[buffer(6)]], device atomic_int* gpx [[buffer(7)]], device atomic_int* gpy [[buffer(8)]],
                  constant Params& P [[buffer(9)]], device atomic_int* gms [[buffer(10)]], uint p [[thread_position_in_grid]]) {
  if (p >= P.n) return;
  uint m = mat[p];
  if (m > 1u) return;
  float2 x = X[p], v = Vv[p];
  float4 c4 = Cm[p];
  float2x2 C = float2x2(float2(c4.x, c4.z), float2(c4.y, c4.w));
  float mass = pm[p];
  float vol0 = mass / (m == 0u ? 1.0f : P.rho_s);
  float2x2 tau = float2x2(0.0f);
  if (m == 0u) {
    float J = Fm[p].x;
    float pr = J < 1.0f ? P.K / 7.0f * (pow(J, -7.0f) - 1.0f) : 0.0f;
    tau = float2x2(float2(-pr * J, 0.0f), float2(0.0f, -pr * J));
    float2x2 D = 0.5f * (C + transpose(C));
    tau += P.visc * J * D * 2.0f;
    // Smagorinsky eddy viscosity (turbulence closure): mu_t = rho (Cs dx)^2 |S|, |S| = sqrt(2 D:D)
    if (P.q0 > 0.0f) {
      float S2 = 2.0f * (D[0][0] * D[0][0] + D[1][1] * D[1][1] + 2.0f * D[0][1] * D[0][1]);
      float mut = (P.q0 * P.dx) * (P.q0 * P.dx) * sqrt(S2);
      tau += 2.0f * mut * J * D;
    }
  } else {
    float4 f4 = Fm[p];
    float2x2 F = float2x2(float2(f4.x, f4.z), float2(f4.y, f4.w));
    float2x2 U, V; float2 sig;
    svd2(F, U, sig, V);
    float2 eps = log(max(sig, float2(1e-6f)));
    float tr = eps.x + eps.y;
    float2 st = 2.0f * P.mu_s * eps + P.la_s * tr;
    tau = U * float2x2(float2(st.x, 0.0f), float2(0.0f, st.y)) * transpose(U);
  }
  float k4 = 4.0f * P.inv_dx * P.inv_dx;
  float2x2 aff = (-P.dt * vol0 * k4) * tau + mass * C;
  float2 g = (x - float2(P.x0, P.y0)) * P.inv_dx;
  int2 base = int2(floor(g - 0.5f));
  float2 fx = g - float2(base);
  float wx[3], wy[3];
  bsp(fx.x, wx); bsp(fx.y, wy);
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
    int gx = base.x + i, gy = base.y + j;
    if (gx < 0 || gy < 0 || gx >= int(P.nx) || gy >= int(P.ny)) continue;
    float w = wx[i] * wy[j];
    float2 dpos = (float2(float(i), float(j)) - fx) * P.dx;
    float2 mom = w * (mass * v + aff * dpos);
    uint idx = uint(gy) * P.nx + uint(gx);
    int im = int(rint(w * mass * P.SM));
    atomic_fetch_add_explicit(&gm[idx], im, memory_order_relaxed);
    if (m == 1u) atomic_fetch_add_explicit(&gms[idx], im, memory_order_relaxed);
    atomic_fetch_add_explicit(&gpx[idx], int(rint(mom.x * P.SP)), memory_order_relaxed);
    atomic_fetch_add_explicit(&gpy[idx], int(rint(mom.y * P.SP)), memory_order_relaxed);
  }
}

// terrain: per node signed distance phi (m, > 0 in the open) and outward normal
kernel void k_grid(device const int* gm [[buffer(0)]], device const int* gpx [[buffer(1)]], device const int* gpy [[buffer(2)]],
                   device float2* gv [[buffer(3)]], device const float4* terr [[buffer(4)]], device atomic_uint* nclamp [[buffer(5)]],
                   constant Params& P [[buffer(6)]], device const int* gms [[buffer(7)]], uint i [[thread_position_in_grid]]) {
  if (i >= P.nx * P.ny) return;
  int im = gm[i];
  if (im <= 0) { gv[i] = float2(0.0f); return; }
  float mass = float(im) / P.SM;
  float2 v = float2(float(gpx[i]), float(gpy[i])) / P.SP / mass;
  v.y -= P.dt * P.g;
  float4 t = terr[i];
  float phi = t.x; float2 nrm = float2(t.y, t.z);
  if (phi < P.dx) {
    float vn = dot(v, nrm);
    if (vn < 0.0f) {
      float2 vt = v - vn * nrm;
      float lt = length(vt);
      float ynode = P.y0 + float(i / P.nx) * P.dx;
      float mu = ynode < P.pad2 ? P.wall_mu * float(gms[i]) / float(im) : 0.0f;
      if (mu > 0.0f && lt > 0.0f) vt *= max(0.0f, 1.0f - mu * (-vn) / lt);
      v = vt;
    }
    // bed friction for water (quadratic, Manning-like): wall stress rho cf |v| v on the node next to the ground
    if (P.cf_wall > 0.0f) {
      float vn2 = dot(v, nrm);
      float2 vt2 = v - vn2 * nrm;
      float l2 = length(vt2);
      float wf = 1.0f - float(gms[i]) / float(im);
      vt2 /= (1.0f + wf * P.cf_wall * l2 * P.dt / P.dx);
      v = vt2 + vn2 * nrm;
    }
  }
  uint gx = i % P.nx, gy = i / P.nx;
  if (gx < 3u && v.x < 0.0f) v.x = 0.0f;
  if (gx >= P.nx - 3u && v.x > 0.0f) v.x = 0.0f;
  if (gy < 3u && v.y < 0.0f) v.y = 0.0f;
  if (gy >= P.ny - 3u && v.y > 0.0f) v.y = 0.0f;
  float sp = length(v);
  if (sp > P.vmax) { v *= P.vmax / sp; atomic_fetch_add_explicit(&nclamp[0], 1u, memory_order_relaxed); }
  gv[i] = v;
}

inline float4 terr_at(device const float4* terr, float2 g, constant Params& P) {
  int2 b = int2(floor(g));
  b = clamp(b, int2(0), int2(int(P.nx) - 2, int(P.ny) - 2));
  float2 f = clamp(g - float2(b), 0.0f, 1.0f);
  float4 t00 = terr[uint(b.y) * P.nx + uint(b.x)], t10 = terr[uint(b.y) * P.nx + uint(b.x + 1)];
  float4 t01 = terr[uint(b.y + 1) * P.nx + uint(b.x)], t11 = terr[uint(b.y + 1) * P.nx + uint(b.x + 1)];
  return mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);
}

kernel void k_g2p(device float2* X [[buffer(0)]], device float2* Vv [[buffer(1)]], device float4* Cm [[buffer(2)]],
                  device float4* Fm [[buffer(3)]], device const uint* mat [[buffer(4)]], device const float2* gv [[buffer(5)]],
                  device const float4* terr [[buffer(6)]], constant Params& P [[buffer(7)]], device const int* gm [[buffer(8)]],
                  uint p [[thread_position_in_grid]]) {
  if (p >= P.n) return;
  uint m = mat[p];
  if (m > 1u) return;
  float2 x = X[p];
  float2 g = (x - float2(P.x0, P.y0)) * P.inv_dx;
  int2 base = int2(floor(g - 0.5f));
  float2 fx = g - float2(base);
  float wx[3], wy[3];
  bsp(fx.x, wx); bsp(fx.y, wy);
  float2 nv = float2(0.0f);
  float2x2 nC = float2x2(0.0f);
  float gmass = 0.0f;
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
    int gx = clamp(base.x + i, 0, int(P.nx) - 1), gy = clamp(base.y + j, 0, int(P.ny) - 1);
    float w = wx[i] * wy[j];
    float2 dpos = (float2(float(i), float(j)) - fx);
    float2 gvel = gv[uint(gy) * P.nx + uint(gx)];
    gmass += w * float(gm[uint(gy) * P.nx + uint(gx)]);
    nv += w * gvel;
    nC += (4.0f * P.inv_dx * w) * float2x2(gvel * dpos.x, gvel * dpos.y);
  }
  // air drag on spray (model choice): water particles whose surrounding grid mass is below fill_spray of a full cell
  if (m == 0u && P.drag_k > 0.0f && gmass / P.SM < P.fill_spray * P.dx * P.dx) {
    float sp = length(nv);
    nv *= 1.0f / (1.0f + P.drag_k * sp * P.dt);
  }
  x += P.dt * nv;
  // keep particles out of the rock: push back along the terrain normal, remove the inward velocity
  float4 t = terr_at(terr, (x - float2(P.x0, P.y0)) * P.inv_dx, P);
  if (t.x < 0.0f) {
    float2 nrm = normalize(float2(t.y, t.z) + 1e-9f);
    x -= t.x * nrm;
    float vn = dot(nv, nrm);
    if (vn < 0.0f) nv -= vn * nrm;
  }
  float lo = 2.0f * P.dx;
  x = clamp(x, float2(P.x0 + lo, P.y0 + lo), float2(P.x0 + (float(P.nx) - 3.0f) * P.dx, P.y0 + (float(P.ny) - 3.0f) * P.dx));
  X[p] = x; Vv[p] = nv;
  Cm[p] = float4(nC[0][0], nC[1][0], nC[0][1], nC[1][1]);
  if (m == 0u) {
    float J = Fm[p].x * (1.0f + P.dt * (nC[0][0] + nC[1][1]));
    J = clamp(J, P.jmin, 1.0f);
    Fm[p] = float4(J, 0.0f, 0.0f, 0.0f);
  } else {
    float4 f4 = Fm[p];
    float2x2 F = float2x2(float2(f4.x, f4.z), float2(f4.y, f4.w));
    F = (float2x2(1.0f) + P.dt * nC) * F;
    float2x2 U, V; float2 sig;
    svd2(F, U, sig, V);
    float2 eps = log(max(sig, float2(1e-6f)));
    float tr = eps.x + eps.y;
    float2 eh = eps - tr * 0.5f;
    float ehn = length(eh);
    if (tr >= 0.0f) { eps = float2(0.0f); }
    else {
      float dg = ehn + (P.la_s + P.mu_s) / P.mu_s * tr * P.alpha_dp;
      if (dg > 0.0f && ehn > 1e-12f) eps -= dg * eh / ehn;
    }
    float2 ns = exp(eps);
    F = U * float2x2(float2(ns.x, 0.0f), float2(0.0f, ns.y)) * transpose(V);
    Fm[p] = float4(F[0][0], F[1][0], F[0][1], F[1][1]);
  }
}
