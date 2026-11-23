#!/usr/bin/env python3
"""EP09 "How Big a Wave Does a Falling Mountain Make?": simulation driver.
usage: python run.py STEP [STEP ...]
  build      compile the MPM engine (clang, Metal): engine/mpm
  validate   MPM checks (Ritter dam break, long-wave speed, mass, restart determinism) + shallow-water checks
  base       the Fritz et al. 2001 lab case (2D section of Gilbert Inlet), seeds 1-3, dx = 2 m
  dials      one dial at a time around the base: slide volume, impact speed, water depth, far-slope angle (seed 1)
  conv       sensitivity: grid (dx 4 / 2 / 1 m), water stiffness (sound speed 300 / 500 / 1000 m/s), spray drag
  hero       the film run: dx = 1 m, slide starts 300 m up the slope (checkpoints every 2 s for the film)
  plan       plan-view shallow-water run of the simplified bay, driven by the base run's slide
  results    collect everything into results/RESULTS.json (+ RESULTS.md, run_meta.json)
Runs live in runs/<name>/ (not in git). A finished run (done.json) is skipped; an interrupted one resumes from its checkpoints.
Code style rule: never put code after a '#' on the same line as live code."""
import datetime, json, math, os, pathlib, platform, shutil, subprocess, sys, time
import numpy as np
import geom

H = pathlib.Path(__file__).resolve().parent
RUNS = H / "runs"
RES = H / "results"
PY = sys.executable
G = 9.81

# the base case = Fritz et al. 2001 section and slide: 45 deg slopes, 122 m deep, 1,342 m shore to shore, slide 37,200 m3 per
# metre (parabolic lens, 606 m long, 92 m thick at most), bulk density 1.61 t/m3, 110 m/s at the shoreline
BASE = dict(shape="lens", Ls=606.3, T=92.0, rho_s=2.7, vs=110.0, u0=0.0, dx=2.0, c=300.0, drag_k=0.006, dur=60.0, Hf=1000.0, mu_below_y=0.0)
DIALS = {
    "vol": [0.25, 0.5, 1.5, 2.0],
    "speed": [40.0, 60.0, 80.0, 140.0],
    "depth": [60.0, 90.0, 160.0, 200.0],
    "slope": [20.0, 30.0, 60.0, 75.0],
}


def git_commit():
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        return subprocess.run(["git", "-C", str(H), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def build():
    e = H / "engine"
    subprocess.run(["clang", "-O3", "-fobjc-arc", "-Wall", "-Wno-deprecated-declarations", "-framework", "Foundation", "-framework", "Metal",
                    str(e / "host.m"), "-o", str(e / "mpm.new")], check=True)
    os.replace(e / "mpm.new", e / "mpm")
    print("  engine/mpm built")


def run(name, p, force=False):
    d = RUNS / name
    if (d / "done.json").exists() and not force:
        return d
    if not (d / "config.json").exists() or force:
        if d.exists() and force:
            shutil.rmtree(d)
        geom.build(p, d)
    t = time.time()
    subprocess.run([str(H / "engine/mpm"), str(d)], check=True)
    print(f"  {name}: {time.time() - t:.0f} s")
    return d


def dial_params(kind, v):
    p = dict(BASE)
    if kind == "vol":
        f = math.sqrt(v)
        p.update(Ls=BASE["Ls"] * f, T=BASE["T"] * f)
    elif kind == "speed":
        p.update(vs=v)
    elif kind == "depth":
        p.update(h=v)
    elif kind == "slope":
        p.update(beta=v)
    return p


# ---------------------------------------------------------------- analysis of one run
def stats(d):
    return [json.loads(l) for l in open(d / "stats.jsonl")]


def analyse(d):
    S = stats(d)
    cfg = json.loads((d / "config.json").read_text())
    p = cfg["params"]
    a = math.radians(p["alpha"])
    imp = next((s for s in S if s["slide_front"] >= 0.0), S[0])
    t_imp = imp["t"]
    v_imp = math.hypot(imp["slide_vx"], imp["slide_vy"])
    best = max(S, key=lambda s: s["runup"])
    gi = cfg["gauges"].index(885.0) if 885.0 in cfg["gauges"] else None
    out = dict(
        name=d.name, params=p, dx=cfg["dx"], n=cfg["n"], n_water=cfg["n_water"], n_slide=cfg["n_slide"], dt=cfg["dt"],
        slide_area_m2=cfg["slide_area_m2"], slide_mass_t_per_m=cfg["slide_area_m2"] * p["rho_s"],
        t_impact=t_imp, v_impact=round(v_imp, 2),
        runup=round(best["runup"], 1), t_runup=round(best["t"] - t_imp, 2),
        runup_1m=round(max(s["runup_lo"] for s in S), 1), runup_6m=round(max(s["runup_hi"] for s in S), 1),
        spray_top=round(max(s["spray"] for s in S), 1),
        nclamp=S[-1]["nclamp"], wall_s=json.loads((d / "done.json").read_text())["wall_s"],
    )
    if gi is not None:
        g = max(S, key=lambda s: s["gauges"][gi][1])
        out.update(a885=round(g["gauges"][gi][1], 1), t885=round(g["t"] - t_imp, 2))
    # wave amplitude (surface) at each gauge
    out["gauge_max"] = {str(x): round(max(s["gauges"][k][1] for s in S), 1) for k, x in enumerate(cfg["gauges"])}
    # energy bookkeeping: slide kinetic energy at impact, water energy peak above its start
    e0w = S[0]["ke_w"] + S[0]["pe_w"]
    ew = [s["ke_w"] + s["pe_w"] - e0w for s in S]
    k = int(np.argmax(ew))
    ent = [math.hypot(s["slide_vx"], s["slide_vy"]) for s in S if 0.0 < s["slide_sub"] < 0.6]
    out["v_peak_entry"] = round(max(ent), 1) if ent else None
    out["slide_ke_impact"] = imp["ke_s"]
    out["water_energy_peak_frac"] = round(ew[k] / max(imp["ke_s"], 1e-9), 3)
    # time series for the film / charts (every 3rd frame)
    out["series"] = dict(t=[round(s["t"] - t_imp, 3) for s in S[::3]], runup=[round(max(s["runup"], -1.0), 1) for s in S[::3]])
    return out


# ---------------------------------------------------------------- validation
def validate():
    V = {}
    # V1 Ritter dam break on a dry, frictionless bed (MPM): 50 m deep column, 200 m long, released at t = 0
    d = RUNS / "v_ritter"
    if not (d / "done.json").exists():
        build_custom(d, kind="ritter")
        subprocess.run([str(H / "engine/mpm"), str(d)], check=True)
    V["ritter"] = check_ritter(d)
    # V2 long-wave speed (MPM): a 2 m high, 200 m wide hump on 122 m of water
    d = RUNS / "v_wave"
    if not (d / "done.json").exists():
        build_custom(d, kind="wave")
        subprocess.run([str(H / "engine/mpm"), str(d)], check=True)
    V["wave"] = check_wave(d)
    # V3 determinism: re-run the base from its 20 s checkpoint for 2 s and compare with the stored 22 s checkpoint
    V["restart"] = check_restart()
    # V4 shallow-water solver: lake at rest, Ritter, long-wave speed, mass
    V["swe"] = check_swe()
    (RES / "stages").mkdir(parents=True, exist_ok=True)
    (RES / "stages/validation.json").write_text(json.dumps(V, indent=1))
    print(json.dumps(V, indent=1))


def build_custom(d, kind):
    d.mkdir(parents=True, exist_ok=True)
    dx = 0.5 if kind == "ritter" else 2.0
    hs = dx / 2
    rng = np.random.default_rng(1)
    if kind == "ritter":
        h0, L, X1 = 20.0, 400.0, 1600.0
        xs, ys = np.arange(0, L, hs) + hs / 2, np.arange(0, h0, hs) + hs / 2
        terr = [[-50.0, 0.0], [X1 + 50.0, 0.0]]
        x0, y0, nx, ny = -3.0, -10.0, int((X1 + 20) / dx), int((h0 + 40) / dx)
        dur, gauges = 14.0, [100.0]
        extra = dict(h=0.0, ritter=dict(h0=h0, L=L))
    else:
        h0, X1 = 122.0, 6000.0
        xs, ys = np.arange(0, X1, hs) + hs / 2, np.arange(0, h0 + 6.0, hs) + hs / 2
        terr = [[-50.0, 0.0], [X1 + 50.0, 0.0]]
        x0, y0, nx, ny = -3.0, -10.0, int((X1 + 5) / dx), int((h0 + 40) / dx)
        dur, gauges = 60.0, [3000.0, 4000.0, 5000.0]
        extra = dict(h=0.0, wave=dict(h0=h0, a=4.0, w=400.0, xc=1500.0))
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    if kind == "wave":
        top = h0 + 4.0 * np.exp(-((gx - 1500.0) / 400.0) ** 2)
        keep = gy < top
        gx, gy = gx[keep], gy[keep]
    gx = gx + rng.uniform(-0.15, 0.15, gx.size) * hs
    gy = gy + rng.uniform(-0.15, 0.15, gy.size) * hs
    c = 300.0
    K = c * c
    J0 = (1.0 + 7.0 * np.maximum(0.0, h0 - gy) * G / K) ** (-1.0 / 7.0)
    rec = np.zeros((gx.size, 6), np.float32)
    rec[:, 0], rec[:, 1], rec[:, 4] = gx, gy, J0
    rec.view(np.uint32)[:, 5] = 0
    rec.tofile(d / "init.bin")
    fps = 60
    spf = int(math.ceil((1.0 / fps) / (0.3 * dx / (c + 150.0))))
    cfg = dict(n=int(gx.size), n_water=int(gx.size), n_slide=0, nx=nx, ny=ny, dx=dx, x0=x0, y0=y0, dt=1.0 / fps / spf, steps_per_frame=spf,
               fps=fps, frames=int(dur * fps), g=G, K=K, vmax=300.0, rho_s=1.61, vol_w=hs * hs, ppc=4, terrain=terr, runup_x=1e6,
               runup_beta=45.0, runup_smax=10.0, gauges=gauges, prof_x0=0.0, prof_x1=X1, prof_dx=(1.0 if kind == "ritter" else 2.0), jmin=0.6, drag_k=0.0,
               slide_alpha=45.0, params=dict(kind=kind), **extra)
    (d / "config.json").write_text(json.dumps(cfg, indent=1))


def profile(d):
    cfg = json.loads((d / "config.json").read_text())
    npf = int(math.floor((cfg["prof_x1"] - cfg["prof_x0"]) / cfg["prof_dx"]))
    raw = np.fromfile(d / "prof.bin", np.float32)
    nfr = raw.size // (2 * npf)
    return cfg, raw[: nfr * 2 * npf].reshape(nfr, 2, npf)[:, 0, :]


def check_ritter(d):
    cfg, P = profile(d)
    r = cfg["ritter"]
    h0, L = r["h0"], r["L"]
    c0 = math.sqrt(G * h0)
    x = cfg["prof_x0"] + (np.arange(P.shape[1]) + 0.5) * cfg["prof_dx"]
    out = []
    for t in (4.0, 8.0, 12.0):
        f = int(round(t * cfg["fps"]))
        xi = (x - L) / t
        ex = np.where(xi < -c0, h0, np.where(xi > 2 * c0, 0.0, (2 * c0 - xi) ** 2 / (9 * G)))
        h = P[f]
        front = float(x[np.nonzero(h > 0.5)[0].max()] - L)
        out.append(dict(t=t, front_m=round(front, 1), front_exact_m=round(2 * c0 * t, 1), front_ratio=round(front / (2 * c0 * t), 3),
                        depth_at_gate=round(float(np.interp(L, x, h)), 2), depth_at_gate_exact=round(4 * h0 / 9, 2),
                        L1_rel=round(float(np.sum(np.abs(h - ex)) / np.sum(ex)), 4),
                        profile=dict(x=[round(float(v), 1) for v in x[::4]], mpm=[round(float(v), 2) for v in h[::4]], exact=[round(float(v), 2) for v in ex[::4]])))
    return dict(h0=h0, cases=out, note="dry frictionless bed, 0.5 m grid; the shallow-water solution is the long-time limit (t sqrt(g/h0) = 2.8 to 8.4 here)")


def check_wave(d):
    """crest speed of the right-going half of a 4 m, 400 m wide hump on 122 m of water, vs sqrt(g h) and vs exact linear
    wave theory (the same start evolved with omega^2 = g k tanh(k h) by FFT, tracked the same way)"""
    cfg, P = profile(d)
    w = cfg["wave"]
    dxp = cfg["prof_dx"]
    x = cfg["prof_x0"] + (np.arange(P.shape[1]) + 0.5) * dxp
    eta = P - w["h0"]
    fps = cfg["fps"]
    e0 = w["a"] * np.exp(-((x - w["xc"]) / w["w"]) ** 2)
    L = 4 * x.size
    k = 2 * np.pi * np.fft.rfftfreq(L, dxp)
    om = np.sqrt(G * k * np.tanh(k * w["h0"]))
    E0 = np.fft.rfft(np.pad(e0, (0, L - x.size)))
    ker = np.exp(-0.5 * (np.arange(-50, 51) * dxp / 50.0) ** 2)
    ker /= ker.sum()
    pos, lin = [], []
    for t in (10.0, 20.0, 30.0, 40.0, 50.0):
        f = int(round(t * fps))
        m = (x > w["xc"] + 200) & (x < x[-1] - 300)
        e = np.convolve(eta[f], ker, mode="same")
        pos.append((t, float(x[m][np.argmax(e[m])])))
        el = np.fft.irfft(E0 * np.cos(om * t), L)[: x.size]
        lin.append((t, float(x[m][np.argmax(el[m])])))
    ts = np.array([p_[0] for p_ in pos])
    sp = float(np.polyfit(ts, np.array([p_[1] for p_ in pos]), 1)[0])
    sl = float(np.polyfit(ts, np.array([p_[1] for p_ in lin]), 1)[0])
    c_lin = math.sqrt(G * w["h0"])
    return dict(h0=w["h0"], amplitude=w["a"], width=w["w"], crest_positions=pos, linear_theory_positions=lin, speed=round(sp, 2),
                linear_theory_speed=round(sl, 2), sqrt_gh=round(c_lin, 2), ratio=round(sp / c_lin, 3), ratio_linear=round(sp / sl, 3))


def check_restart():
    src = RUNS / "base_s1"
    ck = src / "ckpt/k_000600.bin"
    ref = src / "ckpt/k_000660.bin"
    if not ck.exists() or not ref.exists():
        return dict(ok=None, note="base_s1 checkpoints missing")
    d = RUNS / "v_restart"
    if d.exists():
        shutil.rmtree(d)
    (d / "ckpt").mkdir(parents=True)
    cfg = json.loads((src / "config.json").read_text())
    cfg.update(frames=660, ckpt_every=660, film_f0=-1, film_f1=-1)
    (d / "config.json").write_text(json.dumps(cfg))
    shutil.copy(src / "init.bin", d / "init.bin")
    shutil.copy(ck, d / "ckpt/k_000600.bin")
    subprocess.run([str(H / "engine/mpm"), str(d)], check=True)
    import hashlib
    a = hashlib.sha256((d / "ckpt/k_000660.bin").read_bytes()).hexdigest()
    b = hashlib.sha256(ref.read_bytes()).hexdigest()
    shutil.rmtree(d)
    return dict(ok=a == b, sha_rerun=a[:16], sha_original=b[:16], span="20 s -> 22 s of the base run")


def check_swe():
    import swe
    out = {}
    nx, ny, d = 120, 60, 10.0
    X, Y = np.meshgrid(np.arange(nx) * d, np.arange(ny) * d)
    z = -20 + 30 * np.exp(-((X - 600) ** 2 + (Y - 300) ** 2) / 150 ** 2)
    s = swe.SWE(z, d)
    h0 = s.h.copy()
    for _ in range(300):
        s.step(s.dt_max())
    out["lake_at_rest"] = dict(max_speed=float(np.max(np.abs(s.hu))), max_dh=float(np.max(np.abs(s.h - h0))), steps=300)
    nx, d = 1000, 1.0
    z = np.zeros((3, nx))
    h = np.where(np.arange(nx) * d + 0.5 * d < 500, 10.0, 0.0)[None, :].repeat(3, 0)
    s = swe.SWE(z, d, h0=h)
    v0 = float(np.sum(s.h))
    while s.t < 10 - 1e-12:
        s.step(min(s.dt_max(), 10 - s.t))
    x = np.arange(nx) * d + 0.5 * d
    c0 = math.sqrt(G * 10)
    xi = (x - 500) / s.t
    ex = np.where(xi < -c0, 10, np.where(xi > 2 * c0, 0, (2 * c0 - xi) ** 2 / (9 * G)))
    out["ritter"] = dict(h0=10.0, t=10.0, L1_rel=round(float(np.sum(np.abs(s.h[1] - ex)) / np.sum(ex)), 5),
                         depth_at_gate=round(float(s.h[1][499:501].mean()), 3), exact=round(40 / 9, 3), mass_rel_change=float(np.sum(s.h) / v0 - 1))
    nx, d = 2000, 5.0
    z = -100 * np.ones((3, nx))
    xx = np.arange(nx) * d
    h = 100 + 0.5 * np.exp(-((xx - 2000) / 100) ** 2)
    s = swe.SWE(z, d, h0=h[None, :].repeat(3, 0))
    while s.t < 60 - 1e-12:
        s.step(min(s.dt_max(), 60 - s.t))
    eta = s.h[1] - 100
    xr = xx[np.argmax(np.where(xx > 2000, eta, -1))]
    out["wave_speed"] = dict(depth=100.0, speed=round((xr - 2000) / s.t, 2), sqrt_gh=round(math.sqrt(G * 100), 2))
    return out


# ---------------------------------------------------------------- experiments
def base():
    for s in (1, 2, 3):
        run(f"base_s{s}", dict(BASE, seed=s, ckpt_every=(60 if s == 1 else 0)))


def dials():
    for s in (1, 2, 3):
        for k, vals in DIALS.items():
            for v in vals:
                run(f"dial_{k}_{v:g}" + ("" if s == 1 else f"_s{s}"), dict(dial_params(k, v), seed=s))


def conv():
    run("conv_dx4", dict(BASE, dx=4.0))
    run("conv_dx1", dict(BASE, dx=1.0))
    run("conv_c500", dict(BASE, c=500.0))
    run("conv_c1000", dict(BASE, c=1000.0))
    run("conv_drag0", dict(BASE, drag_k=0.0))
    run("conv_drag002", dict(BASE, drag_k=0.002))
    run("conv_drag02", dict(BASE, drag_k=0.02))
    run("conv_rect", dict(BASE, shape="rect", Ls=404.3))
    run("conv_smag", dict(BASE, smag_cs=0.2))
    run("conv_smag_dx1", dict(BASE, smag_cs=0.2, dx=1.0))
    run("conv_manning", dict(BASE, manning=0.03))
    run("conv_manning_dx1", dict(BASE, manning=0.03, dx=1.0))


def labmass():
    # the lab's slide as built (Fritz 2001, F2.4/F2.10): same mass as Miller's solid rock (98,500 t/m) as loose granulate of
    # bulk density 1.61, 134 m thick at most; a parabolic lens of that mass and thickness is 685 m long
    for s in (1, 2, 3):
        run(f"lab_s{s}", dict(BASE, rho_s=1.61, T=134.0, Ls=685.0, seed=s, ckpt_every=(60 if s == 1 else 0)))


def hero():
    # the slide front starts 300 m up the 45 deg slope at 89 m/s and speeds up to ~110 m/s at the shoreline (no friction above
    # the water, like the free-fall estimate); same 2 m grid as the base and the dials; 60 output frames per simulated second;
    # checkpoints every 2 s for the film
    run("hero", dict(BASE, u0=300.0, vs=89.0, fps=60, dur=64.0, ckpt_every=120))


def film(run_name, f0, f1, chunk=10):
    """regenerate output frames f0..f1 of a run from its checkpoints into results/film/<run>_<f0>/film/ (deterministic)"""
    src = RUNS / run_name
    cfg = json.loads((src / "config.json").read_text())
    cks = sorted(int(p.stem[2:]) for p in (src / "ckpt").glob("k_*.bin"))
    start = max([c for c in cks if c <= f0], default=None)
    d = RES / "film" / f"{run_name}_{f0}"
    if (d / "done.json").exists():
        return d
    if d.exists():
        shutil.rmtree(d)
    (d / "ckpt").mkdir(parents=True)
    if start is not None:
        os.link(src / f"ckpt/k_{start:06d}.bin", d / f"ckpt/k_{start:06d}.bin")
    shutil.copy(src / "init.bin", d / "init.bin") if start is None else None
    cfg.update(frames=int(f1), ckpt_every=0, film_f0=int(f0), film_f1=int(f1), film_chunk=int(chunk), resume_max_frame=int(f0))
    (d / "config.json").write_text(json.dumps(cfg))
    subprocess.run([str(H / "engine/mpm"), str(d)], check=True)
    shutil.rmtree(d / "ckpt")
    for p in ("init.bin", "prof.bin"):
        if (d / p).exists():
            (d / p).unlink()
    return d


def plan():
    subprocess.run([PY, str(H / "plan.py"), str(RUNS / "base_s1"), str(RUNS / "plan_base"), "--d", "20", "--dur", "420", "--fps", "5"], check=True)


def results():
    R = {}
    names = sorted(p.name for p in RUNS.iterdir() if (p / "done.json").exists() and (p.name.startswith(("base", "dial", "conv", "hero", "lab"))))
    for n in names:
        R[n] = analyse(RUNS / n)
    (RES / "stages").mkdir(parents=True, exist_ok=True)
    (RES / "stages/runs.json").write_text(json.dumps(R, indent=1))
    plan_j = json.loads((RUNS / "plan_base/plan.json").read_text()) if (RUNS / "plan_base/plan.json").exists() else None
    if plan_j:
        keep = {k: plan_j[k] for k in ("arrival_1m", "max_on_land_near", "names", "slide_volume_in_plan_m3", "water_volume_change_m3", "d", "dur", "manning")}
        keep["arrival_1m"] = plan_j["arrival_1m"]
        keep["gauge_max"] = {k: (max([v for v in s if v is not None]) if any(v is not None for v in s) else None) for k, s in plan_j["gauges"].items()}
        (RES / "stages/plan.json").write_text(json.dumps(keep, indent=1))
    PH = placeholders(R, plan_j)
    V = json.loads((RES / "stages/validation.json").read_text()) if (RES / "stages/validation.json").exists() else {}
    out = dict(episode="EP09", generated=datetime.datetime.now().isoformat(timespec="seconds"), commit=git_commit(), placeholders=PH)
    (RES / "RESULTS.json").write_text(json.dumps(out, indent=1))
    with open(RES / "RESULTS.md", "w") as f:
        f.write("# EP09 RESULTS (generated by run.py results)\n\n| key | value | source |\n|---|---|---|\n")
        for k, v in PH.items():
            f.write(f"| {k} | {v['value']} | {v['source']} |\n")
    meta = dict(commit=git_commit(), machine=platform.machine(), system=platform.platform(), python=platform.python_version(), gpu="Apple M4",
                generated=datetime.datetime.now().isoformat(timespec="seconds"), base=BASE, dials=DIALS,
                runs={n: dict(dx=R[n]["dx"], n=R[n]["n"], dt=R[n]["dt"], wall_s=R[n]["wall_s"], seed=R[n]["params"].get("seed", 1)) for n in R})
    (RES / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"  {len(R)} runs analysed; results/stages/runs.json, run_meta.json")


def placeholders(R, plan_j):
    PH = {}

    def put(k, v, src):
        PH[k] = dict(value=v, source=src)

    b = [R[f"base_s{s}"] for s in (1, 2, 3) if f"base_s{s}" in R]
    b1 = b[0]
    put("N_PART", b1["n"], "runs/base_s1/config.json n")
    put("N_WATER", b1["n_water"], "config n_water")
    put("N_SLIDE", b1["n_slide"], "config n_slide")
    put("DX", b1["dx"], "BASE dx (m)")
    put("DT_MS", round(b1["dt"] * 1000, 3), "config dt")
    put("SLIDE_AREA", round(b1["slide_area_m2"]), "particles x volume (m2 per m width)")
    put("SLIDE_MASS_T", round(b1["slide_mass_t_per_m"]), "area x rho_s (2.7 t/m3)")
    put("V_IMPACT", round(b1["v_impact"], 1), "mean slide speed when its front reaches the shoreline (m/s)")
    put("RUNUP_DEF_M", 2.0, "run-up = highest point of the far slope with a water layer >= 2 m (host.m)")
    ru = [x["runup"] for x in b]
    put("BASE_RUNUP", round(b1["runup"]), "base_s1 runup (m)")
    put("BASE_RUNUP_MIN", round(min(ru)), "base seeds 1-3")
    put("BASE_RUNUP_MAX", round(max(ru)), "base seeds 1-3")
    put("BASE_RUNUP_MEAN", round(sum(ru) / len(ru)), "base seeds 1-3")
    put("BASE_RUNUP_6M", round(b1["runup_6m"]), "base_s1, 6 m layer")
    put("BASE_SPRAY", round(b1["spray_top"]), "base_s1 highest spray particle near the slope")
    put("T_RUNUP", round(b1["t_runup"], 1), "base_s1 time of max run-up after impact (s)")
    a = [x["a885"] for x in b]
    put("BASE_A885", round(sum(a) / len(a)), "mean of seeds: max surface at x = 885 m (m)")
    put("BASE_A885_MIN", round(min(a)), "seeds")
    put("BASE_A885_MAX", round(max(a)), "seeds")
    put("T885", round(b1["t885"], 1), "base_s1 time of max at 885 m (s)")
    put("RATIO", round(PH["BASE_RUNUP_MEAN"]["value"] / PH["BASE_A885"]["value"], 1), "run-up mean / amplitude mean")
    put("LAB_RATIO", round(526 / 152, 1), "Fritz 2001: 526 / 152 [F2.15, F2.12]")
    put("OVER_LAB_PCT", round(100 * (PH["BASE_RUNUP_MEAN"]["value"] / 526 - 1)), "base mean vs lab 526 m")
    for k, n in (("GRID4", "conv_dx4"), ("GRID1", "conv_dx1"), ("C500", "conv_c500"), ("C1000", "conv_c1000"), ("DRAG0", "conv_drag0"),
                 ("DRAG002", "conv_drag002"), ("DRAG02", "conv_drag02"), ("RECT", "conv_rect"), ("SMAG", "conv_smag"), ("SMAG1", "conv_smag_dx1"),
                 ("MANN", "conv_manning"), ("MANN1", "conv_manning_dx1")):
        if n in R:
            put(f"{k}_RUNUP", round(R[n]["runup"]), f"runs/{n}")
            put(f"{k}_A885", round(R[n]["a885"]), f"runs/{n}")
    if "hero" in R:
        put("HERO_V_IMPACT", round(R["hero"]["v_impact"]), "hero mean slide speed at the shoreline")
        put("HERO_RUNUP", round(R["hero"]["runup"]), "hero run-up")
        put("HERO_T_IMPACT", round(R["hero"]["t_impact"], 2), "hero impact time (s)")
        put("HERO_T_RUNUP", round(R["hero"]["t_runup"], 1), "hero time of max run-up after impact")
    for kind, vals in DIALS.items():
        for v in vals:
            xs = [R[n]["runup"] for n in (f"dial_{kind}_{v:g}", f"dial_{kind}_{v:g}_s2", f"dial_{kind}_{v:g}_s3") if n in R]
            if xs:
                tag = f"DIAL_{kind.upper()}_{str(v).replace('.', 'p').rstrip('0').rstrip('p')}"
                put(tag, round(sum(xs) / len(xs)), f"mean of {len(xs)} seeds")
                put(tag + "_MIN", round(min(xs)), "seeds")
                put(tag + "_MAX", round(max(xs)), "seeds")
    put("WALL_BASE_S", round(b1["wall_s"]), "base_s1 wall time (s), Apple M4")
    if "conv_dx1" in R:
        put("WALL_DX1_S", round(R["conv_dx1"]["wall_s"]), "conv_dx1 wall time (s)")
    labs = [R[n] for n in ("lab_s1", "lab_s2", "lab_s3") if n in R]
    if labs:
        put("LABSLIDE_RUNUP", round(sum(x["runup"] for x in labs) / len(labs)), "lab's loose slide as built (134 m, 1.61 t/m3, 98,000 t/m), mean of seeds")
        put("LABSLIDE_A885", round(sum(x["a885"] for x in labs) / len(labs)), "same, amplitude at 885 m")
        put("LABSLIDE_MASS_T", round(labs[0]["slide_mass_t_per_m"]), "t per m")
    for kind, vals in DIALS.items():
        for v in vals:
            xs = [R[n]["a885"] for n in (f"dial_{kind}_{v:g}", f"dial_{kind}_{v:g}_s2", f"dial_{kind}_{v:g}_s3") if n in R]
            if xs:
                tag = f"DIAL_{kind.upper()}_{str(v).replace('.', 'p').rstrip('0').rstrip('p')}_A885"
                put(tag, round(sum(xs) / len(xs)), f"mean amplitude at 885 m, {len(xs)} seeds")
            vp = [R[n]["v_peak_entry"] for n in (f"dial_{kind}_{v:g}",) if n in R]
            if kind == "speed" and vp:
                put(f"DIAL_SPEED_{v:g}_VPEAK", vp[0], "peak mean slide speed while it enters the water (seed 1)")
    V = json.loads((RES / "stages/validation.json").read_text()) if (RES / "stages/validation.json").exists() else None
    if V:
        last = V["ritter"]["cases"][-1]
        put("RITTER_GATE", last["depth_at_gate"], "MPM dam break depth at the gate, t = 12 s (m)")
        put("RITTER_GATE_EXACT", last["depth_at_gate_exact"], "4/9 h0")
        put("RITTER_FRONT_RATIO", last["front_ratio"], "MPM front / 2 sqrt(g h0) t at t = 12 s")
        put("RITTER_L1", last["L1_rel"], "MPM vs Ritter L1")
        put("WAVE_SPEED", V["wave"]["speed"], "MPM crest speed, 4 m x 400 m hump on 122 m water (m/s)")
        put("WAVE_SQRT_GH", V["wave"]["sqrt_gh"], "sqrt(9.81 x 122)")
        put("WAVE_RATIO", V["wave"]["ratio"], "MPM crest speed / sqrt(g h)")
        put("WAVE_RATIO_LINEAR", V["wave"]["ratio_linear"], "MPM crest speed / exact linear theory for the same hump")
        put("WAVE_LIN_SPEED", V["wave"]["linear_theory_speed"], "linear theory crest speed (m/s)")
        put("RESTART_OK", V["restart"]["ok"], "bit-identical restart")
        put("SWE_RITTER_L1", V["swe"]["ritter"]["L1_rel"], "shallow water vs Ritter")
        put("SWE_WAVE_SPEED", V["swe"]["wave_speed"]["speed"], "")
        put("SWE_SQRT_GH", V["swe"]["wave_speed"]["sqrt_gh"], "")
    if plan_j:
        ml = plan_j["max_on_land_near"]
        for k in ("spur", "mudslide_creek", "cenotaph", "entrance", "midbay_north", "boat_anchorage"):
            put(f"PLAN_{k.upper()}", ml.get(k), "plan view max water level on land within 200 m (m)")
        arr = plan_j["arrival_1m"]
        put("PLAN_T_ENTRANCE", arr.get("entrance"), "plan view: first > 1 m at the entrance (s)")
        put("PLAN_SPEED", round((bay_dist() / arr["entrance"]), 1) if arr.get("entrance") else None, "head to entrance distance / arrival (m/s)")
        put("PLAN_SLIDE_VOL", round(plan_j["slide_volume_in_plan_m3"] / 1e6, 1), "slide volume laid into the plan (million m3)")
    return PH


def bay_dist():
    import bay
    return bay.X_HEAD_E - 0.0


STEPS = dict(labmass=labmass, build=build, validate=validate, base=base, dials=dials, conv=conv, hero=hero, plan=plan, results=results)
if __name__ == "__main__":
    RUNS.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    if sys.argv[1] == "film":
        film(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 10)
        sys.exit(0)
    for st in sys.argv[1:]:
        print(f"== {st}")
        STEPS[st]()
