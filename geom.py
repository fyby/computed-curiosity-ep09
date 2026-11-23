"""EP09: geometry of the 2D cross-section (Gilbert Inlet, Fritz et al. 2001 section) and the particle start state.
Coordinates: x along the slide axis (m, 0 = the slide-side shoreline, the far shore at x = W), y up (m, 0 = still water level).
Code style rule: never put code after a '#' on the same line as live code."""
import json, math, pathlib
import numpy as np

BASE = dict(
    alpha=45.0,
    beta=45.0,
    h=122.0,
    W=1342.0,
    T=92.0,
    Ls=404.3,
    rho_s=1.61,
    vs=110.0,
    mode="launch",
    u0=0.0,
    dx=2.0,
    c=300.0,
    phi_s=35.0,
    E_s=1.0e5,
    dur=60.0,
    fps=30,
    Hf=800.0,
    seed=1,
    visc=0.0,
    wall_mu=0.84,
    drag_k=0.0,
    fill_spray=0.35,
)


def terrain(p):
    a, b = math.radians(p["alpha"]), math.radians(p["beta"])
    h, W = p["h"], p["W"]
    Htop = p["Htop"]
    pts = [(-Htop / math.tan(a), Htop), (0.0, 0.0), (h / math.tan(a), -h), (W - h / math.tan(b), -h), (W, 0.0), (W + p["Hf"] / math.tan(b), p["Hf"])]
    return pts


def slide_top(p):
    a = math.radians(p["alpha"])
    return (p["u0"] + p["Ls"]) * math.sin(a) + p["T"] * math.cos(a)


def build(p, run_dir):
    """write config.json and init.bin for a run; returns the config dict"""
    p = dict(BASE, **p)
    a, b = math.radians(p["alpha"]), math.radians(p["beta"])
    dx = p["dx"]
    p["Htop"] = max(200.0, slide_top(p) + 60.0)
    pts = terrain(p)
    x0 = pts[0][0] - 40.0
    x1 = pts[-1][0] + 40.0
    y0 = -p["h"] - 40.0
    y1 = max(p["Htop"], p["Hf"]) + 60.0
    nx = int(math.ceil((x1 - x0) / dx)) + 1
    ny = int(math.ceil((y1 - y0) / dx)) + 1
    terr = [[x0, pts[0][1]]] + [list(q) for q in pts] + [[x0 + nx * dx + 10.0, pts[-1][1]]]
    rng = np.random.default_rng(p["seed"])
    hs = dx / 2.0
    # water: 2x2 jittered lattice per cell below y = 0 and above the bed (0.5 dx clearance)
    xs = np.arange(0.0, p["W"], hs) + hs / 2
    ys = np.arange(-p["h"], 0.0, hs) + hs / 2
    gx, gy = np.meshgrid(xs, ys)
    gx = gx.ravel()
    gy = gy.ravel()
    bed = np.interp(gx, [q[0] for q in pts], [q[1] for q in pts])
    keep = gy > bed + 0.25 * dx
    wx, wy = gx[keep], gy[keep]
    wx = wx + rng.uniform(-0.15, 0.15, wx.size) * hs
    wy = wy + rng.uniform(-0.15, 0.15, wy.size) * hs
    # slide: rectangle in slope coordinates (u up the slope from the shoreline, n out of the slope)
    eu = np.array([-math.cos(a), math.sin(a)])
    en = np.array([math.sin(a), math.cos(a)])
    us = np.arange(p["u0"], p["u0"] + p["Ls"], hs) + hs / 2
    ns = np.arange(0.25 * dx, p["T"], hs) + hs / 2
    gu, gn = np.meshgrid(us, ns)
    gu = gu.ravel() + rng.uniform(-0.15, 0.15, gu.size) * hs
    gn = gn.ravel() + rng.uniform(-0.15, 0.15, gn.size) * hs
    if p.get("shape", "rect") == "lens":
        # parabolic lens: thickness T (1 - s^2) over the length, s = -1 .. 1 (area 2/3 Ls T)
        sl = 2.0 * (gu - p["u0"]) / p["Ls"] - 1.0
        keep = gn < p["T"] * (1.0 - sl * sl)
        gu, gn = gu[keep], gn[keep]
    sx = gu * eu[0] + gn * en[0]
    sy = gu * eu[1] + gn * en[1]
    vdir = -eu
    v0 = p["vs"] if p["mode"] == "launch" else p.get("v_start", 0.0)
    nW, nS = wx.size, sx.size
    K = 1.0 * p["c"] ** 2
    pr = np.maximum(0.0, -wy) * 9.81
    J0 = (1.0 + 7.0 * pr / K) ** (-1.0 / 7.0)
    rec = np.zeros((nW + nS, 6), np.float32)
    rec[:nW, 0], rec[:nW, 1], rec[:nW, 4] = wx, wy, J0
    rec[nW:, 0], rec[nW:, 1] = sx, sy
    rec[nW:, 2], rec[nW:, 3] = vdir[0] * v0, vdir[1] * v0
    rec[nW:, 4] = 1.0
    mat = np.zeros(nW + nS, np.uint32)
    mat[nW:] = 1
    rec = rec.view(np.uint32)
    rec[:, 5] = mat
    d = pathlib.Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    rec.tofile(d / "init.bin")
    vexp = max(150.0, 1.3 * v0)
    cfl = 0.3
    spf = int(math.ceil((1.0 / p["fps"]) / (cfl * dx / (p["c"] + vexp))))
    dt = 1.0 / p["fps"] / spf
    cfg = dict(
        params=p,
        n=int(nW + nS), n_water=int(nW), n_slide=int(nS),
        nx=nx, ny=ny, dx=dx, x0=x0, y0=y0, dt=dt, steps_per_frame=spf, fps=p["fps"], frames=int(round(p["dur"] * p["fps"])),
        g=9.81, K=K, vmax=max(300.0, 2.2 * v0), E_s=p["E_s"], nu_s=0.3, phi_s=p["phi_s"], visc=p["visc"], wall_mu=p["wall_mu"],
        jmin=0.6, rho_s=p["rho_s"], h=p["h"], drag_k=p["drag_k"], fill_spray=p["fill_spray"], runup_thick=p.get("runup_thick", 2.0), mu_below_y=p.get("mu_below_y", 1e9), manning=p.get("manning", 0.0), smag_cs=p.get("smag_cs", 0.0), SM=float(1 << 20), SP=float(1 << 14), vol_w=hs * hs, ppc=4,
        terrain=terr, runup_x=p["W"], runup_beta=p["beta"], runup_smax=p["Hf"] / math.sin(b) + 50.0,
        slide_alpha=p["alpha"], gauges=p.get("gauges", [300.0, 600.0, 885.0, 1100.0]),
        prof_x0=-40.0, prof_x1=p["W"] + 40.0, prof_dx=4.0,
        ckpt_every=p.get("ckpt_every", 0), film_f0=p.get("film_f0", -1), film_f1=p.get("film_f1", -1),
        film_q=0.06, film_x0=x0, film_y0=y0,
        slide_area_m2=float(nS * hs * hs), water_area_m2=float(nW * hs * hs),
    )
    (d / "config.json").write_text(json.dumps(cfg, indent=1))
    return cfg
