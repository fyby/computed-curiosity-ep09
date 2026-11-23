"""EP09: plan-view run of the simplified bay (shallow-water model, swe.py on bay.py).
Source: the landslide enters as a moving bed (the 'slide thickness per column' of a 2D MPM run, sim/runs/<mpm>/prof.bin,
laid along the slide axis on the east wall of Gilbert Inlet and spread over the slide's 823 m width). The shallow-water model
does NOT see the impact jet or the run-up of the 2D model; it shows how the wave spreads through the bay.
usage: python plan.py MPM_RUN OUT_DIR [--d 20] [--dur 420] [--fps 5]
Outputs in OUT_DIR: frames/e_<k>.npy (float16 surface elevation, NaN on dry cells), etamax.npy, z.npy, plan.json (grid, gauges,
named points, max height there, arrival times), progress.json.
Code style rule: never put code after a '#' on the same line as live code."""
import argparse, json, pathlib, time
import numpy as np
import bay, swe

ap = argparse.ArgumentParser()
ap.add_argument("mpm")
ap.add_argument("out")
ap.add_argument("--d", type=float, default=20.0)
ap.add_argument("--dur", type=float, default=420.0)
ap.add_argument("--fps", type=float, default=5.0)
ap.add_argument("--manning", type=float, default=0.03)
ap.add_argument("--scale", type=float, default=1.0)
a = ap.parse_args()
out = pathlib.Path(a.out)
(out / "frames").mkdir(parents=True, exist_ok=True)
cfg = json.loads((pathlib.Path(a.mpm) / "config.json").read_text())
npf = int(np.floor((cfg["prof_x1"] - cfg["prof_x0"]) / cfg["prof_dx"]))
raw = np.fromfile(pathlib.Path(a.mpm) / "prof.bin", np.float32)
nfr = raw.size // (2 * npf)
P = raw[: nfr * 2 * npf].reshape(nfr, 2, npf)
S = P[:, 1, :].astype(np.float64) * a.scale
xp = cfg["prof_x0"] + (np.arange(npf) + 0.5) * cfg["prof_dx"]
fps_m = cfg["fps"]

B = bay.build(d=a.d)
z0 = B["z"]
X, Y = np.meshgrid(B["x"], B["y"])
xprime = bay.X_HEAD_E - X
foot = bay.slide_footprint(X, Y) * ((xprime >= 0) & (xprime <= xp[-1]) & (Y > bay.GILBERT_Y0)).astype(np.float64)
cols = np.clip(np.searchsorted(xp, xprime) - 1, 0, npf - 1)


def bed_lift(t):
    f = min(max(t * fps_m, 0.0), nfr - 1.0)
    k = int(np.floor(f))
    w = f - k
    s = S[k] * (1 - w) + S[min(k + 1, nfr - 1)] * w
    return s[cols] * foot


sim = swe.SWE(z0, a.d, manning=a.manning, open_edges=("W",), cfl=0.4)
vol0 = float(np.sum(sim.h)) * a.d * a.d
gnames = dict(B["names"])
gnames.update(dict(head_mid=(8300.0, 0.0), boat_anchorage=(600.0, 550.0), gilbert_mid=(10630.0, 1900.0)))
gidx = {k: (int(np.argmin(np.abs(B["y"] - v[1]))), int(np.argmin(np.abs(B["x"] - v[0])))) for k, v in gnames.items()}
series = {k: [] for k in gnames}
arrive = {}
lift_prev = bed_lift(0.0)
sim.z = z0 + lift_prev
k_out, t0w = 0, time.time()
times = []
while sim.t < a.dur - 1e-9:
    dt = min(sim.dt_max(), a.dur - sim.t, 0.25)
    lift = bed_lift(sim.t + dt)
    sim.step(dt, dz=lift - lift_prev)
    lift_prev = lift
    if sim.t + 1e-9 >= k_out / a.fps:
        eta = np.where(sim.h > 0.05, sim.h + sim.z, np.nan).astype(np.float16)
        np.save(out / "frames" / f"e_{k_out:05d}.npy", eta)
        times.append(round(sim.t, 3))
        for g, (j, i) in gidx.items():
            e = float(sim.h[j, i] + sim.z[j, i]) if sim.h[j, i] > 0.05 else None
            series[g].append(e)
            if g not in arrive and e is not None and e > 1.0 and not B["water"][j, i] is False:
                arrive[g] = round(sim.t, 2)
        k_out += 1
        if k_out % 50 == 0:
            (out / "progress.json").write_text(json.dumps(dict(t=sim.t, wall=time.time() - t0w)))
emax = np.where(np.isfinite(sim.etamax), sim.etamax, np.nan)
np.save(out / "etamax.npy", emax.astype(np.float32))
np.save(out / "z.npy", z0.astype(np.float32))
lift_vol = float(np.sum(lift_prev)) * a.d * a.d


def max_near(name, r=200.0):
    """highest water level reached on land (initially dry cells) within r of a named point"""
    x, y = gnames[name]
    m = (np.hypot(X - x, Y - y) <= r) & (~B["water"]) & np.isfinite(emax)
    return round(float(np.nanmax(emax[m])), 1) if m.any() else None


res = dict(
    d=a.d, dur=a.dur, fps=a.fps, manning=a.manning, scale=a.scale, mpm=str(a.mpm), x=[float(B["x"][0]), float(B["x"][-1])],
    y=[float(B["y"][0]), float(B["y"][-1])], shape=list(z0.shape), names=gnames, times=times,
    gauges={k: v for k, v in series.items()}, arrival_1m=arrive,
    max_on_land_near={k: max_near(k) for k in gnames},
    slide_volume_in_plan_m3=lift_vol, water_volume_change_m3=float(np.sum(sim.h)) * a.d * a.d - vol0,
    wall_s=round(time.time() - t0w, 1),
)
(out / "plan.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("arrival_1m", "max_on_land_near", "slide_volume_in_plan_m3", "wall_s")}, indent=1))
