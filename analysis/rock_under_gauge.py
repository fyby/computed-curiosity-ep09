"""Rock still under the 885 m gauge around the gauge peak (film shot B chip "at 11.8 s: about 86 m of our rock still under the gauge").
usage: python3 analysis/rock_under_gauge.py RUN_DIR   where RUN_DIR holds config.json and film/c_*.bin of base_s1 (film records,
regenerated from the run checkpoints as in the film renders). Prints, per frame 340-372: the contiguous gauge column, the rock top and
the rock height above the bed (bed at -122 m) within 2 m of x = 885 m. Output for base_s1: results/rock_under_gauge_base_s1.txt
(85.8 m at the film clock 11.80 s; the film clock = sim time after impact + 0.033 s)."""
import sys, json, glob, numpy as np, pathlib
d = pathlib.Path(sys.argv[1]); cfg = json.loads((d / "config.json").read_text()); fq = cfg["film_q"]; x0 = cfg["film_x0"]; y0 = cfg["film_y0"]
GX=885.0
for f in sorted(glob.glob(str(d / "film/c_*.bin"))):
    b = open(f, "rb").read(); o = 0
    while o < len(b):
        fr, N = np.frombuffer(b, np.int64, 2, o); t = np.frombuffer(b, np.float64, 1, o + 16)[0]; o += 32
        r = np.frombuffer(b, np.uint8, 8 * N, o).reshape(-1, 8); o += 8 * N
        if fr<340 or fr>372: continue
        ux = r[:, 0].astype(np.uint32) | (r[:, 1].astype(np.uint32) << 8); uy = r[:, 2].astype(np.uint32) | (r[:, 3].astype(np.uint32) << 8)
        X = x0 + ux * fq; Y = y0 + uy * fq; M = r[:, 4]; fill = r[:, 6] / 100.0
        s = np.abs(X - GX) < 2.0
        rk = s & (M != 0); wt = s & (M==0)
        occ = np.zeros(800, bool)
        for y in Y[s]:
            k=int((y+130)//2)
            if 0<=k<800: occ[k]=True
        c=4
        while c+2<800 and (occ[c] or occ[c+1] or occ[c+2]): c+=1
        cont=c*2-130
        rocc=np.zeros(800,bool)
        for y in Y[rk]:
            k=int((y+130)//2)
            if 0<=k<800: rocc[k]=True
        # contiguous rock from bed
        c2=4
        while c2+2<800 and (rocc[c2] or rocc[c2+1] or rocc[c2+2]): c2+=1
        rtop = Y[rk].max() if rk.any() else float('nan')
        print(f"fr {fr} t_after_imp {t-0.0333:.3f} cont {cont} rocktop {rtop:.1f} rock_above_bed {rtop+122:.1f} rockcells {rocc.sum()*2} rockcontig_top {c2*2-130} wtop {Y[wt].max():.1f}")
