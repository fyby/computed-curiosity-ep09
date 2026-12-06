import sys, json, glob, numpy as np, pathlib
d = pathlib.Path(sys.argv[1]); cfg = json.loads((d / "config.json").read_text()); fq = cfg["film_q"]; x0 = cfg["film_x0"]; y0 = cfg["film_y0"]
GX = float(sys.argv[2]) if len(sys.argv) > 2 else 885.0
rows = []
for f in sorted(glob.glob(str(d / "film/c_*.bin"))):
    b = open(f, "rb").read(); o = 0
    while o < len(b):
        fr, N = np.frombuffer(b, np.int64, 2, o); t = np.frombuffer(b, np.float64, 1, o + 16)[0]; o += 32
        r = np.frombuffer(b, np.uint8, 8 * N, o).reshape(-1, 8); o += 8 * N
        ux = r[:, 0].astype(np.uint32) | (r[:, 1].astype(np.uint32) << 8); uy = r[:, 2].astype(np.uint32) | (r[:, 3].astype(np.uint32) << 8)
        X = x0 + ux * fq; Y = y0 + uy * fq; M = r[:, 4]; fill = r[:, 6] / 100.0
        s = np.abs(X - GX) < 2.0
        occ = np.zeros(800, bool); wb = np.zeros(800, int); dense = np.zeros(800, int)
        for y, m, fl in zip(Y[s], M[s], fill[s]):
            k = int((y + 130) // 2)
            if 0 <= k < 800: occ[k] = True; wb[k] += (m == 0); dense[k] += (m == 0 and fl >= 0.5)
        # contiguous top (gaps <= 3 cells), as the engine gauge
        c = 4
        while c + 2 < 800 and (occ[c] or occ[c + 1] or occ[c + 2]): c += 1
        cont = c * 2 - 130
        # body top: highest 2 m cell that has dense water and >= 10 m of dense water within the 16 m below it
        body = -1e9
        for k in range(799, 4, -1):
            if dense[k] and dense[max(0, k - 8):k + 1].astype(bool).sum() >= 5: body = k * 2 - 130 + 2; break
        wtop = Y[s & (M == 0)].max() if (s & (M == 0)).any() else -1e9
        rows.append((float(t), cont, body, float(wtop)))
for t, c, bo, w in rows[::6]: print(f"t {t:5.2f}  contiguous {c:6.1f}  body {bo:6.1f}  any-water {w:6.1f}")
a = np.array(rows); i = a[:, 1].argmax(); j = a[:, 2].argmax()
print(json.dumps(dict(run=d.name, cont_max=float(a[i, 1]), t_cont=float(a[i, 0]), body_max=float(a[j, 2]), t_body=float(a[j, 0]), any_max=float(a[:, 3].max()))))
