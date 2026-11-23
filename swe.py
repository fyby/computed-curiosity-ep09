"""EP09: 2D shallow-water solver (plan view) in NumPy, float64.
Finite volumes, HLL fluxes, MUSCL (minmod) reconstruction of the surface and the velocities, hydrostatic reconstruction
(Audusse et al. 2004) so a lake at rest stays at rest and shorelines can wet and dry, Heun (RK2) time stepping, Manning friction
(semi-implicit). The bed may move with time (the landslide source): the water column above a rising bed is lifted with it.
Code style rule: never put code after a '#' on the same line as live code."""
import numpy as np

G = 9.81
HDRY = 1e-3


def minmod(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


class SWE:
    def __init__(self, z, d, h0=None, manning=0.0, open_edges=(), cfl=0.4):
        self.z = z.astype(np.float64).copy()
        self.d = float(d)
        self.ny, self.nx = z.shape
        self.h = np.maximum(0.0, -self.z) if h0 is None else h0.astype(np.float64).copy()
        self.hu = np.zeros_like(self.h)
        self.hv = np.zeros_like(self.h)
        self.n = manning
        self.open = set(open_edges)
        self.cfl = cfl
        self.t = 0.0
        self.etamax = np.where(self.h > HDRY, self.h + self.z, -np.inf)

    def _pad(self, a, kind):
        """two ghost cells per side; walls reflect (normal momentum flips), open edges copy"""
        p = np.pad(a, 2, mode="edge")
        sg = -1.0
        if "W" not in self.open:
            p[2:-2, 0], p[2:-2, 1] = a[:, 1], a[:, 0]
            if kind == "hu":
                p[:, :2] *= sg
        if "E" not in self.open:
            p[2:-2, -1], p[2:-2, -2] = a[:, -2], a[:, -1]
            if kind == "hu":
                p[:, -2:] *= sg
        if "S" not in self.open:
            p[0, 2:-2], p[1, 2:-2] = a[1, :], a[0, :]
            if kind == "hv":
                p[:2, :] *= sg
        if "N" not in self.open:
            p[-1, 2:-2], p[-2, 2:-2] = a[-2, :], a[-1, :]
            if kind == "hv":
                p[-2:, :] *= sg
        return p

    def _rhs(self, h, hu, hv):
        z = self._pad(self.z, "z")
        H = self._pad(h, "h")
        wet = H > HDRY
        U = np.where(wet, self._pad(hu, "hu") / np.maximum(H, HDRY), 0.0)
        V = np.where(wet, self._pad(hv, "hv") / np.maximum(H, HDRY), 0.0)
        eta = H + z
        dh = np.zeros_like(h)
        dhu = np.zeros_like(h)
        dhv = np.zeros_like(h)
        amax = 1e-9
        for axis in (1, 0):
            # reconstruct eta, u, v, and h on both sides of every interface along this axis
            def slopes(q):
                if axis == 1:
                    return minmod(q[:, 1:-1] - q[:, :-2], q[:, 2:] - q[:, 1:-1])
                return minmod(q[1:-1, :] - q[:-2, :], q[2:, :] - q[1:-1, :])

            def inner(q):
                return q[:, 1:-1] if axis == 1 else q[1:-1, :]

            se, su, sv, sh = slopes(eta), slopes(U), slopes(V), slopes(H)
            # first order next to dry cells (keeps the lake at rest and the shoreline well balanced)
            wf = wet.astype(np.float64)
            if axis == 1:
                ok = (wf[:, 1:-1] * wf[:, :-2] * wf[:, 2:]) > 0
            else:
                ok = (wf[1:-1, :] * wf[:-2, :] * wf[2:, :]) > 0
            se, su, sv, sh = se * ok, su * ok, sv * ok, sh * ok
            e_c, u_c, v_c, h_c = inner(eta), inner(U), inner(V), inner(H)
            # face values: left state = cell i plus half slope, right state = cell i+1 minus half slope
            hL = np.maximum(0.0, h_c + 0.5 * sh)
            hR = np.maximum(0.0, h_c - 0.5 * sh)
            zL = (e_c + 0.5 * se) - hL
            zR = (e_c - 0.5 * se) - hR
            uL, uR = u_c + 0.5 * su, u_c - 0.5 * su
            vL, vR = v_c + 0.5 * sv, v_c - 0.5 * sv
            if axis == 1:
                hl, hr, zl, zr = hL[:, :-1], hR[:, 1:], zL[:, :-1], zR[:, 1:]
                ul, ur, vl, vr = uL[:, :-1], uR[:, 1:], vL[:, :-1], vR[:, 1:]
            else:
                hl, hr, zl, zr = hL[:-1, :], hR[1:, :], zL[:-1, :], zR[1:, :]
                ul, ur, vl, vr = vL[:-1, :], vR[1:, :], uL[:-1, :], uR[1:, :]
            # hydrostatic reconstruction
            zs = np.maximum(zl, zr)
            hls = np.maximum(0.0, hl + zl - zs)
            hrs = np.maximum(0.0, hr + zr - zs)
            ul = np.where(hl > HDRY, ul, 0.0)
            ur = np.where(hr > HDRY, ur, 0.0)
            vl = np.where(hl > HDRY, vl, 0.0)
            vr = np.where(hr > HDRY, vr, 0.0)
            cl, cr = np.sqrt(G * hls), np.sqrt(G * hrs)
            sl = np.minimum(ul - cl, ur - cr)
            sr = np.maximum(ul + cl, ur + cr)
            amax = max(amax, float(np.max(np.maximum(np.abs(sl), np.abs(sr)))))
            FlA, FrA = hls * ul, hrs * ur
            FlB, FrB = hls * ul * ul + 0.5 * G * hls * hls, hrs * ur * ur + 0.5 * G * hrs * hrs
            FlC, FrC = hls * ul * vl, hrs * ur * vr
            den = np.where(sr - sl > 1e-12, sr - sl, 1e-12)

            def hll(Fl, Fr, ql, qr):
                f = (sr * Fl - sl * Fr + sl * sr * (qr - ql)) / den
                return np.where(sl >= 0, Fl, np.where(sr <= 0, Fr, f))

            fA = hll(FlA, FrA, hls, hrs)
            fB = hll(FlB, FrB, hls * ul, hrs * ur)
            fC = hll(FlC, FrC, hls * vl, hrs * vr)
            # pressure corrections of the hydrostatic reconstruction (left face side / right face side)
            pl = 0.5 * G * (hl * hl - hls * hls)
            pr = 0.5 * G * (hr * hr - hrs * hrs)
            # flux difference for the interior cells; interfaces indexed between padded cells k and k+1
            # simpler explicit slicing: interfaces k = 0 .. n-2 of the inner array (inner has n+2 cells: ghost 1 each side)
            if axis == 1:
                A = fA[2:-2, :]
                B = fB[2:-2, :]
                C = fC[2:-2, :]
                PL = pl[2:-2, :]
                PR = pr[2:-2, :]
                dh -= (A[:, 1:] - A[:, :-1]) / self.d
                dhu -= ((B[:, 1:] + PL[:, 1:]) - (B[:, :-1] + PR[:, :-1])) / self.d
                dhv -= (C[:, 1:] - C[:, :-1]) / self.d
                # centred bed-slope term of the second-order hydrostatic reconstruction (inside each cell)
                dhu -= G * 0.5 * (hL[2:-2, 1:-1] + hR[2:-2, 1:-1]) * (zL[2:-2, 1:-1] - zR[2:-2, 1:-1]) / self.d
            else:
                A = fA[:, 2:-2]
                B = fB[:, 2:-2]
                C = fC[:, 2:-2]
                PL = pl[:, 2:-2]
                PR = pr[:, 2:-2]
                dh -= (A[1:, :] - A[:-1, :]) / self.d
                dhv -= ((B[1:, :] + PL[1:, :]) - (B[:-1, :] + PR[:-1, :])) / self.d
                dhu -= (C[1:, :] - C[:-1, :]) / self.d
                dhv -= G * 0.5 * (hL[1:-1, 2:-2] + hR[1:-1, 2:-2]) * (zL[1:-1, 2:-2] - zR[1:-1, 2:-2]) / self.d
        return dh, dhu, dhv, amax

    def dt_max(self):
        wet = self.h > HDRY
        u = np.where(wet, np.abs(self.hu) / np.maximum(self.h, HDRY), 0.0)
        v = np.where(wet, np.abs(self.hv) / np.maximum(self.h, HDRY), 0.0)
        c = np.sqrt(G * self.h)
        a = max(float(np.max(u + c)), float(np.max(v + c)), 1e-6)
        return self.cfl * self.d / a

    def _fix(self, h, hu, hv, dt):
        h = np.maximum(h, 0.0)
        dry = h <= HDRY
        hu = np.where(dry, 0.0, hu)
        hv = np.where(dry, 0.0, hv)
        if self.n > 0:
            sp = np.sqrt(hu * hu + hv * hv) / np.maximum(h, HDRY) ** 2
            k = 1.0 + dt * G * self.n ** 2 * sp / np.maximum(h, HDRY) ** (1.0 / 3.0)
            hu, hv = hu / k, hv / k
        return h, hu, hv

    def step(self, dt, dz=None):
        """advance by dt; dz = bed change over this step (the water column is lifted with the bed)"""
        if dz is not None:
            self.z += dz
        a, b, c, _ = self._rhs(self.h, self.hu, self.hv)
        h1, u1, v1 = self._fix(self.h + dt * a, self.hu + dt * b, self.hv + dt * c, 0.0)
        a2, b2, c2, _ = self._rhs(h1, u1, v1)
        h2 = 0.5 * (self.h + h1 + dt * a2)
        u2 = 0.5 * (self.hu + u1 + dt * b2)
        v2 = 0.5 * (self.hv + v1 + dt * c2)
        self.h, self.hu, self.hv = self._fix(h2, u2, v2, dt)
        self.t += dt
        eta = np.where(self.h > 0.05, self.h + self.z, -np.inf)
        self.etamax = np.maximum(self.etamax, eta)
