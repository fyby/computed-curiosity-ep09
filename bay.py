"""EP09: simplified plan of Lituya Bay for the shallow-water model (a schematic, NOT a survey).
Numbers from FACTS.md: stem ~11.3 km long and 1.2-3.2 km wide (F1.58), entrance 305 m wide with a 10 m sill (F1.59), deepest
~219 m south of Cenotaph Island (F7.14), Cenotaph Island ~5 km inside the entrance with channels of 0.64 km (north) and 1.29 km
(south) (F1.61, F7.15), T-shaped head: Gilbert (north-west) and Crillon (south-east) inlets ~4.8 km in total at right angles to
the stem (F7.16), Gilbert Inlet 122 m deep and 1,342 m shore to shore along the slide axis (F2.17), slide mean width 823 m (F2.4).
Frame: x along the stem from the entrance (x = 0) to the head, y across (north positive). The slide comes off the east wall of
Gilbert Inlet (x = X_HEAD_E) and moves in -x; the spur opposite is the west wall of Gilbert Inlet.
Code style rule: never put code after a '#' on the same line as live code."""
import numpy as np
from scipy import ndimage

X_ENT = 0.0
X_HEAD_W = 9958.0
X_HEAD_E = 11300.0
Y_ARM = 2400.0
GILBERT_Y0 = 1150.0
SLIDE_Y = (1500.0, 2323.0)
CENOTAPH = dict(x=5000.0, y=180.0, a=700.0, b=260.0)


def stem_halfwidths(x):
    """north and south shore y of the stem (m) as a function of x"""
    xs = [-400, 0, 250, 700, 1600, 3000, 4300, 5000, 5700, 7000, 8500, 9958, 11300]
    yn = [152, 152, 152, 500, 900, 1050, 1080, 1100, 1100, 1250, 1300, 1150, 1150]
    ys = [-152, -152, -152, -450, -800, -950, -1100, -1330, -1300, -1350, -1350, -1300, -1300]
    return np.interp(x, xs, yn), np.interp(x, xs, ys)


def depth_along(x):
    xs = [-2000, -300, 0, 300, 1200, 2500, 4000, 5600, 7000, 8500, 9958, 11300]
    ds = [60, 25, 10, 10, 70, 140, 190, 219, 200, 170, 122, 122]
    return np.interp(x, xs, ds)


def build(d=20.0, land_slope_deg=30.0, bank_slope_deg=25.0, x0=-2500.0, x1=11700.0, y0=-2900.0, y1=2900.0):
    """returns dict(z (ny, nx) bed elevation m, x, y, water mask, names) on a grid of cell size d"""
    xc = np.arange(x0 + d / 2, x1, d)
    yc = np.arange(y0 + d / 2, y1, d)
    X, Y = np.meshgrid(xc, yc)
    yn, ys = stem_halfwidths(X)
    water = (X >= X_ENT - 400) & (X <= X_HEAD_E) & (Y <= yn) & (Y >= ys)
    # T-head: Gilbert (north) and Crillon (south) arms
    water |= (X >= X_HEAD_W) & (X <= X_HEAD_E) & (np.abs(Y) <= Y_ARM)
    # open sea beyond the entrance with La Chaussee Spit on the north-west side of the entrance
    sea = X < -400 - 0.25 * np.abs(Y)
    water |= sea
    ce = ((X - CENOTAPH["x"]) / CENOTAPH["a"]) ** 2 + ((Y - CENOTAPH["y"]) / CENOTAPH["b"]) ** 2 <= 1.0
    water &= ~ce
    dist_w = ndimage.distance_transform_edt(water) * d
    dist_l = ndimage.distance_transform_edt(~water) * d
    D = depth_along(X)
    tb = np.tan(np.radians(bank_slope_deg))
    zw = -np.minimum(D, (dist_w - d / 2) * tb + 1.0)
    tl = np.tan(np.radians(land_slope_deg))
    zl = np.minimum(900.0, (dist_l - d / 2) * tl + 2.0)
    # spits and the island rise gently (moraine and forest, not cliffs)
    gentle = (X < 700) | ce
    zl = np.where(gentle, np.minimum(zl, 2.0 + (dist_l - d / 2) * 0.06), zl)
    z = np.where(water, zw, zl)
    names = dict(
        spur=(X_HEAD_W, 0.5 * (SLIDE_Y[0] + SLIDE_Y[1])),
        mudslide_creek=(9000.0, -1350.0),
        cenotaph=(CENOTAPH["x"], CENOTAPH["y"]),
        entrance=(0.0, 0.0),
        midbay_north=(7500.0, 1280.0),
    )
    return dict(z=z, x=xc, y=yc, water=water, d=d, names=names)


def slide_footprint(X, Y, taper=120.0):
    """lateral weight 0..1 of the 823 m wide slide along the east wall of Gilbert Inlet"""
    a, b = SLIDE_Y
    w = np.clip(np.minimum(Y - a, b - Y) / taper + 0.5, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * w)
