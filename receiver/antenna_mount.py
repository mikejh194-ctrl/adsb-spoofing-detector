#!/usr/bin/env python3
"""
antenna_mount.py - parametric window-sill mount for the outdoor ADS-B antenna
(CPSC 303 receiver). Generates printable STL files.

Design: a C-clamp grips the front edge ("nose") of the OUTSIDE sill of a double-hung
window with one M6 bolt. An arm with a diagonal brace carries a short vertical post;
the antenna's own steel U-bolt bracket clamps onto that post. Only the coax (ideally a
flat window pass-through jumper) and a safety tether go under the closed sash.

Side view (x = outward from the building, z = up):

                 top jaw            arm                     post
        ┌────────────────┬──────────────────────────────┐  ┌──┐
   sash │  sill top  ▼   │                              ├──┤  │  <- U-bolt bracket
  ──────┴────────────────┤ spine                   ____/  │  │     clamps here
     sill nose (t)       │                    ____/ brace └──┘
  ───────────────────┐   │               ____/
        wall/trim    │ ▲ │          ____/
                     │ bolt    ____/
                     └───┴────/   lower jaw (nut trap inside)

Run:   python3 antenna_mount.py                 (writes STLs + previews to ./out)
       python3 antenna_mount.py --res 0.25      (finer mesh)
Needs: numpy, scikit-image, (matplotlib for previews)

All dimensions are set in PARAMETERS below (mm).
"""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes

# ======================================================================================
# PARAMETERS (mm) - window-sill and antenna-bracket dimensions
# ======================================================================================
P = dict(
    # --- the window sill -------------------------------------------------------------
    sill_max=55.0,        # jaw opening; fits sill noses ~13-44 mm thick with an M6x50 bolt + pad
    top_depth=35.0,       # how far the top jaw reaches back over the sill top from its front edge
                          # (must stop short of where the sash / screen frame sits)
    nose_overhang=25.0,   # how far the sill nose sticks out past the wall or trim below it
    sill_slope_deg=0.0,   # outward-down slope of the sill top (phone level app). Tilts the clamp
                          # so the post still stands plumb. Typical wood sills: 5-15.
    # --- the arm and post -------------------------------------------------------------
    width=30.0,           # part thickness along the wall (also the print height when lying flat)
    arm_reach=100.0,      # sill front edge -> post centre
    arm_h=18.0,           # arm depth
    pole_d=32.0,          # post diameter: a bit smaller than the U-bolt's inside width
    pole_len=90.0,        # post height above the arm top (U-bolt bracket needs ~50)
    # --- clamp structure --------------------------------------------------------------
    t_top=10.0,           # top jaw thickness
    t_spine=12.0,         # spine thickness
    t_low=16.0,           # lower jaw thickness (holds the nut trap)
    # --- hardware ---------------------------------------------------------------------
    bolt_hole_d=6.8,      # M6 clearance
    nut_af=10.4,          # M6 nut is 10 mm across flats (+0.4 clearance)
    nut_depth=5.6,        # M6 nut is 5 mm thick
    tether_d=6.0,         # hole for a paracord safety tether
    # --- bolt pad (spreads clamp force on the sill underside) --------------------------
    pad_d=20.0,
    pad_h=8.0,
    pad_hole_depth=5.0,
)

FILLET = 2.5   # smooth-union radius between clamp, arm, brace and post (outside corners only)
EDGE_R = 1.0   # edge rounding on boxes


# ======================================================================================
# Signed-distance primitives (negative = inside)
# ======================================================================================

def _len(*c):
    return np.sqrt(sum(a * a for a in c))


def box(x, y, z, x0, x1, y0, y1, z0, z1, r=EDGE_R):
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    hx, hy, hz = (x1 - x0) / 2 - r, (y1 - y0) / 2 - r, (z1 - z0) / 2 - r
    qx, qy, qz = np.abs(x - cx) - hx, np.abs(y - cy) - hy, np.abs(z - cz) - hz
    out = _len(np.maximum(qx, 0), np.maximum(qy, 0), np.maximum(qz, 0))
    inside = np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0)
    return out + inside - r


def cyl_z(x, y, z, cx, cy, r, z0, z1, rr=0.0):
    dr = _len(x - cx, y - cy) - (r - rr)
    dz = np.abs(z - (z0 + z1) / 2) - ((z1 - z0) / 2 - rr)
    return _len(np.maximum(dr, 0), np.maximum(dz, 0)) + np.minimum(np.maximum(dr, dz), 0) - rr


def cyl_y(x, y, z, cx, cz, r, y0, y1):
    dr = _len(x - cx, z - cz) - r
    dy = np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2
    return _len(np.maximum(dr, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dr, dy), 0)


def hex_z(x, y, z, cx, cy, af, z0, z1):
    """Hexagonal prism along z, across-flats af."""
    kx, ky, kz = -0.866025404, 0.5, 0.577350269
    r = af / 2
    px, py = np.abs(x - cx), np.abs(y - cy)
    d = np.minimum(kx * px + ky * py, 0)
    px, py = px - 2 * d * kx, py - 2 * d * ky
    px = px - np.clip(px, -kz * r, kz * r)
    py = py - r
    d2 = _len(px, py) * np.sign(py)
    dz = np.abs(z - (z0 + z1) / 2) - (z1 - z0) / 2
    return _len(np.maximum(d2, 0), np.maximum(dz, 0)) + np.minimum(np.maximum(d2, dz), 0)


def bar_xz(x, y, z, ax, az, bx, bz, half_t, y0, y1):
    """Round-ended bar between (ax,az) and (bx,bz) in the x-z plane, extruded along y."""
    pax, paz = x - ax, z - az
    bax, baz = bx - ax, bz - az
    h = np.clip((pax * bax + paz * baz) / (bax * bax + baz * baz), 0, 1)
    d2 = _len(pax - bax * h, paz - baz * h) - half_t
    dy = np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2
    return _len(np.maximum(d2, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(d2, dy), 0)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


# ======================================================================================
# The parts
# ======================================================================================

def mount_sdf(x, y, z, p=P):
    a = math.radians(p["sill_slope_deg"])
    ca, sa = math.cos(a), math.sin(a)
    W2 = p["width"] / 2
    G, tt, ts, tl = p["sill_max"], p["t_top"], p["t_spine"], p["t_low"]
    low_reach = p["nose_overhang"] - 3.0
    bx = -low_reach + 11.0
    if bx > -7.0:
        raise SystemExit("nose_overhang too small for the bolt (needs >= 21 mm)")

    # --- clamp, modelled in the sill's own (sloped) frame ---------------------------
    xl, zl = x * ca - z * sa, x * sa + z * ca
    clamp = np.minimum.reduce([
        box(xl, y, zl, -p["top_depth"], ts, -W2, W2, 0, tt),              # top jaw
        box(xl, y, zl, 0, ts, -W2, W2, -G - tl, tt),                      # spine
        box(xl, y, zl, -low_reach, ts, -W2, W2, -G - tl, -G),             # lower jaw
    ])

    # --- arm, brace, post: world frame (post stays plumb) ---------------------------
    pole_x, pr = p["arm_reach"], p["pole_d"] / 2
    arm_top, arm_bot = tt, tt - p["arm_h"]
    arm = box(x, y, z, 3.0, pole_x, -W2, W2, arm_bot, arm_top)
    # brace from the spine's outer bottom corner up to the arm underside
    lx, lz = ts * 0.5, -G - tl * 0.5
    b_ax, b_az = lx * ca + lz * sa, -lx * sa + lz * ca
    brace = bar_xz(x, y, z, b_ax, b_az, pole_x - pr * 0.5, arm_bot + 2.0, 6.0, -W2, W2)
    post = cyl_z(x, y, z, pole_x, 0.0, pr, arm_bot, arm_top + p["pole_len"], rr=2.0)

    # arm and clamp share their top face, so join them hard (a smooth blend of coplanar
    # faces leaves a small bump); the brace and post get filleted joints.
    body = smin(smin(np.minimum(clamp, arm), brace, FILLET), post, FILLET)
    # Trim to the width AFTER blending: keeps both side faces dead flat (one sits on the
    # build plate) and puts flats on the post so it prints on its side without support.
    body = np.maximum(body, np.abs(y) - W2)

    # --- holes ------------------------------------------------------------------------
    holes = np.minimum.reduce([
        cyl_z(xl, y, zl, bx, 0.0, p["bolt_hole_d"] / 2, -G - tl - 5, -G + 5),     # bolt
        hex_z(xl, y, zl, bx, 0.0, p["nut_af"], -G - p["nut_depth"], -G + 5),      # nut trap
        cyl_y(x, y, z, ts + 14.0, (arm_top + arm_bot) / 2, p["tether_d"] / 2, -W2 - 5, W2 + 5),
    ])
    return np.maximum(body, -holes)


def pad_sdf(x, y, z, p=P):
    r = p["pad_d"] / 2
    disk = cyl_z(x, y, z, 0, 0, r, 0, p["pad_h"], rr=1.0)
    hole = cyl_z(x, y, z, 0, 0, p["bolt_hole_d"] / 2 - 0.4, p["pad_h"] - p["pad_hole_depth"], p["pad_h"] + 2)
    return np.maximum(disk, -hole)   # hole faces up when printing; flip it onto the bolt tip


# ======================================================================================
# Meshing and STL output
# ======================================================================================

def mesh(sdf, bounds, res):
    (x0, x1), (y0, y1), (z0, z1) = bounds
    xs = np.arange(x0, x1 + res, res)
    ys = np.arange(y0, y1 + res, res)
    zs = np.arange(z0, z1 + res, res)
    vol = np.empty((len(xs), len(ys), len(zs)), np.float32)
    Y, Z = np.meshgrid(ys, zs, indexing="ij")
    for i, xv in enumerate(xs):                       # one x-slice at a time keeps memory low
        vol[i] = sdf(np.full_like(Y, xv), Y, Z)
    verts, faces, _, _ = marching_cubes(-vol, 0.0, spacing=(res, res, res))
    verts += np.array([x0, y0, z0])
    return verts, faces[:, ::-1].copy()   # reverse winding so normals point outward


def auto_bounds(sdf, guess, step=2.0, pad=3.0):
    (x0, x1), (y0, y1), (z0, z1) = guess
    X, Y, Z = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step), np.arange(z0, z1, step), indexing="ij")
    inside = sdf(X, Y, Z) < 0
    return [(float(a[inside].min() - pad), float(a[inside].max() + pad)) for a in (X, Y, Z)]


def to_print_orientation(verts):
    """Lay the part on its side: the y = -width/2 face goes on the build plate.
    Rotation about x keeps triangle winding (outward normals) intact."""
    v = np.column_stack([verts[:, 0], -verts[:, 2], verts[:, 1]])
    return v - v.min(axis=0)


def write_stl(path, verts, faces, name=b"antenna_mount"):
    tri = verts[faces].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(name.ljust(80, b" "))
        f.write(struct.pack("<I", len(faces)))
        f.write(rec.tobytes())


def write_3mf(path, parts):
    """parts: list of (name, verts, faces, x_offset). Plain 3MF; Bambu Studio opens it."""
    import zipfile
    objs, items = [], []
    for i, (name, v, f, dx) in enumerate(parts, 1):
        vs = "".join(f'<vertex x="{a:.3f}" y="{b:.3f}" z="{c:.3f}"/>' for a, b, c in v)
        ts = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
        objs.append(f'<object id="{i}" name="{name}" type="model"><mesh><vertices>{vs}</vertices>'
                    f'<triangles>{ts}</triangles></mesh></object>')
        items.append(f'<item objectid="{i}" transform="1 0 0 0 1 0 0 0 1 {dx:.2f} 40 0"/>')
    model = ('<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources>{"".join(objs)}</resources><build>{"".join(items)}</build></model>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/content-types"><Default Extension="rels" ContentType="application/'
                   'vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" '
                   'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats'
                   '.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" '
                   'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", model)


def check(verts, faces):
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    tri = verts[faces]
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    return {"triangles": len(faces), "watertight": bool((counts == 2).all()),
            "volume_cm3": round(vol / 1000, 1), "size_mm": np.round(np.ptp(verts, axis=0), 1).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=float, default=0.35, help="mesh resolution in mm")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    guess = [(-120, 200), (-40, 40), (-150, 200)]
    b = auto_bounds(mount_sdf, guess)
    v, f = mesh(mount_sdf, b, a.res)
    v = to_print_orientation(v)
    print("mount:", check(v, f))
    write_stl(out / "antenna_mount.stl", v, f)

    pr = P["pad_d"] / 2 + 3
    v2, f2 = mesh(pad_sdf, [(-pr, pr), (-pr, pr), (-3, P["pad_h"] + 3)], min(a.res, 0.25))
    v2 -= v2.min(axis=0)
    print("pad:  ", check(v2, f2))
    write_stl(out / "bolt_pad.stl", v2, f2, b"bolt_pad")

    # One 3MF with both parts laid out on a 256 mm plate (P2S)
    write_3mf(out / "antenna_mount.3mf", [("antenna_mount", v, f, 20.0),
                                          ("bolt_pad", v2, f2, 20.0 + np.ptp(v[:, 0]) + 15)])
    print("wrote", ", ".join(p.name for p in sorted(out.iterdir())))


if __name__ == "__main__":
    main()
