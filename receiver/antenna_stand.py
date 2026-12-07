#!/usr/bin/env python3
"""
antenna_stand.py - low-filament indoor stand that holds the ADS-B antenna upright on a
window sill (CPSC 303 receiver). Generates a printable 3MF + STL.

Design (prints upright, no supports):
  * a thin tube; its top is a slotted collar that grips the antenna's base, tightened
    with one or two zip ties in the grooves (adjusts a few mm either way)
  * the tube lifts the antenna so the straight N connector and the cable's bend fit
    underneath; the cable leaves through a window in the side of the tube
  * four thin arms with triangular fins: long arms along the window, short arms
    across the sill depth; round foot pads take poster putty or mounting tape

Assembly: feed the cable in through a side window and out the top, screw it onto the
antenna, then lower the antenna into the collar and zip-tie it.

Run:   python3 antenna_stand.py            (writes to ./out)
Needs: numpy, scikit-image; uses the primitives in antenna_mount.py (same folder).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from antenna_mount import (box, check, cyl_z, mesh, auto_bounds, write_stl, write_3mf)

# ======================================================================================
# PARAMETERS (mm)
# ======================================================================================
S = dict(
    grip_d=24.0,       # antenna base diameter. The included saddle strap opens to 24 mm, so the
                       # base is 24 mm or a bit less; the collar zip-ties down to ~21 mm.
    clearance=0.4,     # added to grip_d
    wall=2.4,          # tube wall (6 perimeters of a 0.4 nozzle)
    raise_h=85.0,      # antenna base height above the sill. 85 clears a straight N plug and the
                       # cable's bend. ~40 is enough with a right-angle N adapter.
    collar_len=35.0,   # how much of the antenna base the collar holds
    slit_w=2.4,        # four slits: closing them all takes ~3 mm off the diameter
    groove_w=5.0,      # zip-tie grooves (two)
    groove_depth=1.0,
    window_w=16.0,     # cable windows (two, opposite each other, between the arms)
    arm_w=10.0,
    arm_t=4.0,
    arm_along=105.0,   # centre -> foot, along the window (each side)
    arm_room=45.0,     # centre -> foot, toward the room
    arm_glass=40.0,    # centre -> foot, toward the glass (set smaller if the sill is shallow)
    foot_d=24.0,
    fin_t=3.0,
    fin_h=0.55,        # fin height at the tube, as a fraction of raise_h
)


def stand_sdf(x, y, z, s=S):
    ri = (s["grip_d"] + s["clearance"]) / 2
    ro = ri + s["wall"]
    H = s["raise_h"] + s["collar_len"]
    r = np.sqrt(x * x + y * y)

    tube = np.maximum(np.maximum(r - ro, ri - r), np.maximum(-z, z - H))

    # arms + feet + fins, one per direction (angle, length to foot, fin length)
    parts = [tube]
    hf = s["fin_h"] * s["raise_h"]
    for ang, L in ((0, s["arm_along"]), (180, s["arm_along"]), (90, s["arm_glass"]), (270, s["arm_room"])):
        c, sn = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        u = x * c + y * sn          # along the arm
        v = -x * sn + y * c         # across the arm
        arm = np.maximum.reduce([u - L, ri + 0.5 - u, np.abs(v) - s["arm_w"] / 2, -z, z - s["arm_t"]])
        foot = cyl_z(x, y, z, L * c, L * sn, s["foot_d"] / 2, 0, s["arm_t"], rr=0.8)
        fl = min(0.75 * L, L - s["foot_d"] / 2)
        k = (hf - s["arm_t"]) / (fl - ro)
        fin = np.maximum.reduce([np.abs(v) - s["fin_t"] / 2, ri + 0.5 - u, u - fl, -z,
                                 (z + k * (u - ro) - hf) / math.sqrt(1 + k * k)])
        parts += [arm, foot, fin]
    body = np.minimum.reduce(parts)

    # --- cuts ------------------------------------------------------------------------
    cuts = []
    # cable windows at 45 and 225 deg, pointed tops so they print without support
    w2 = s["window_w"] / 2
    z0, ztop = 3.0, s["raise_h"] - 18.0
    for ang in (45, 225):
        c, sn = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        u = x * c + y * sn
        v = -x * sn + y * c
        cuts.append(np.maximum.reduce([np.abs(v) - w2, z0 - z, (z + np.abs(v) - ztop) / math.sqrt(2),
                                       ri - 2 - u, u - ro - 2]))
    # collar slits at 0/90/180/270 deg, in line with the arms (through one wall each)
    for ang in (0, 90, 180, 270):
        c, sn = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        u = x * c + y * sn
        v = -x * sn + y * c
        cuts.append(np.maximum.reduce([np.abs(v) - s["slit_w"] / 2, s["raise_h"] + 4 - z,
                                       ri - 2 - u, u - ro - 2]))
    # zip-tie grooves
    for zc in (H - 6.0, H - 24.0):
        cuts.append(np.maximum(ro - s["groove_depth"] - r, np.abs(z - zc) - s["groove_w"] / 2))
    return np.maximum(body, -np.minimum.reduce(cuts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=float, default=0.3)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    b = auto_bounds(stand_sdf, [(-140, 140), (-70, 70), (-5, 140)], step=1.5)
    v, f = mesh(stand_sdf, b, a.res)
    v -= v.min(axis=0)
    info = check(v, f)
    grams = info["volume_cm3"] * 1.24          # PLA, solid
    print("stand:", info, f"~{grams:.0f} g if printed solid (less with sparse infill)")
    write_stl(out / "antenna_stand.stl", v, f, b"antenna_stand")
    write_3mf(out / "antenna_stand.3mf", [("antenna_stand", v, f, 10.0)])


if __name__ == "__main__":
    main()
