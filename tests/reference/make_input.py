#!/usr/bin/env python3
"""Writes the OpenStaPLE input files of the reference datasets (tests/reference/README.md).
usage: make_input.py <dataset> <nranks> <out_input>
  L24    : copy of the production input new_LCP/L24_T24_b3.750 (runs/baseline_24c24/ref/input), 2+1 flavours,
           Charge 0, mu 0, maps t0 x1 y2 z3 (z split)
  L8q    : same action/algorithm on 8^4, maps x0 y1 z2 t3 (t split), CHARGED flavour set:
           up (m 0.02, q +2, 1 pf), down (m 0.02, q -1, 2 pf), strange (m 0.06, q -1, 1 pf), all MuOverPiT 0.3,
           background field quanta ex 1 ey -1 ez 2 bx -1 by 1 bz 3
  L8therm: input of the 8^4 thermalisation run (production flavours, maps x0 y1 z2 t3)"""
import re, sys

REF = "/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/ref/input"
ds, nr, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
s = open(REF).read()


def setp(s, key, val):
    s2, n = re.subn(rf"(?m)^{key}\s+.*$", f"{key:<30s}{val}", s)
    if n == 0:
        raise SystemExit(f"key {key} not found")
    return s2


s = setp(s, "NRanks", nr)
s = setp(s, "NProcPerNode", min(nr, 4))
s = setp(s, "MeasCool", 0)
s = setp(s, "SaveDiagnostics", 0)
s = setp(s, "VerbosityLv", 1)
if ds in ("L8q", "L8therm"):
    for k, v in (("nx", 8), ("ny", 8), ("nz", 8), ("nt", 8), ("xmap", 0), ("ymap", 1), ("zmap", 2), ("tmap", 3)):
        s = setp(s, k, v)
if ds == "L8q":
    fl = ""
    for name, m, q, nps in (("up", 0.02, 2, 1), ("down", 0.02, -1, 2), ("strange", 0.06, -1, 1)):
        fl += (f"FlavourParameters\nMass                          {m}\nDegeneracy                    1\n"
               f"PseudoFermions                {nps}\nName                          {name}\nCharge                        {q}\n"
               f"MuOverPiT                     0.3\n\n")
    s = re.sub(r"(?s)FlavourParameters.*?(?=BackgroundFieldParameters)", fl, s)
    for k, v in (("ex", 1), ("ey", -1), ("ez", 2), ("bx", -1), ("by", 1), ("bz", 3)):
        s = setp(s, k, v)
open(out, "w").write(s)
