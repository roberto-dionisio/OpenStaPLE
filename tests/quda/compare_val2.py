#!/usr/bin/env python3
"""Tables for tests/quda/job_solver_val2.sh: QUDA device staging (dev1) vs host staging (dev0), residual check off
(rc0) vs on, vs UseQuda 0 (q0), on 1 and 4 GPUs; and the PT old-stack vs new-stack comparison.
usage: compare_val2.py <jobdir>"""
import glob, math, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baseline"))
from summarize_run import parse_md   # noqa: E402

J = sys.argv[1]


def load(d):
    md = sorted(glob.glob(os.path.join(d, "md_diagnostics.dat*")))
    go = sorted(glob.glob(os.path.join(d, "gauge_obs*")))
    recs = parse_md(md[-1]) if md else []
    obs = [l.split() for l in open(go[-1]) if not l.startswith("#")] if go else []
    gas = [l.strip() for l in open(md[-1]) if l.startswith("GAS")] if md else []
    return recs, obs, gas


def summary(tag, d):
    r, o, _ = load(d)
    if not r:
        print(f"  {tag}: no trajectories")
        return
    n = len(r); sk = r[1:] or r
    dh = [x["D"] for x in r]
    print(f"  {tag:8s} {n} traj  acc {sum(x.get('ACCEPTED', 0) for x in r) / n:.2f}  <dH> {sum(dh) / n:+.4f}  "
          f"<exp(-dH)> {sum(math.exp(-x) for x in dh) / n:.3f}  MD {sum(x['MDTIME'] for x in sk) / len(sk):.2f} s  "
          f"total {sum(x['TOTTIME'] for x in sk) / len(sk):.2f} s  CG-M/traj {sum(x.get('CGTOT', 0) for x in r) / n:.0f}")


def bitwise(a, b):
    _, oa, ga = load(a); _, ob, gb = load(b)
    n = min(len(ga), len(gb))
    same = n > 0 and ga[:n] == gb[:n] and oa[:n] == ob[:n] and len(ga) == len(gb)
    return same, n


def maxdiff(a, b):
    ra, oa, _ = load(a); rb, ob, _ = load(b)
    n = min(len(ra), len(rb))
    if not n:
        return None
    return (max(abs(ra[i]["D"] - rb[i]["D"]) for i in range(n)), max(abs(float(oa[i][2]) - float(ob[i][2])) for i in range(n)),
            all(ra[i].get("ACCEPTED") == rb[i].get("ACCEPTED") for i in range(n)), n)


for g in ("4", "1"):
    print(f"\n== {g} GPU(s)")
    for c in ("q0", "s_dev1", "s_dev0", "s_rc0"):
        summary(c, os.path.join(J, f"r{g}_{c}"))
    for a, b, what in (("s_dev1", "s_dev0", "device staging vs host staging"), ("s_rc0", "s_dev1", "QudaResidualCheck 0 vs 1")):
        same, n = bitwise(os.path.join(J, f"r{g}_{a}"), os.path.join(J, f"r{g}_{b}"))
        print(f"  {a} vs {b} ({what}): {n} traj, action lines + gauge_obs {'BIT-IDENTICAL' if same else 'DIFFER'}")
        if not same:
            m = maxdiff(os.path.join(J, f"r{g}_{a}"), os.path.join(J, f"r{g}_{b}"))
            if m:
                print(f"      max|ddH| {m[0]:.2e}  max|dplaq| {m[1]:.2e}  same accept {m[2]}")
    m = maxdiff(os.path.join(J, f"r{g}_s_dev1"), os.path.join(J, f"r{g}_q0"))
    if m:
        print(f"  s_dev1 vs q0: max|ddH| {m[0]:.2e}  max|dplaq| {m[1]:.2e}  same accept/reject {m[2]} ({m[3]} traj)")

print("\n== parallel tempering, old stack (nvhpc 20.9) vs new stack (nvhpc 24.5), same seed")
num = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?")
for v, lab in (("a", "4 replicas x 1 rank, 12^4"), ("b", "2 replicas x 2 ranks, 12^3x(2x6)")):
    A, B = os.path.join(J, f"pt_{v}_old"), os.path.join(J, f"pt_{v}_new")
    print(f"  {lab}:")
    for pat in ("gauge_obs*", "swap_acc.dat", "hmc_acc.dat", "label_path.dat", "defect_dSdc.dat", "TopoCool"):
        fa = sorted(glob.glob(os.path.join(A, pat))); fb = sorted(glob.glob(os.path.join(B, pat)))
        if not fa or not fb:
            print(f"    {pat:16s} missing ({len(fa)}/{len(fb)})")
            continue
        xa = [float(x) for l in open(fa[-1]) if not l.startswith("#") for x in num.findall(l)]
        xb = [float(x) for l in open(fb[-1]) if not l.startswith("#") for x in num.findall(l)]
        if len(xa) != len(xb):
            print(f"    {pat:16s} size differs {len(xa)} vs {len(xb)}")
            continue
        mx = max((abs(p - q) for p, q in zip(xa, xb)), default=0.0)
        rel = max((abs(p - q) / max(abs(p), 1e-300) for p, q in zip(xa, xb) if p), default=0.0)
        print(f"    {pat:16s} {len(xa):5d} numbers  max|d| {mx:.2e}  max rel {rel:.2e}  {'identical' if mx == 0 else ''}")
    for d, tag in ((A, "old"), (B, "new")):
        sw = sorted(glob.glob(os.path.join(d, "swap_acc.dat")))
        if sw:
            rows = [l.split() for l in open(sw[-1]) if not l.startswith("#")]
            acc = [sum(int(r[k]) for r in rows) for k in range(1, len(rows[0]))] if rows else []
            print(f"    swaps accepted per pair ({tag}): {acc} over {len(rows)} steps")
