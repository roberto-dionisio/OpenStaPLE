#!/usr/bin/env python3
"""Tables for tests/quda/job_solver_val.sh.
usage: compare_solver_val.py <jobdir> [<phase0 4-GPU run dir>]"""
import glob, math, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baseline"))
from summarize_run import parse_md   # noqa: E402

J = sys.argv[1]
P0 = sys.argv[2] if len(sys.argv) > 2 else \
    "/leonardo_scratch/large/userexternal/rdionisi/benchmark/runs/baseline_24c24/job_65414300/4gpu_nomeas"


def load(d):
    md = sorted(glob.glob(os.path.join(d, "md_diagnostics.dat*")))
    go = sorted(glob.glob(os.path.join(d, "gauge_obs*")))
    recs = parse_md(md[-1]) if md else []
    obs = [l.split() for l in open(go[-1]) if not l.startswith("#")] if go else []
    gas = [l.strip() for l in open(md[-1]) if l.startswith("GAS")] if md else []
    return recs, obs, gas


def table(name, d):
    recs, obs, _ = load(d)
    if not recs:
        print(f"\n{name}: no trajectories")
        return None
    print(f"\n### {name} ({len(recs)} traj)\n")
    print("| traj | dH | acc | plaquette | MD s | total s | CG-M tot / MD |")
    print("|------|----|-----|-----------|------|---------|---------------|")
    for i, r in enumerate(recs):
        o = obs[i] if i < len(obs) else ["?"] * 3
        print(f"| {o[0]} | {r['D']:+.6f} | {int(r.get('ACCEPTED', -1))} | {o[2][:14]} | {r.get('MDTIME', 0):.2f} | "
              f"{r.get('TOTTIME', 0):.2f} | {r.get('CGTOT', 0)} / {r.get('CGMD', 0)} |")
    dh = [r["D"] for r in recs]
    n = len(recs)
    sk = recs[1:] if n > 1 else recs          # first trajectory includes QUDA tuning / warm-up
    print(f"\nmeans: <dH> {sum(dh) / n:+.4f}, rms {math.sqrt(sum(x * x for x in dh) / n):.4f}, "
          f"<exp(-dH)> {sum(math.exp(-x) for x in dh) / n:.3f}, acc {sum(r.get('ACCEPTED', 0) for r in recs) / n:.2f}, "
          f"MD {sum(r['MDTIME'] for r in sk) / len(sk):.2f} s, total {sum(r['TOTTIME'] for r in sk) / len(sk):.2f} s "
          f"(traj 2..{n}; traj 1: MD {recs[0]['MDTIME']:.2f} s, total {recs[0]['TOTTIME']:.2f} s)")
    return recs, obs


def diff(name, a, b, nmax=None):
    (ra, oa, _), (rb, ob, _) = load(a), load(b)
    n = min(len(ra), len(rb)) if nmax is None else min(nmax, len(ra), len(rb))
    print(f"\n{name}: {n} common trajectories")
    print("| traj | dH A | dH B | |ddH| | plaq A − B | CG tot A − B | acc A/B |")
    print("|------|------|------|-------|------------|--------------|---------|")
    for i in range(n):
        print(f"| {oa[i][0]} | {ra[i]['D']:+.9f} | {rb[i]['D']:+.9f} | {abs(ra[i]['D'] - rb[i]['D']):.2e} | "
              f"{float(oa[i][2]) - float(ob[i][2]):+.2e} | {ra[i].get('CGTOT', 0) - rb[i].get('CGTOT', 0):+d} | "
              f"{int(ra[i].get('ACCEPTED', -1))}/{int(rb[i].get('ACCEPTED', -1))} |")


def bitwise(name, a, b, n):
    (_, oa, ga), (_, ob, gb) = load(a), load(b)
    same_g = ga[:n] == gb[:n] and len(ga) >= n
    same_o = [x for x in oa[:n]] == [x for x in ob[:n]] and len(oa) >= n
    print(f"\n{name}: first {n} traj, md_diagnostics action lines identical: {same_g}, gauge_obs lines identical: {same_o} "
          f"-> {'PASS (bit-identical)' if same_g and same_o else 'FAIL'}")
    if not (same_g and same_o):
        for x, y in zip(ga[:n], gb[:n]):
            if x != y:
                print("   A:", x, "\n   B:", y)
                break


print("# QUDA solver validation,", J)
print("\n## Old stack Phase 0 (job 65414300, nvhpc 20.9), reference")
table("old stack 4 GPU (P0 4gpu_nomeas)", P0)
for d in ("r4_q0", "r4_q1d", "r4_q1s", "r4_noquda", "r1_q0", "r1_q1d", "r1_q1s"):
    table(d, os.path.join(J, d))
print("\n## (a) nvhpc 24.5 UseQuda 0 vs old stack")
diff("r4_q0 (A) vs old stack P0 (B)", os.path.join(J, "r4_q0"), P0)
print("\n## (b) UseQuda 1 vs UseQuda 0, same binary")
for q in ("r4_q1d", "r4_q1s"):
    diff(f"{q} (A) vs r4_q0 (B)", os.path.join(J, q), os.path.join(J, "r4_q0"))
for q in ("r1_q1d", "r1_q1s"):
    diff(f"{q} (A) vs r1_q0 (B)", os.path.join(J, q), os.path.join(J, "r1_q0"))
print("\n## (c) --with-quda UseQuda 0 vs plain build, same stack")
bitwise("r4_q0 vs r4_noquda", os.path.join(J, "r4_q0"), os.path.join(J, "r4_noquda"), 3)
