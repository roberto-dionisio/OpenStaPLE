#!/usr/bin/env python3
"""Per-trajectory summary of an OpenStaPLE run directory (md_diagnostics.dat*, gauge_obs*, out.txt).
usage: summarize_run.py <rundir> [<rundir> ...]      (markdown tables on stdout)
Columns: traj id, dH, accepted, plaquette, MD time, MD setup, Metropolis, total update, total with
measurements (TOTTIME), CG-M iterations (total / MD / first inv / last inv), CG ms per iteration (rank 0)."""
import glob, math, os, re, statistics as st, sys


def parse_md(path):
    recs, cur = [], None
    for line in open(path, errors="ignore"):
        m = re.match(r"^GAS .* D ([-0-9.e+]+)", line)
        if m:
            cur = {"D": float(m.group(1))}
            recs.append(cur)
            continue
        if cur is None:
            continue
        for k in ("TOTUPDATETIME", "MDTIME", "METROTIME", "MDSETUPTIME", "OLDCONFSAVETIME", "TOTTIME", "ACCEPTED"):
            m = re.match(r"^%s\s+([-0-9.e+]+)" % k, line)
            if m:
                cur[k] = float(m.group(1))
        m = re.match(r"^CG-M-iters\[(\w+)\]\s+(\d+)", line)
        if m:
            cur["CG" + m.group(1)] = int(m.group(2))
    return recs


def summarize(d):
    md = sorted(glob.glob(os.path.join(d, "md_diagnostics.dat*")))
    go = sorted(glob.glob(os.path.join(d, "gauge_obs*")))
    if not md:
        print(f"\n{d}: no md_diagnostics file")
        return
    recs = parse_md(md[-1])
    obs = [l.split() for l in open(go[-1]) if not l.startswith("#")] if go else []
    out = open(os.path.join(d, "out.txt"), errors="ignore").read() if os.path.exists(os.path.join(d, "out.txt")) else ""
    loops = [(float(a), int(b)) for a, b in re.findall(r"Timing Loops\s*:\s*([0-9.e+-]+) / (\d+) \(", out)]
    nr = re.search(r"^NRanks\s+(\d+)", open(os.path.join(d, "input")).read(), re.M)
    nr = int(nr.group(1)) if nr else 1
    print(f"\n### {os.path.basename(os.path.normpath(d))}  ({nr} ranks, {len(recs)} trajectories)\n")
    print("| traj | dH | acc | plaquette | MD s | MD setup s | Metro s | update s | total s | CG-M tot / MD / FI / LI |")
    print("|------|----|-----|-----------|------|------------|---------|----------|---------|-------------------------|")
    for i, r in enumerate(recs):
        o = obs[i] if i < len(obs) else ["?", "?", "?"]
        print(f"| {o[0]} | {r['D']:+.4f} | {int(r.get('ACCEPTED', -1))} | {o[2][:12]} | {r.get('MDTIME', float('nan')):.2f} | "
              f"{r.get('MDSETUPTIME', float('nan')):.2f} | {r.get('METROTIME', float('nan')):.2f} | {r.get('TOTUPDATETIME', float('nan')):.2f} | "
              f"{r.get('TOTTIME', float('nan')):.2f} | {r.get('CGTOT', 0)} / {r.get('CGMD', 0)} / {r.get('CGFI', 0)} / {r.get('CGLI', 0)} |")
    if recs:
        def ms(k):
            v = [r[k] for r in recs if k in r]
            return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (float("nan"), 0.0)
        dh = [r["D"] for r in recs]
        acc = [r.get("ACCEPTED", 0) for r in recs]
        pl = [float(o[2]) for o in obs[:len(recs)]]
        # CG timing: every rank prints the same line; with nr ranks take every nr-th
        lp = loops[::nr] if nr > 1 else loops
        it = sum(b for a, b in lp)
        cgms = 1e3 * sum(a for a, b in lp) / it if it else float("nan")
        print(f"\nmeans: MD {ms('MDTIME')[0]:.2f}±{ms('MDTIME')[1]:.2f} s, update {ms('TOTUPDATETIME')[0]:.2f} s, "
              f"total {ms('TOTTIME')[0]:.2f}±{ms('TOTTIME')[1]:.2f} s, acc {st.mean(acc):.2f}, <dH> {st.mean(dh):+.4f}, "
              f"rms dH {math.sqrt(st.mean([x * x for x in dh])):.4f}, <exp(-dH)> {st.mean([math.exp(-x) for x in dh]):.3f}, "
              f"<plaq> {st.mean(pl) if pl else float('nan'):.6f}, CG-M iters {ms('CGTOT')[0]:.0f} (MD {ms('CGMD')[0]:.0f}), "
              f"CG {cgms:.3f} ms/iter (multishift loops, rank 0)")


for d in sys.argv[1:]:
    summarize(d)
