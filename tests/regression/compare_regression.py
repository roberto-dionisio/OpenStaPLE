#!/usr/bin/env python3
"""Compare the outputs of tests/regression/job_regression.sh.
usage: compare_regression.py <jobdir>
Prints, for each test, REF vs NEW (same rank count) and 1 rank vs 2 ranks (same code), and a verdict.
Tolerances: REF vs NEW must agree to round-off (the imports must not change the stout/RHMC path);
1r vs 2r agrees to round-off of a different summation order."""
import glob, os, re, sys

J = sys.argv[1]
fails = []
known = []   # tests that fail identically in REF: pre-existing problems, not regressions of NEW


def last_file(d, pat):
    f = sorted(glob.glob(os.path.join(d, pat)))
    return f[-1] if f else None


def numbers(path):
    """all floats of an ASCII file, in order"""
    out = []
    for line in open(path, errors="ignore"):
        if line.startswith("#"):
            continue
        for tok in line.split():
            try:
                out.append(float(tok))
            except ValueError:
                pass
    return out


def vecdiff(a, b):
    if len(a) != len(b) or not a:
        return None, None
    num = sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
    den = sum(x * x for x in a) ** 0.5 or 1.0
    return num / den, max(abs(x - y) for x, y in zip(a, b))


def check(label, a, b, tol, ref_missing=False):
    rel, mx = vecdiff(a, b)
    if rel is None and ref_missing:
        print(f"  {label:44s} not produced, fails in REF too (pre-existing)")
        known.append(label)
        return
    if rel is None:
        print(f"  {label:44s} MISSING/size mismatch ({len(a)} vs {len(b)})")
        fails.append(label)
        return
    ok = rel <= tol
    print(f"  {label:44s} rel.L2 {rel:9.2e}  max|d| {mx:9.2e}  {'ok' if ok else 'FAIL'} (tol {tol:.0e})")
    if not ok:
        fails.append(label)


def main_obs(d, m):
    """dH (from stdout), gauge obs line and md_diagnostics action terms of a main run"""
    t = open(os.path.join(d, "out.txt"), errors="ignore").read() if os.path.exists(os.path.join(d, "out.txt")) else ""
    dh = [float(x.rstrip(".")) for x in re.findall(r"MPI00 - iterazione \d+:\s+DELTA_ACTION = ([-0-9.e+]+)", t)]
    g = last_file(d, f"test.{m}.gauge.dat*")
    gauge = numbers(g)[1:] if g else []        # drop conf id
    md = last_file(d, f"test.{m}.md_diagnostics.dat*")
    act = []
    if md:
        for line in open(md):
            if line.startswith("GAS"):
                act += [float(x) for x in re.findall(r"\b(?:GAS|GAF|MAS|MAF|FAS|FAF)\s+([-+0-9.eE]+)", line)]
    return dh, gauge, act


print(f"regression comparison, {J}")
for m in ("dp", "sp"):
    print(f"\n== main ({m} MD), 1 trajectory, no-random mode")
    obs = {(v, g): main_obs(os.path.join(J, f"main_{m}_{v}_{g}"), m) for v in ("ref", "new") for g in ("1r", "2r")}
    for (v, g), (dh, gauge, act) in obs.items():
        print(f"  {v} {g}: dH = {dh}  plaq/rect/Re,ImP = {gauge}")
    tol = 1e-12 if m == "dp" else 1e-5
    for g in ("1r", "2r"):
        check(f"main {m} REF vs NEW {g}: actions (GAS..FAF)", obs["ref", g][2], obs["new", g][2], tol)
        check(f"main {m} REF vs NEW {g}: gauge obs", obs["ref", g][1], obs["new", g][1], tol)
    # 1r vs 2r: different summation order changes where the CG (residue_md 1e-4, mixed precision) stops, so the
    # agreement is limited by the solver tolerances (residue_metro 1e-8 for the actions), not by round-off.
    # The Polyakov loop is not computed when the time direction is split (ReP = ImP = 0 printed): compare acc/plaq/rect.
    tol12 = 1e-8 if m == "dp" else 1e-5
    for v in ("ref", "new"):
        check(f"main {m} 1r vs 2r {v}: actions", obs[v, "1r"][2], obs[v, "2r"][2], tol12)
        check(f"main {m} 1r vs 2r {v}: acc/plaq/rect", obs[v, "1r"][1][:3], obs[v, "2r"][1][:3], tol12)
    for g in ("1r", "2r"):
        a, b = obs["ref", g][0], obs["new", g][0]
        if a and b:
            print(f"  dH REF-NEW {g}: {abs(a[0] - b[0]):.2e}")

print("\n== topology after the trajectory (cooling TopoCool, stout TopoStout), REF vs NEW")
for m in ("dp", "sp"):
    for g in ("1r", "2r"):
        for f in ("TopoCool", "TopoStout"):
            a = os.path.join(J, f"main_{m}_ref_{g}", f); b = os.path.join(J, f"main_{m}_new_{g}", f)
            if os.path.exists(a) or os.path.exists(b):
                check(f"{f} {m} REF vs NEW {g}", numbers(a) if os.path.exists(a) else [], numbers(b) if os.path.exists(b) else [],
                      1e-12 if m == "dp" else 1e-5)

print("\n== topo_stout (MeasStout 1), REF vs NEW 1r")
fa = {}
for v in ("ref", "new"):
    d = os.path.join(J, f"topo_stout_{v}")
    e = open(os.path.join(d, "err.txt"), errors="ignore").read() if os.path.exists(os.path.join(d, "err.txt")) else ""
    fa[v] = (re.findall(r"FATAL ERROR.*", e) or [""])[0]
    print(f"  {v}: {'FATAL: ' + fa[v][:100] if fa[v] else 'ran'}")
if fa.get("ref") and fa.get("new"):
    known.append("topo_stout (aborts in REF too)")
elif fa.get("new") and not fa.get("ref"):
    fails.append("topo_stout aborts only in NEW")
else:
    a = os.path.join(J, "topo_stout_ref", "TopoStout"); b = os.path.join(J, "topo_stout_new", "TopoStout")
    if os.path.exists(a) or os.path.exists(b):
        check("TopoStout REF vs NEW 1r", numbers(a) if os.path.exists(a) else [], numbers(b) if os.path.exists(b) else [], 1e-12)

print("\n== hex_smearing_test 2 12345 (REF vs NEW, 1 rank)")
ha, hb = os.path.join(J, "hex_ref", "out.txt"), os.path.join(J, "hex_new", "out.txt")
if os.path.exists(ha) and os.path.exists(hb):
    ta, tb = open(ha).read(), open(hb).read()
    print("  " + ("identical output" if ta == tb else "OUTPUT DIFFERS"), "| NEW:", (re.findall(r"PASSED.*|FAILED.*", tb) or ["no verdict"])[0])
    if ta != tb or "PASSED" not in tb:
        fails.append("hex_smearing_test")
    check("hex_smearing_test numbers", numbers(ha), numbers(hb), 1e-13)
else:
    print("  not run")

print("\n== mainrev (reversibility, 1 rank)")
for m in ("dp", "sp"):
    for v in ("ref", "new"):
        f = os.path.join(J, f"rev_{m}_{v}", "out.txt")
        t = open(f, errors="ignore").read() if os.path.exists(f) else ""
        r = re.findall(r"Reversibility test: Conf_error: ([-0-9.e+]+) , momenta_error ([-0-9.e+]+)", t)
        print(f"  {m} {v}: {('conf_error %s  momenta_error %s' % r[-1]) if r else 'NO RESULT'}")
        if not r:
            fe = re.findall(r"FATAL ERROR.*", open(os.path.join(J, f"rev_{m}_{v}", "err.txt"), errors="ignore").read()) \
                if os.path.exists(os.path.join(J, f"rev_{m}_{v}", "err.txt")) else []
            if fe:
                print(f"      {fe[0][:110]}")
            refr = re.findall(r"Reversibility test: Conf_error", open(os.path.join(J, f"rev_{m}_ref", "out.txt"), errors="ignore").read()) \
                if os.path.exists(os.path.join(J, f"rev_{m}_ref", "out.txt")) else []
            (known if not refr else fails).append(f"rev {m} {v}")

for x, files in (("dd", ["test_fermion_result_doe2", "test_fermion_result_deo2", "test_fermion_result_fulldirac2",
                         "sp_test_fermion_result_doe2", "sp_test_fermion_result_deo2", "sp_test_fermion_result_fulldirac2"]),
                 ("inv", None)):
    print(f"\n== {'dirac (deo_doe_test)' if x == 'dd' else 'inv (inverter_multishift_test)'}")
    if files is None:
        files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(J, "inv_ref_1r", "*fermion_shift_*.dat")))
        if not files:
            print("  no result files")
            fails.append("inv files")
    for f in files:
        tol = 1e-5 if f.startswith("sp_") else 1e-12
        tol12 = tol if x == "dd" else max(tol, 1e-7)   # inverter: 1r vs 2r limited by the solver residue (1e-8)
        A = {(v, g): numbers(os.path.join(J, f"{x}_{v}_{g}", f)) if os.path.exists(os.path.join(J, f"{x}_{v}_{g}", f)) else []
             for v in ("ref", "new") for g in ("1r", "2r")}
        for g in ("1r", "2r"):
            check(f"{f} REF vs NEW {g}", A["ref", g], A["new", g], tol, ref_missing=not A["ref", g])
        check(f"{f} 1r vs 2r new", A["new", "1r"], A["new", "2r"], tol12, ref_missing=not A["ref", "2r"])

if known:
    print(f"\npre-existing failures (identical in REF, not regressions): {', '.join(known)}")
print(f"\nRESULT: {'PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}" + (" (see pre-existing failures above)" if known else ""))
