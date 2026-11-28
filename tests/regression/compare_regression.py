#!/usr/bin/env python3
"""Compare the outputs of tests/regression/job_regression.sh.
usage: compare_regression.py <jobdir>
Prints, for each test, REF vs NEW (same rank count) and 1 rank vs 2 ranks (same code), and a verdict.
Tolerances: REF vs NEW must agree to round-off (the imports must not change the stout/RHMC path);
1r vs 2r agrees to round-off of a different summation order."""
import glob, os, re, sys

J = sys.argv[1]
fails = []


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


def check(label, a, b, tol):
    rel, mx = vecdiff(a, b)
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
    dh = [float(x) for x in re.findall(r"MPI00 - iterazione \d+:\s+DELTA_ACTION = ([-0-9.e+]+)", t)]
    g = last_file(d, f"test.{m}.gauge.dat*")
    gauge = numbers(g)[1:] if g else []        # drop conf id
    md = last_file(d, f"test.{m}.md_diagnostics.dat*")
    act = []
    if md:
        for line in open(md):
            if line.startswith("GAS"):
                act += [float(x) for x in re.findall(r"[-0-9.]+e?[-+0-9]*", line.split("D")[0]) if re.match(r"^-?[0-9]", x)]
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
    for v in ("ref", "new"):
        check(f"main {m} 1r vs 2r {v}: actions", obs[v, "1r"][2], obs[v, "2r"][2], tol)
        check(f"main {m} 1r vs 2r {v}: gauge obs", obs[v, "1r"][1], obs[v, "2r"][1], tol)
    for g in ("1r", "2r"):
        a, b = obs["ref", g][0], obs["new", g][0]
        if a and b:
            print(f"  dH REF-NEW {g}: {abs(a[0] - b[0]):.2e}")

print("\n== mainrev (reversibility, 1 rank)")
for m in ("dp", "sp"):
    for v in ("ref", "new"):
        f = os.path.join(J, f"rev_{m}_{v}", "out.txt")
        t = open(f, errors="ignore").read() if os.path.exists(f) else ""
        r = re.findall(r"Reversibility test: Conf_error: ([-0-9.e+]+) , momenta_error ([-0-9.e+]+)", t)
        print(f"  {m} {v}: {('conf_error %s  momenta_error %s' % r[-1]) if r else 'NO RESULT'}")
        if not r:
            fails.append(f"rev {m} {v}")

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
        A = {(v, g): numbers(os.path.join(J, f"{x}_{v}_{g}", f)) if os.path.exists(os.path.join(J, f"{x}_{v}_{g}", f)) else []
             for v in ("ref", "new") for g in ("1r", "2r")}
        for g in ("1r", "2r"):
            check(f"{f} REF vs NEW {g}", A["ref", g], A["new", g], tol)
        check(f"{f} 1r vs 2r new", A["new", "1r"], A["new", "2r"], tol)

print(f"\nRESULT: {'PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}")
