#!/usr/bin/env python3
"""GPU time breakdown by phase from an Nsight Systems profile of OpenStaPLE (OpenACC kernels are named
<function>_<line>_gpu). Kernels are attributed to the source file defining <function> (grep of src/) and then
to a phase. Uses `nsys stats` (gpukernsum, gpumemtimesum, cudaapisum) of the SDK 20.9 nsys.
usage: nsys_breakdown.py <report.qdrep> [ntraj] [md_seconds_per_traj]"""
import csv, glob, io, os, re, subprocess, sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NSYS = "/leonardo/home/userexternal/ecalore0/nvidia/hpc_sdk/Linux_x86_64/20.9/profilers/Nsight_Systems/bin/nsys"
rep = sys.argv[1]
ntraj = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
mdt = float(sys.argv[3]) if len(sys.argv) > 3 else None

# function -> source file
f2f = {}
for f in glob.glob(os.path.join(REPO, "src", "*", "*.c")):
    for line in open(f, errors="ignore"):
        m = re.match(r"^[A-Za-z_][\w \t\*]*?\b([A-Za-z_]\w*)\s*\(", line)
        if m and not line.rstrip().endswith(";") and m.group(1) not in ("if", "for", "while", "return", "sizeof"):
            f2f.setdefault(m.group(1), os.path.relpath(f, os.path.join(REPO, "src")))


def phase(func, src):
    s = src or ""
    b = os.path.basename(s).replace("sp_", "")
    if b == "fermion_matrix.c":
        return "solver: Dirac Deo/Doe"
    if b in ("fermionic_utilities.c", "inverter_multishift_full.c", "inverter_full.c", "inverter_mixedp.c",
             "float_double_conv.c") and "conf" not in func:
        return "solver: BLAS/linalg"
    if b in ("fermion_force.c", "fermion_force_utilities.c"):
        return "fermion force"
    if b == "stouting.c":
        if re.search(r"sigma|lambda|RHO_times|force|PEZZO", func, re.I):
            return "stout force chain rule"
        return "stouting (forward)"
    if b in ("ipdot_gauge.c", "plaquettes.c", "rectangles.c", "topological_force.c"):
        return "gauge force (staples, ipdot)"
    if b in ("md_integrator.c", "su3_utilities.c", "update_versatile.c"):
        return "link/momentum update"
    if b in ("su3_measurements.c", "cooling.c", "gauge_meas.c", "polyakov.c", "measure_topo.c", "action.c"):
        return "measurements/action"
    if b == "find_min_max.c":
        return "min/max eigenvalue (rat. approx rescale)"
    if b == "random_assignement.c" or b == "random.c":
        return "random fields"
    return "other: " + (s or func)


def stats(report):
    out = subprocess.run([NSYS, "stats", "-q", "-r", report, "-f", "csv", "-o", "-", rep], capture_output=True, text=True)
    txt = out.stdout
    i = txt.find('"Time(%)"') if '"Time(%)"' in txt else txt.find("Time(%)")
    if i < 0:
        sys.stderr.write(out.stdout[-2000:] + out.stderr[-2000:])
        return []
    return list(csv.DictReader(io.StringIO(txt[i:])))


def col(r, *names):
    for n in names:
        for k in r:
            if k.strip('"').startswith(n):
                return r[k]
    return None


kern = stats("gpukernsum")
tot = {}
for r in kern:
    name = col(r, "Name")
    t = float(col(r, "Total Time", "Total Time (ns)"))
    func = re.sub(r"_\d+(_gpu.*)?$", "", name.split("(")[0])
    p = phase(func, f2f.get(func))
    tot.setdefault(p, [0.0, {}])
    tot[p][0] += t
    tot[p][1][func] = tot[p][1].get(func, 0.0) + t
S = sum(v[0] for v in tot.values())
print(f"GPU kernel time: {S / 1e9:.2f} s total, {S / 1e9 / ntraj:.2f} s per trajectory" +
      (f" (MD wall {mdt:.2f} s/traj -> kernels busy {100 * S / 1e9 / ntraj / mdt:.0f}%)" if mdt else ""))
print("| phase | s/traj | % of kernel time | top kernels |")
print("|-------|--------|------------------|-------------|")
for p, (t, fs) in sorted(tot.items(), key=lambda kv: -kv[1][0]):
    top = ", ".join(f"{k} {100 * v / S:.1f}%" for k, v in sorted(fs.items(), key=lambda kv: -kv[1])[:3])
    print(f"| {p} | {t / 1e9 / ntraj:.3f} | {100 * t / S:.1f} | {top} |")
mem = stats("gpumemtimesum")
if mem:
    print("\nmemory operations:")
    for r in mem:
        print(f"  {col(r, 'Operation', 'Name')}: {float(col(r, 'Total Time')) / 1e9 / ntraj:.3f} s/traj, count {col(r, 'Count', 'Operations')}")
api = stats("cudaapisum")
if api:
    print("\nCUDA API (host side), top 6:")
    for r in api[:6]:
        print(f"  {col(r, 'Name')}: {float(col(r, 'Total Time')) / 1e9 / ntraj:.3f} s/traj ({col(r, 'Time(%)')}%), calls {col(r, 'Num Calls', 'Calls')}")
