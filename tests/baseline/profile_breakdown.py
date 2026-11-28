#!/usr/bin/env python3
"""GPU time breakdown by phase of an OpenStaPLE run, from
   --acc  <file>    PGI_ACC_TIME output of one rank (tests/baseline/acc_time_rank0.sh writes acc_time_r0.txt), or
   --nsys <report>  an Nsight Systems report (.nsys-rep/.qdrep; uses `nsys stats`; OpenACC kernels are <func>_<line>_gpu)
usage: profile_breakdown.py --acc|--nsys <file> [--ntraj N] [--md SECONDS_PER_TRAJ] [--nsysbin PATH]
Kernels are attributed to the source file that defines the function (grep of src/) and then to a phase."""
import argparse, csv, glob, io, os, re, subprocess, sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--acc")
ap.add_argument("--nsys")
ap.add_argument("--ntraj", type=float, default=1.0)
ap.add_argument("--md", type=float, default=None, help="wall seconds per trajectory (unprofiled), for the busy fraction")
ap.add_argument("--nsysbin", default="/leonardo/prod/opt/compilers/cuda/12.2/none/bin/nsys")
a = ap.parse_args()

f2f = {}
for f in glob.glob(os.path.join(REPO, "src", "*", "*.c")):
    for line in open(f, errors="ignore"):
        m = re.match(r"^[A-Za-z_][\w \t\*]*?\b([A-Za-z_]\w*)\s*\(", line)
        if m and not line.rstrip().endswith(";") and m.group(1) not in ("if", "for", "while", "return", "sizeof"):
            f2f.setdefault(m.group(1), os.path.basename(f))


def phase(func, src):
    b = (src or f2f.get(func, "")).replace("sp_", "")
    if b == "fermion_matrix.c":
        return "solver: Dirac Deo/Doe"
    if b in ("fermionic_utilities.c", "inverter_multishift_full.c", "inverter_full.c", "inverter_mixedp.c", "float_double_conv.c"):
        return "solver: BLAS/linalg + precision conv."
    if b in ("fermion_force.c", "fermion_force_utilities.c"):
        return "fermion force (outer products, sums)"
    if b == "stouting.c":
        if re.search(r"sigma|lambda|RHO_times|force|PEZZO", func, re.I):
            return "stout force chain rule"
        return "stouting (forward smearing)"
    if b in ("ipdot_gauge.c", "plaquettes.c", "rectangles.c", "topological_force.c"):
        return "gauge force (staples, ipdot)"
    if b in ("md_integrator.c", "su3_utilities.c", "update_versatile.c"):
        return "link/momentum update, su3 utils"
    if b in ("su3_measurements.c", "cooling.c", "gauge_meas.c", "polyakov.c", "measure_topo.c", "action.c", "main.c"):
        return "measurements/action/main"
    if b == "find_min_max.c":
        return "min/max eigenvalue"
    if b in ("random_assignement.c", "random.c"):
        return "random fields"
    return "other: " + (b or func)


kern, xfer = {}, {}   # (func, file) -> us
if a.acc:
    src = fun = None
    mode = None
    for line in open(a.acc, errors="ignore"):
        if line.startswith("/"):
            src = os.path.basename(line.strip())
            continue
        m = re.match(r"^\s{2}(\S+)\s+NVIDIA", line)
        if m:
            fun = m.group(1)
            continue
        if "kernel launched" in line:
            mode = "k"
        elif re.search(r"data (copyin|copyout) transfers", line):
            mode = "x"
        m = re.search(r"(device|elapsed) time\(us\): total=([0-9,]+)", line)
        if m and fun and mode:
            t = int(m.group(2).replace(",", ""))
            d = kern if mode == "k" else xfer
            d[(fun, src)] = d.get((fun, src), 0) + t
            mode = None
else:
    def stats(report):
        out = subprocess.run([a.nsysbin, "stats", "-q", "-r", report, "-f", "csv", "-o", "-", a.nsys],
                             capture_output=True, text=True)
        txt = out.stdout
        i = txt.find("Time")
        while i > 0 and txt[i - 1] not in "\n\"":
            i = txt.find("Time", i + 1)
        if i < 0:
            sys.stderr.write(out.stderr[-2000:])
            return []
        return list(csv.DictReader(io.StringIO(txt[i - 1 if txt[i - 1] == '"' else i:])))

    def col(r, *names):
        for n in names:
            for k in r:
                if k and k.strip('"').startswith(n):
                    return r[k]
        return None
    for r in stats("gpukernsum") or stats("cuda_gpu_kern_sum"):
        name = col(r, "Name")
        func = re.sub(r"_\d+(_gpu.*)?$", "", name.split("(")[0])
        kern[(func, None)] = kern.get((func, None), 0) + float(col(r, "Total Time")) / 1e3
    for r in stats("gpumemtimesum") or stats("cuda_gpu_mem_time_sum"):
        xfer[(col(r, "Operation", "Name"), "memops")] = float(col(r, "Total Time")) / 1e3

tot = {}
for (func, src), t in kern.items():
    p = phase(func, src)
    tot.setdefault(p, [0.0, {}])
    tot[p][0] += t
    tot[p][1][func] = tot[p][1].get(func, 0) + t
S = sum(v[0] for v in tot.values())
X = sum(xfer.values())
n = a.ntraj
print(f"GPU kernel time {S / 1e6:.2f} s = {S / 1e6 / n:.2f} s/traj (over {n:g} traj incl. setup); data transfers "
      f"{X / 1e6 / n:.2f} s/traj" + (f"; unprofiled MD wall {a.md:.2f} s/traj" if a.md else ""))
print("\n| phase | s/traj | % of GPU kernel time | top kernels (share of total) |")
print("|-------|--------|----------------------|------------------------------|")
for p, (t, fs) in sorted(tot.items(), key=lambda kv: -kv[1][0]):
    top = ", ".join(f"{k} {100 * v / S:.1f}%" for k, v in sorted(fs.items(), key=lambda kv: -kv[1])[:3])
    print(f"| {p} | {t / 1e6 / n:.3f} | {100 * t / S:.1f} | {top} |")
if xfer:
    print("\nlargest data transfers (s/traj):", ", ".join(f"{k[0]} [{k[1]}] {v / 1e6 / n:.3f}" for k, v in
                                                     sorted(xfer.items(), key=lambda kv: -kv[1])[:6]))
