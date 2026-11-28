#!/usr/bin/env python3
"""Reader for the OpenStaPLE reference-data files (format OSPREF1, tests/reference/README.md).

    import ospref
    h, meta, a = ospref.read("conf_smeared.osp")      # header dict, metadata dict, numpy array
    # a.shape: LINK  -> (nfields, nt, nz, ny, nx, 4, 3, 3) complex128   (parity ALL)
    #          VEC   -> (nfields, nsites, 3) complex128, site r = lex/2 of the sites of that parity
    #          LREAL -> (nfields, nt, nz, ny, nx, 4) float64
    full = ospref.vec_to_full(h, a[0])                  # (nt,nz,ny,nx,3), zeros on the other parity
    re, im = ospref.gauss(seed, stream, lex, colour)    # the seeded Gaussian generator of the dumps

Command line:
    ospref.py info  <file.osp>                 header + metadata
    ospref.py cmp   <dirA> <dirB> [tol]        compare all .osp files of two dump directories
    ospref.py check <dir>                      self-consistency checks of one dump directory
"""
import json, os, struct, sys
import numpy as np

HDR = struct.Struct("<8s i i 4i i i q q q 64s")   # 128 bytes
KIND = {1: "LINK", 2: "VEC", 3: "LREAL"}
PAR = {0: "EVEN", 1: "ODD", 2: "ALL"}


def read(path, meta_only=False):
    with open(path, "rb") as f:
        raw = f.read(HDR.size)
        magic, ver, kind, nx, ny, nz, nt, par, nf, ns, ml, pd, _ = HDR.unpack(raw)
        if not magic.startswith(b"OSPREF1") or ver != 1:
            raise ValueError(f"{path}: not an OSPREF1 file")
        meta = json.loads(f.read(ml).decode())
        h = dict(kind=KIND[kind], dims=(nx, ny, nz, nt), parity=PAR[par], nfields=nf, nsites=ns, payload=pd)
        if meta_only:
            return h, meta, None
        d = np.fromfile(f, dtype="<f8", count=nf * ns * pd)
    if kind == 1:
        a = d.view(np.complex128).reshape(nf, nt, nz, ny, nx, 4, 3, 3)
    elif kind == 2:
        a = d.view(np.complex128).reshape(nf, ns, 3)
    else:
        a = d.reshape(nf, nt, nz, ny, nx, 4)
    return h, meta, a


def parity_mask(dims):
    nx, ny, nz, nt = dims
    t, z, y, x = np.meshgrid(np.arange(nt), np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    return (x + y + z + t) % 2


def vec_to_full(h, v):
    """single-parity vector (nsites,3) -> (nt,nz,ny,nx,3) with zeros on the other parity"""
    nx, ny, nz, nt = h["dims"]
    full = np.zeros((nt * nz * ny * nx, 3), np.complex128)
    lex = np.arange(nt * nz * ny * nx)
    par = parity_mask(h["dims"]).reshape(-1)
    sel = par == {"EVEN": 0, "ODD": 1}[h["parity"]]
    full[lex[sel]] = v[lex[sel] // 2]
    return full.reshape(nt, nz, ny, nx, 3)


M64 = (1 << 64) - 1


def _splitmix64(z):
    z = (z + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def gauss(seed, stream, lex, c):
    """the seeded generator (python ints, one value): Re, Im ~ N(0, 1/2)"""
    base = (seed * 0x9E3779B97F4A7C15 + stream * 0xBF58476D1CE4E5B9) & M64
    i = 2 * (3 * lex + c)
    u0 = ((_splitmix64((base + i) & M64) >> 11) + 1) * 2.0 ** -53
    u1 = ((_splitmix64((base + i + 1) & M64) >> 11) + 1) * 2.0 ** -53
    r = np.sqrt(-np.log(u0))
    return r * np.cos(2 * np.pi * u1), r * np.sin(2 * np.pi * u1)


def _relerr(a, b):
    n = np.linalg.norm(a)
    return np.linalg.norm(a - b) / (n if n else 1.0), float(np.max(np.abs(a - b))) if a.size else 0.0


def cmp_dirs(A, B, tol=1e-10):
    bad = 0
    for f in sorted(x for x in os.listdir(A) if x.endswith(".osp")):
        if not os.path.exists(os.path.join(B, f)):
            print(f"  {f:40s} MISSING in {B}")
            bad += 1
            continue
        ha, ma, a = read(os.path.join(A, f))
        hb, mb, b = read(os.path.join(B, f))
        if ha != hb:
            print(f"  {f:40s} header differs: {ha} vs {hb}")
            bad += 1
            continue
        rel, mx = _relerr(a, b)
        ok = rel <= tol
        bad += not ok
        print(f"  {f:40s} rel.L2 {rel:9.2e}  max|d| {mx:9.2e}  {'ok' if ok else 'DIFF'}")
    print("RESULT:", "AGREE" if not bad else f"{bad} file(s) differ beyond {tol:g}")
    return bad


def su3_check(u):
    """max |U U^dag - 1| and max |det U - 1| over a LINK array (..., 3, 3)"""
    uu = np.einsum("...ij,...kj->...ik", u, u.conj()) - np.eye(3)
    return float(np.max(np.abs(uu))), float(np.max(np.abs(np.linalg.det(u) - 1)))


def hop(U, th, v):
    """OSP's 1/2-normalised staggered hop, both parities: (D v)(x) = 1/2 sum_mu [e^{i th_mu(x)} U_mu(x) v(x+mu)
    - e^{-i th_mu(x-mu)} U_mu(x-mu)^dag v(x-mu)];  U (nt,nz,ny,nx,4,3,3), th (...,4), v (nt,nz,ny,nx,3)"""
    Ut = np.exp(1j * th)[..., None, None] * U
    out = np.zeros_like(v)
    for mu in range(4):
        ax = 3 - mu
        out += np.einsum("...ij,...j->...i", Ut[..., mu, :, :], np.roll(v, -1, axis=ax))
        Um = np.roll(Ut[..., mu, :, :], 1, axis=ax)
        out -= np.einsum("...ji,...j->...i", Um.conj(), np.roll(v, 1, axis=ax))
    return 0.5 * out


def check_dir(D):
    """consistency checks that need no OpenStaPLE: SU(3)-ness, seeded fields regenerable, anti-hermiticity"""
    s = json.load(open(os.path.join(D, "summary.json")))
    print(f"{D}: {s.get('action_type')} dims {s.get('dims_xyzt')} ranks {s.get('nranks')} conf {s.get('conf_file')}")
    for nm in ("conf_thin", "conf_smeared"):
        h, m, u = read(os.path.join(D, nm + ".osp"))
        print(f"  {nm}: max|UU^+-1| {su3_check(u[0])[0]:.2e}  max|detU-1| {su3_check(u[0])[1]:.2e}")
        if nm == "conf_thin":
            pl = 0.0
            for mu in range(4):
                for nu in range(mu + 1, 4):
                    U = u[0]
                    a = U[..., mu, :, :]
                    b = np.roll(U[..., nu, :, :], -1, axis=3 - mu)
                    c = np.roll(U[..., mu, :, :], -1, axis=3 - nu)
                    d = U[..., nu, :, :]
                    P = np.einsum("...ij,...jk,...lk,...ml->...im", a, b, c.conj(), d.conj())
                    pl += np.trace(P, axis1=-2, axis2=-1).real.sum()
            print(f"  plaquette sum ReTr: numpy {pl:.12f}  OSP {s['sum_ReTr_plaq']:.12f}")
    for nm in ("gauge_force", "fermion_force"):
        p = os.path.join(D, nm + ".osp")
        if os.path.exists(p):
            h, m, f = read(p)
            ah = np.max(np.abs(f[0] + np.conj(np.swapaxes(f[0], -1, -2))))
            tr = np.max(np.abs(np.trace(f[0], axis1=-2, axis2=-1)))
            print(f"  {nm}: max|F+F^+| {ah:.2e}  max|TrF| {tr:.2e}  |F| {np.linalg.norm(f[0]):.6e}")
    for fl in s.get("flavours", []):
        p = os.path.join(D, f"phases_{fl['name']}.osp")
        if not os.path.exists(p):
            continue
        h, m, th = read(p)
        nx, ny, nz, nt = h["dims"]
        t, z, y, x = np.meshgrid(np.arange(nt), np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        eta = np.stack([np.ones_like(x), (-1) ** x, (-1) ** (x + y), (-1) ** (x + y + z)], axis=-1).astype(float)
        eta[..., 3] *= np.where(t == nt - 1, -1.0, 1.0)          # antiperiodic time BC
        if fl["charge"] == 0 and fl["mu_over_pi_T"] == 0:
            print(f"  phases_{fl['name']}: max|cos(theta) - eta*bc| {np.max(np.abs(np.cos(th[0]) - eta)):.2e} (KS phases in physical x,y,z,t)")
        else:
            # remove eta*bc, the rest is the U(1)+mu phase; mu: + pi*mu/nt on every t link
            rest = np.angle(np.exp(1j * th[0]) * eta)
            print(f"  phases_{fl['name']}: U(1)+mu part: t-links mean {rest[..., 3].mean():+.6f} (pi*mu/nt = {np.pi * fl['mu_over_pi_T'] / nt:+.6f} "
                  f"if the B/E twist averages out), max|angle| {np.max(np.abs(rest)):.3f}")
    p = os.path.join(D, "src_chi_even.osp")
    if os.path.exists(p) and s.get("flavours"):
        hv, _, V = read(os.path.join(D, "conf_smeared.osp"))
        hc, _, chi = read(p)
        chi_f = vec_to_full(hc, chi[0])
        for fl in s["flavours"]:
            _, _, th = read(os.path.join(D, f"phases_{fl['name']}.osp"))
            doe = hop(V[0], th[0], chi_f)
            ho, _, ref = read(os.path.join(D, f"Doe_chi_{fl['name']}.osp"))
            ref_f = vec_to_full(ho, ref[0])
            odd = parity_mask(hc["dims"]) == 1
            r1 = np.linalg.norm(doe[odd] - ref_f[odd]) / np.linalg.norm(ref_f[odd])
            mchi = fl["mass"] ** 2 * chi_f - hop(V[0], th[0], np.where(odd[..., None], doe, 0))
            hm, _, mref = read(os.path.join(D, f"M_chi_{fl['name']}.osp"))
            ev = ~odd
            r2 = np.linalg.norm(mchi[ev] - vec_to_full(hm, mref[0])[ev]) / np.linalg.norm(mchi[ev])
            print(f"  numpy D_oe chi vs Doe_chi_{fl['name']}: rel {r1:.2e};  numpy M chi vs M_chi_{fl['name']}: rel {r2:.2e}")
    if os.path.exists(p):
        h, m, v = read(p)
        nx, ny, nz, nt = h["dims"]
        seed = s["seed"]
        for lex in (0, 2, 2 * (nx * ny * nz * nt // 2) - 2):
            x = lex % nx; y = (lex // nx) % ny; z = (lex // (nx * ny)) % nz; t = lex // (nx * ny * nz)
            if (x + y + z + t) % 2:
                lex += 1
            re, im = gauss(seed, 1, lex, 0)
            print(f"  src_chi lex {lex}: file {v[0, lex // 2, 0]:.15f}  regenerated {complex(re, im):.15f}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "info":
        h, m, _ = read(sys.argv[2], meta_only=True)
        print(json.dumps(h), "\n", json.dumps(m, indent=1))
    elif len(sys.argv) >= 4 and sys.argv[1] == "cmp":
        sys.exit(1 if cmp_dirs(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 1e-10) else 0)
    elif len(sys.argv) >= 3 and sys.argv[1] == "check":
        check_dir(sys.argv[2])
    else:
        print(__doc__)
