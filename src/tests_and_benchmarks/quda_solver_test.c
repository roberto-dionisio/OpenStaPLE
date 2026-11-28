// QUDA solver port: equivalence tests OSP <-> QUDA (docs/QUDA_SOLVER.md, docs/QUDA_NOTES.md §9).
//
// usage: [srun] quda_solver_test <input_file> [nrep]
//   Uses the normal OpenStaPLE input file (flavours, background field, residues, MaxCGIterations,
//   device settings, SaveConfName = conf to read; if it cannot be read a random conf with
//   EpsGen is generated, never saved). InverterTricks QudaVerbosity/QudaReliableDelta are used.
//   The test runs on the thin links of the conf (the operator contract does not depend on smearing).
//
// For every flavour (its own staggered/U(1)/mu phases):
//  (a) layout: device QDP pack vs host reference pack; OSP -> QUDA (loadGaugeQuda) -> saveGaugeQuda
//      -> OSP is the identity (bitwise, rows 0,1; row 2 = what OSP rebuilds); spinor pack/unpack identity;
//  (b) dslashQuda vs 2 acc_Doe / 2 acc_Deo, and vs 2 x a host reference of D (relative L2 diff < 1e-13);
//  (c) MatQuda vs 4 fermion_matrix_multiplication and vs 4 x host reference (< 1e-13);
//  (d) multishift (approx_md @ residue_md, approx_li @ residue_metro), sloppy double/single/half:
//      QUDA true residual, residual recomputed with OSP's operator and with the host reference,
//      |X_QUDA - X_OSP| / |X_OSP| vs OSP's multishift_invert at the same tolerance.
// The host reference is independent of the OpenACC compiler: if OSP's device kernels are
// miscompiled (nvhpc 24.5 issue, PROGRESS.md) the "vs host" columns still validate QUDA.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>
#include <mpi.h>

#ifndef __GNUC__
#include "openacc.h"
#endif

#include "../Include/common_defines.h"
#include "../Include/debug.h"
#include "../Include/fermion_parameters.h"
#include "../Include/inverter_tricks.h"
#include "../Include/montecarlo_parameters.h"
#include "../Include/setting_file_parser.h"
#include "../Include/tell_geom_defines.h"
#include "../Mpi/multidev.h"
#include "../OpenAcc/action.h"
#include "../OpenAcc/alloc_vars.h"
#include "../OpenAcc/alloc_settings.h"
#include "../OpenAcc/backfield.h"
#include "../OpenAcc/deviceinit.h"
#include "../OpenAcc/fermion_matrix.h"
#include "../OpenAcc/fermionic_utilities.h"
#include "../OpenAcc/inverter_full.h"
#include "../OpenAcc/inverter_multishift_full.h"
#include "../OpenAcc/io.h"
#include "../OpenAcc/md_integrator.h"
#include "../OpenAcc/random_assignement.h"
#include "../OpenAcc/su3_measurements.h"
#include "../Rand/random.h"
#include "../RationalApprox/rationalapprox.h"
#include "../Include/stringify.h"
#include "../Quda/quda_interface.h"
#include "../Quda/quda_gauge.h"
#include "../OpenAcc/ipdot_gauge.h"
#include "../OpenAcc/md_parameters.h"

#ifdef MULTIDEVICE
#include "../Mpi/communications.h"
#endif

int id_iter;
int verbosity_lv;

#define HOFF ((D3_HALO) * (LNH_VOL3) / 2)
#define VOLH (LOC_SIZEH)
#define QPAR(p) (((p) + (D3_HALO)) & 1)

static MPI_Comm comm;
static int nchecks = 0, nfail = 0;

static void report(const char * name, double value, double threshold, const char * unit)
{
	int ok = (value <= threshold); // NaN fails
	nchecks++;
	if(!ok) nfail++;
	if(0 == devinfo.myrank)
		printf("  %-62s %12.4e %s (threshold %8.1e) %s\n", name, value, unit, threshold, ok ? "PASS" : "FAIL");
}

static void info(const char * name, double value)
{
	if(0 == devinfo.myrank) printf("  %-62s %12.4e\n", name, value);
}

static double allsum(double x){ double y; MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_SUM, comm); return y; }
static long allsuml(long x){ long y; MPI_Allreduce(&x, &y, 1, MPI_LONG, MPI_SUM, comm); return y; }

static double wtime(void){ struct timeval t; gettimeofday(&t, NULL); return t.tv_sec + 1e-6 * t.tv_usec; }

static vec3_soa * alloc_vec(int n, int on_device)
{
	vec3_soa * v;
	if(posix_memalign((void **) &v, 128, n * sizeof(vec3_soa))){ printf("alloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
	memset(v, 0, n * sizeof(vec3_soa));
	if(on_device){
		#pragma acc enter data copyin(v[0:n])
	}
	return v;
}

// ---- host linear algebra on the local slab of a single-parity vector ----
static double norm2_slab(const vec3_soa * a, double fa)
{
	double s = 0;
	for(int ih = HOFF; ih < HOFF + VOLH; ih++){
		const d_complex x0 = fa * a->c0[ih], x1 = fa * a->c1[ih], x2 = fa * a->c2[ih];
		s += creal(x0 * conj(x0) + x1 * conj(x1) + x2 * conj(x2));
	}
	return allsum(s);
}

// |fa a - fb b| / |fb b|
static double reldiff_slab(const vec3_soa * a, double fa, const vec3_soa * b, double fb)
{
	double s = 0;
	for(int ih = HOFF; ih < HOFF + VOLH; ih++){
		const d_complex x0 = fa * a->c0[ih] - fb * b->c0[ih];
		const d_complex x1 = fa * a->c1[ih] - fb * b->c1[ih];
		const d_complex x2 = fa * a->c2[ih] - fb * b->c2[ih];
		s += creal(x0 * conj(x0) + x1 * conj(x1) + x2 * conj(x2));
	}
	return sqrt(allsum(s) / norm2_slab(b, fb));
}

static long bitdiff_slab(const vec3_soa * a, const vec3_soa * b, int full)
{
	long n = 0;
	const int i0 = full ? 0 : HOFF, i1 = full ? sizeh : HOFF + VOLH;
	for(int ih = i0; ih < i1; ih++)
		n += (memcmp(&a->c0[ih], &b->c0[ih], sizeof(d_complex)) != 0)
			+ (memcmp(&a->c1[ih], &b->c1[ih], sizeof(d_complex)) != 0)
			+ (memcmp(&a->c2[ih], &b->c2[ih], sizeof(d_complex)) != 0);
	return allsuml(n);
}

// ---- host reference of the OSP staggered operator (OpenAcc/fermion_matrix.c, ARCH §4) ----
static inline void load_link(const su3_soa * u, int idx, d_complex m[3][3])
{
	m[0][0] = u->r0.c0[idx]; m[0][1] = u->r0.c1[idx]; m[0][2] = u->r0.c2[idx];
	m[1][0] = u->r1.c0[idx]; m[1][1] = u->r1.c1[idx]; m[1][2] = u->r1.c2[idx];
	m[2][0] = conj((m[0][1] * m[1][2]) - (m[0][2] * m[1][1]));
	m[2][1] = conj((m[0][2] * m[1][0]) - (m[0][0] * m[1][2]));
	m[2][2] = conj((m[0][0] * m[1][1]) - (m[0][1] * m[1][0]));
}

// out(x) = 1/2 sum_mu [ e^{i th_mu(x)} V_mu(x) in(x+mu) - e^{-i th_mu(x-mu)} V_mu(x-mu)^dag in(x-mu) ]
// for the local sites x of parity out_par; everything else in out is set to 0.
static void host_D(vec3_soa * out, const vec3_soa * in, const su3_soa * u, const double_soa * ph, int out_par)
{
	memset(out, 0, sizeof(vec3_soa));
	const int nd[4] = {nd0, nd1, nd2, nd3};
	for(int d3 = D3_HALO; d3 < D3_HALO + LOC_N3; d3++)
		for(int d2 = 0; d2 < nd2; d2++)
			for(int d1 = 0; d1 < nd1; d1++)
				for(int d0 = 0; d0 < nd0; d0++){
					if(((d0 + d1 + d2 + d3) & 1) != out_par) continue;
					const int idx = snum_acc(d0, d1, d2, d3);
					d_complex acc[3] = {0, 0, 0};
					for(int mu = 0; mu < 4; mu++){
						int xp[4] = {d0, d1, d2, d3}, xm[4] = {d0, d1, d2, d3};
						xp[mu] = (xp[mu] + 1) % nd[mu];
						xm[mu] = (xm[mu] - 1 + nd[mu]) % nd[mu];
						const int ip = snum_acc(xp[0], xp[1], xp[2], xp[3]);
						const int im = snum_acc(xm[0], xm[1], xm[2], xm[3]);
						d_complex m[3][3];
						const double af = ph[2*mu + out_par].d[idx];
						const d_complex pf = cos(af) + I * sin(af);
						load_link(&u[2*mu + out_par], idx, m);
						const d_complex vp[3] = {in->c0[ip], in->c1[ip], in->c2[ip]};
						for(int r = 0; r < 3; r++) acc[r] += pf * (m[r][0] * vp[0] + m[r][1] * vp[1] + m[r][2] * vp[2]);
						const double ab = ph[2*mu + !out_par].d[im];
						const d_complex pb = cos(ab) - I * sin(ab);
						load_link(&u[2*mu + !out_par], im, m);
						const d_complex vm[3] = {in->c0[im], in->c1[im], in->c2[im]};
						for(int r = 0; r < 3; r++)
							acc[r] -= pb * (conj(m[0][r]) * vm[0] + conj(m[1][r]) * vm[1] + conj(m[2][r]) * vm[2]);
					}
					out->c0[idx] = 0.5 * acc[0];
					out->c1[idx] = 0.5 * acc[1];
					out->c2[idx] = 0.5 * acc[2];
				}
}

static void host_halo(vec3_soa * v)
{
#ifdef MULTIDEVICE
	communicate_fermion_borders_hostonly(v);
#else
	(void) v;
#endif
}

// out = (m^2 + shift) in - D_eo D_oe in, on even sites; in must have valid halos
static void host_M(vec3_soa * out, const vec3_soa * in, const su3_soa * u, const double_soa * ph,
									 double mass, double shift, vec3_soa * tmp)
{
	host_D(tmp, in, u, ph, 1);
	host_halo(tmp);
	host_D(out, tmp, u, ph, 0);
	const double m2s = mass * mass + shift;
	for(int ih = HOFF; ih < HOFF + VOLH; ih++){
		out->c0[ih] = m2s * in->c0[ih] - out->c0[ih];
		out->c1[ih] = m2s * in->c1[ih] - out->c1[ih];
		out->c2[ih] = m2s * in->c2[ih] - out->c2[ih];
	}
}

// relative residual |chi - (M + b) x| / |chi| with the host reference operator
static double host_relres(const vec3_soa * chi, const vec3_soa * x, const su3_soa * u, const double_soa * ph,
													double mass, double shift, vec3_soa * t1, vec3_soa * t2)
{
	host_M(t1, x, u, ph, mass, shift, t2);
	return reldiff_slab(t1, 1.0, chi, 1.0);
}

// host reference QDP pack (same formula as pack_gauge_dev in Quda/quda_interface.c)
static void host_pack_gauge(double * g, const su3_soa * u, const double_soa * ph)
{
	for(int dp = 0; dp < 8; dp++)
		for(int i = 0; i < VOLH; i++){
			const int mu = dp >> 1, q = QPAR(dp & 1), ih = i + HOFF;
			d_complex m[3][3];
			load_link(&u[dp], ih, m);
			d_complex p = 1.0;
			if(ph){ const double a = ph[dp].d[ih]; p = cos(a) + I * sin(a); }
			double * dst = g + (((size_t) mu * 2 + q) * VOLH + i) * 18;
			for(int r = 0; r < 3; r++) for(int c = 0; c < 3; c++){
					const d_complex v = p * m[r][c];
					dst[2*(3*r+c)] = creal(v); dst[2*(3*r+c)+1] = cimag(v);
				}
		}
}

// compare two QDP buffers: rows 0,1 / row 2 separately; returns bitwise mismatches, max abs diff
static void cmp_gauge(const double * a, const double * b, long * nbits01, long * nbits2, double * maxd01, double * maxd2)
{
	long n01 = 0, n2 = 0; double m01 = 0, m2 = 0;
	for(size_t s = 0; s < (size_t) 8 * VOLH; s++)
		for(int k = 0; k < 18; k++){
			const double x = a[s*18+k], y = b[s*18+k];
			const int row2 = (k >= 12);
			const int differ = memcmp(&x, &y, sizeof(double)) != 0;
			const double d = fabs(x - y);
			if(row2){ n2 += differ; if(d > m2) m2 = d; }
			else    { n01 += differ; if(d > m01) m01 = d; }
		}
	*nbits01 = allsuml(n01); *nbits2 = allsuml(n2);
	MPI_Allreduce(&m01, maxd01, 1, MPI_DOUBLE, MPI_MAX, comm);
	MPI_Allreduce(&m2, maxd2, 1, MPI_DOUBLE, MPI_MAX, comm);
}

// QDP buffer -> rows 0,1 of an OSP su3_soa (local slab), compare with u bitwise
static long qdp_rows01_vs_osp(const double * g, const su3_soa * u)
{
	long n = 0;
	for(int dp = 0; dp < 8; dp++)
		for(int i = 0; i < VOLH; i++){
			const int mu = dp >> 1, q = QPAR(dp & 1), ih = i + HOFF;
			const double * s = g + (((size_t) mu * 2 + q) * VOLH + i) * 18;
			const d_complex v[6] = {s[0] + I*s[1], s[2] + I*s[3], s[4] + I*s[5], s[6] + I*s[7], s[8] + I*s[9], s[10] + I*s[11]};
			const d_complex w[6] = {u[dp].r0.c0[ih], u[dp].r0.c1[ih], u[dp].r0.c2[ih], u[dp].r1.c0[ih], u[dp].r1.c1[ih], u[dp].r1.c2[ih]};
			for(int k = 0; k < 6; k++) n += memcmp(&v[k], &w[k], sizeof(d_complex)) != 0;
		}
	return allsuml(n);
}

static void random_vec_dev(vec3_soa * v)
{
	memset(v, 0, sizeof(vec3_soa));
	generate_vec3_soa_gauss(v); // local slab, host-only halo exchange
	#pragma acc update device(v[0:1])
}

int main(int argc, char * argv[])
{
	if(argc < 2){ printf("usage: %s input_file [nrep]\n", argv[0]); return 1; }
	const int nrep = (argc > 2) ? atoi(argv[2]) : 1;
	const double rdelta_arg = (argc > 3) ? atof(argv[3]) : -1.0; // overrides QudaReliableDelta if > 0
	setvbuf(stdout, NULL, _IOLBF, 0); // keep the output if QUDA or MPI aborts

#ifdef MULTIDEVICE
	pre_init_multidev1D(&devinfo);
#else
	devinfo.replica_idx = 0;
#endif
	if(set_global_vars_and_fermions_from_input_file(argv[1])){
		printf("input file reading failed\n");
		exit(1);
	}
#ifdef MULTIDEVICE
	init_multidev1D(&devinfo);
	comm = devinfo.mpi_comm;
#else
	devinfo.myrank = 0;
	devinfo.nranks = 1;
	comm = MPI_COMM_WORLD; // MPI_Init is done by osp_quda_init
#endif
	verbosity_lv = debug_settings.input_vbl;
	if(0 == devinfo.myrank){
		printf("QUDA solver test, commit %s\n", xstr(COMMIT_HASH));
		print_geom_defines();
	}

	// device: same choice as main.c
#ifdef MULTIDEVICE
	const int dev = (devinfo.single_dev_choice + devinfo.myrank_world) % devinfo.proc_per_node;
#else
	const int dev = devinfo.single_dev_choice;
#endif
#ifndef __GNUC__
	select_init_acc_device(acc_device_nvidia, dev);
#endif
	inverter_tricks.useMixedPrecision = 0;
	inverter_tricks.singlePInvAccelMultiInv = 0;
	md_parameters.singlePrecMD = 0;
	if(rdelta_arg > 0) inverter_tricks.qudaReliableDelta = rdelta_arg;
	osp_quda_init(dev);

	initrand((unsigned int) mc_params.seed + devinfo.myrank);
	if(init_ferm_params(fermions_parameters)){
		printf("init_ferm_params failed (missing rational approximation files?)\n");
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
	#pragma acc enter data copyin(fermions_parameters[0:alloc_info.NDiffFlavs])
	if(alloc_info.NDiffFlavs < 1){ printf("at least one flavour needed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
	alloc_info.stoutAllocations = 0;
	act_params.stout_steps = 0;

	mem_alloc_core();
	mem_alloc_extended();
	compute_nnp_and_nnm_openacc();
	#pragma acc enter data copyin(nnp_openacc)
	#pragma acc enter data copyin(nnm_openacc)
	init_all_u1_phases(backfield_parameters, fermions_parameters);
	#pragma acc update device(u1_back_phases[0:8*alloc_info.NDiffFlavs])

	int conf_id_iter = 0;
	if(!read_conf_wrapper(conf_acc, mc_params.save_conf_name, &conf_id_iter, debug_settings.use_ildg)){
		MPI_PRINTF1("conf \"%s\" read\n", mc_params.save_conf_name);
	}else{
		generate_Conf_cold(conf_acc, mc_params.eps_gen);
		MPI_PRINTF1("conf \"%s\" not found: random conf (EpsGen %g) generated, not saved\n",
								mc_params.save_conf_name, mc_params.eps_gen);
	}
	#pragma acc update device(conf_acc[0:alloc_info.conf_acc_size])
	{
		double maxdev, avgdev;
		check_unitarity_host(conf_acc, &maxdev, &avgdev);
		MPI_PRINTF1("unitarity deviation avg/max: %e / %e\n", avgdev, maxdev);
	}

	// work vectors
	vec3_soa * chi = alloc_vec(1, 1);     // even source
	vec3_soa * psi = alloc_vec(1, 1);     // odd source
	vec3_soa * vo  = alloc_vec(1, 1);     // OSP result
	vec3_soa * vq  = alloc_vec(1, 1);     // QUDA result
	vec3_soa * Xq  = alloc_vec(MAX_APPROX_ORDER, 1);
	vec3_soa * h1  = alloc_vec(1, 0);     // host-only
	vec3_soa * h2  = alloc_vec(1, 0);
	vec3_soa * h3  = alloc_vec(1, 0);
	vec3_soa * Xq_host = alloc_vec(MAX_APPROX_ORDER, 0);
	d_complex * hbuf = (d_complex *) malloc((size_t) 3 * VOLH * sizeof(d_complex));
	double * gref = (double *) malloc((size_t) 144 * VOLH * sizeof(double));
	double * gsav = (double *) malloc((size_t) 144 * VOLH * sizeof(double));
	double * gdev = (double *) malloc((size_t) 144 * VOLH * sizeof(double));

	const double t_dslash = 1e-13;
	double t_quda_total = 0, t_osp_total = 0;

	for(int iflav = 0; iflav < alloc_info.NDiffFlavs; iflav++){
		ferm_param * fp = &fermions_parameters[iflav];
		if(0 == devinfo.myrank)
			printf("\n==== flavour %d \"%s\": mass %g, charge %g, MuOverPiT %g ====\n", iflav, fp->name,
						 fp->ferm_mass, fp->ferm_charge, fp->ferm_im_chem_pot);

		// ---------------- (a) layout ----------------
		if(0 == devinfo.myrank) printf(" (a) layout round trips\n");
		long nb01, nb2; double md01, md2;
		osp_quda_set_sloppy_precision(0);
		// no phases: pure transpose + row-2 rebuild
		osp_quda_invalidate_gauge();
		osp_quda_load_gauge(conf_acc, NULL);
		memcpy(gdev, osp_quda_gauge_host_buffer(), (size_t) 144 * VOLH * sizeof(double));
		host_pack_gauge(gref, conf_acc, NULL);
		cmp_gauge(gdev, gref, &nb01, &nb2, &md01, &md2);
		report("gauge pack (no phases) device vs host, rows 0,1 bit mismatches", (double) nb01, 0, "");
		report("gauge pack (no phases) device vs host, row 2 max abs diff", md2, 1e-14, "");
		osp_quda_save_gauge(gsav);
		cmp_gauge(gsav, gdev, &nb01, &nb2, &md01, &md2);
		report("OSP->QUDA->QDP: saveGaugeQuda vs loaded buffer, bit mismatches", (double) (nb01 + nb2), 0, "");
		report("OSP->QUDA->OSP: rows 0,1 vs conf, bit mismatches", (double) qdp_rows01_vs_osp(gsav, conf_acc), 0, "");
		// with the flavour phases
		osp_quda_load_gauge(conf_acc, fp->phases);
		memcpy(gdev, osp_quda_gauge_host_buffer(), (size_t) 144 * VOLH * sizeof(double));
		host_pack_gauge(gref, conf_acc, fp->phases);
		cmp_gauge(gdev, gref, &nb01, &nb2, &md01, &md2);
		report("gauge pack (phases) device vs host, max abs diff (cos/sin libm)", fmax(md01, md2), 1e-14, "");
		osp_quda_save_gauge(gsav);
		cmp_gauge(gsav, gdev, &nb01, &nb2, &md01, &md2);
		report("phased field: saveGaugeQuda vs loaded buffer, bit mismatches", (double) (nb01 + nb2), 0, "");
		// gauge reload logic: same field again must be skipped
		{
			const int before = osp_quda_last_solve.gauge_reloads;
			osp_quda_load_gauge(conf_acc, fp->phases);
			report("unchanged phased field reloaded (must be skipped)", (double) (osp_quda_last_solve.gauge_reloads - before), 0, "");
		}
		// spinor
		random_vec_dev(chi);
		osp_quda_pack_vec(chi, hbuf);
		{
			long n = 0;
			for(int i = 0; i < VOLH; i++){
				const int ih = i + HOFF;
				n += (memcmp(&hbuf[3*i+0], &chi->c0[ih], sizeof(d_complex)) != 0)
					+ (memcmp(&hbuf[3*i+1], &chi->c1[ih], sizeof(d_complex)) != 0)
					+ (memcmp(&hbuf[3*i+2], &chi->c2[ih], sizeof(d_complex)) != 0);
			}
			report("spinor pack vs host transpose, bit mismatches", (double) allsuml(n), 0, "");
		}
		osp_quda_unpack_vec(hbuf, vq, 1.0);
		#pragma acc update self(vq[0:1])
		report("spinor OSP->QUDA order->OSP local slab, bit mismatches", (double) bitdiff_slab(vq, chi, 0), 0, "");
#ifdef MULTIDEVICE
		{ // halos after unpack must equal the halos of the generated source in the fermion halo slices
			long n = 0;
			const int lo = HOFF - FERMION_HALO * LNH_VOL3 / 2, hi = HOFF + VOLH + FERMION_HALO * LNH_VOL3 / 2;
			for(int ih = lo; ih < hi; ih++)
				n += (memcmp(&vq->c0[ih], &chi->c0[ih], sizeof(d_complex)) != 0)
					+ (memcmp(&vq->c1[ih], &chi->c1[ih], sizeof(d_complex)) != 0)
					+ (memcmp(&vq->c2[ih], &chi->c2[ih], sizeof(d_complex)) != 0);
			report("spinor round trip incl. fermion halos, bit mismatches", (double) allsuml(n), 0, "");
		}
#endif

		// ---------------- (b) dslash ----------------
		if(0 == devinfo.myrank) printf(" (b) dslashQuda vs 2 D_OSP\n");
		osp_quda_load_gauge(conf_acc, fp->phases);
		// D_oe chi (odd output)
		acc_Doe(conf_acc, vo, chi, fp->phases);
		#pragma acc update self(vo[0:1])
		osp_quda_dslash(vq, chi, 1);
		#pragma acc update self(vq[0:1])
		host_D(h1, chi, conf_acc, fp->phases, 1);
		report("D_oe: |Dq - 2 D_osp(acc_Doe)| / |2 D_osp|", reldiff_slab(vq, 1.0, vo, 2.0), t_dslash, "");
		report("D_oe: |Dq - 2 D_host| / |2 D_host|", reldiff_slab(vq, 1.0, h1, 2.0), t_dslash, "");
		report("D_oe: |D_osp(acc_Doe) - D_host| / |D_host|", reldiff_slab(vo, 1.0, h1, 1.0), t_dslash, "");
		// D_eo psi (even output)
		random_vec_dev(psi);
		acc_Deo(conf_acc, vo, psi, fp->phases);
		#pragma acc update self(vo[0:1])
		osp_quda_dslash(vq, psi, 0);
		#pragma acc update self(vq[0:1])
		host_D(h1, psi, conf_acc, fp->phases, 0);
		report("D_eo: |Dq - 2 D_osp(acc_Deo)| / |2 D_osp|", reldiff_slab(vq, 1.0, vo, 2.0), t_dslash, "");
		report("D_eo: |Dq - 2 D_host| / |2 D_host|", reldiff_slab(vq, 1.0, h1, 2.0), t_dslash, "");
		report("D_eo: |D_osp(acc_Deo) - D_host| / |D_host|", reldiff_slab(vo, 1.0, h1, 1.0), t_dslash, "");

		// ---------------- (c) even-even operator ----------------
		if(0 == devinfo.myrank) printf(" (c) MatQuda vs 4 M_OSP, M = m^2 - D_eo D_oe\n");
		fermion_matrix_multiplication(conf_acc, vo, chi, kloc_h, fp);
		#pragma acc update self(vo[0:1])
		osp_quda_mat(vq, chi, fp->ferm_mass);
		#pragma acc update self(vq[0:1])
		host_M(h1, chi, conf_acc, fp->phases, fp->ferm_mass, 0.0, h2);
		report("M: |Mq - 4 M_osp| / |4 M_osp|", reldiff_slab(vq, 1.0, vo, 4.0), t_dslash, "");
		report("M: |Mq - 4 M_host| / |4 M_host|", reldiff_slab(vq, 1.0, h1, 4.0), t_dslash, "");
		report("M: |M_osp - M_host| / |M_host|", reldiff_slab(vo, 1.0, h1, 1.0), t_dslash, "");

		// (b'), (c') with device-pointer spinors (QudaDeviceSpinors 1): must equal the host-staged results
		{
			const int save_dev = inverter_tricks.qudaDeviceSpinors;
			vec3_soa * hq = h3;
			inverter_tricks.qudaDeviceSpinors = 0;
			osp_quda_dslash(vq, chi, 1);
			#pragma acc update self(vq[0:1])
			memcpy(hq, vq, sizeof(vec3_soa));
			inverter_tricks.qudaDeviceSpinors = 1;
			osp_quda_dslash(vq, chi, 1);
			#pragma acc update self(vq[0:1])
			report("device-pointer spinors: D_oe bit mismatches vs host staging", (double) bitdiff_slab(vq, hq, 0), 0, "");
			inverter_tricks.qudaDeviceSpinors = 0;
			osp_quda_mat(vq, chi, fp->ferm_mass);
			#pragma acc update self(vq[0:1])
			memcpy(hq, vq, sizeof(vec3_soa));
			inverter_tricks.qudaDeviceSpinors = 1;
			osp_quda_mat(vq, chi, fp->ferm_mass);
			#pragma acc update self(vq[0:1])
			report("device-pointer spinors: M bit mismatches vs host staging", (double) bitdiff_slab(vq, hq, 0), 0, "");
			inverter_tricks.qudaDeviceSpinors = save_dev;
		}

		// ---------------- (d) multishift ----------------
		// spectral range for the rescaling: [m^2, 0.85 ExpMaxEigenvalue] keeps the rescaled range inside
		// the mother approximation (rescale_rational_approximation widens it by 0.95/1.05); the
		// accuracy of r(x) is irrelevant here, only realistic shifts are needed.
		double minmax[2] = {fp->ferm_mass * fp->ferm_mass, 0.85 * md_parameters.expected_max_eigenvalue};
		rescale_rational_approximation(&fp->approx_md_mother, &fp->approx_md, minmax);
		rescale_rational_approximation(&fp->approx_li_mother, &fp->approx_li, minmax);
		struct { RationalApprox * ra; double res; const char * name; } cases[2] = {
			{&fp->approx_md, md_parameters.residue_md, "approx_md @ residue_md"},
			{&fp->approx_li, md_parameters.residue_metro, "approx_li @ residue_metro"}};
		for(int ic = 0; ic < 2; ic++){
			RationalApprox * ra = cases[ic].ra;
			const double res = cases[ic].res;
			const int n = ra->approx_order;
			if(0 == devinfo.myrank){
				printf(" (d) multishift %s: %d shifts, res %g, b in [%g, %g]\n", cases[ic].name, n, res, ra->RA_b[0], ra->RA_b[n-1]);
			}
			random_vec_dev(chi);
			// OSP reference solve
			int cg_osp = 0;
			double t0 = wtime();
			for(int r = 0; r < nrep; r++)
				multishift_invert(conf_acc, fp, ra, ferm_shiftmulti_acc, chi, res, kloc_r, kloc_h, kloc_s, kloc_p,
													k_p_shiftferm, md_parameters.max_cg_iterations, &cg_osp);
			const double dt_osp = (wtime() - t0) / nrep;
			t_osp_total += dt_osp;
			#pragma acc update self(ferm_shiftmulti_acc[0:n])
			info("OSP multishift_invert: CG iterations", (double) cg_osp);
			info("OSP multishift_invert: time per solve [s]", dt_osp);
			{
				double worst = 0;
				for(int i = 0; i < n; i++){
					const double r = host_relres(chi, &ferm_shiftmulti_acc[i], conf_acc, fp->phases, fp->ferm_mass, ra->RA_b[i], h1, h2);
					if(!(r <= worst)) worst = r;
				}
				info("OSP solution: max_i host-reference residual / res", worst / res);
			}

			for(int spm = 0; spm < 4; spm++){
				// spm 0: double, host staging; 1: double, device pointers; 2: single, 3: half (device pointers)
				const int sp = spm < 2 ? 0 : spm - 1;
				const char * pname[3] = {"double", "single", "half"};
				inverter_tricks.qudaDeviceSpinors = (spm != 0);
				osp_quda_set_sloppy_precision(sp);
				int cg_q = 0;
				t0 = wtime();
				for(int r = 0; r < nrep; r++){
					const int ok = osp_quda_multishift(conf_acc, fp, ra, Xq, chi, res, md_parameters.max_cg_iterations, &cg_q);
					if(!ok && 0 == devinfo.myrank) printf("  osp_quda_multishift returned INVERTER_FAILURE\n");
				}
				const double dt_q = (wtime() - t0) / nrep;
				t_quda_total += dt_q;
				#pragma acc update self(Xq[0:n])
				if(spm == 1){ // device pointers vs host staging, same precision: identical solutions expected
					long nb = 0;
					for(int i = 0; i < n; i++) nb += bitdiff_slab(&Xq[i], &Xq_host[i], 0);
					report("multishift double: device-pointer vs host-staged X, bit mismatches", (double) nb, 0, "");
				}
				if(spm == 0) memcpy(Xq_host, Xq, n * sizeof(vec3_soa));
				if(0 == devinfo.myrank)
					printf("  -- QUDA sloppy %s, %s spinors: %d iterations, %.3f s per call (QUDA solve %.3f s), speed-up vs OSP %.2f\n",
								 pname[sp], spm ? "device" : "host-staged", cg_q, dt_q, osp_quda_last_solve.secs, dt_osp / dt_q);
				if(0 == devinfo.myrank) printf("     shift      b_i          QUDAres/res  OSPop/res   host/res    |Xq-Xo|/|Xo|\n");
				double w_true = 0, w_osp = 0, w_host = 0, w_diff = 0, w_chk = 0;
				for(int i = 0; i < n; i++){
					// residual with OSP's own operator
					fermion_matrix_multiplication_shifted(conf_acc, kloc_s, &Xq[i], kloc_h, fp, ra->RA_b[i]);
					#pragma acc update self(kloc_s[0:1])
					const double r_osp = reldiff_slab(kloc_s, 1.0, chi, 1.0);
					const double r_host = host_relres(chi, &Xq[i], conf_acc, fp->phases, fp->ferm_mass, ra->RA_b[i], h1, h2);
					const double dx = reldiff_slab(&Xq[i], 1.0, &ferm_shiftmulti_acc[i], 1.0);
					const double tr = osp_quda_last_solve.quda_true_res[i];
					// the interface's own check must agree with the test's OSP-operator residual
					const double ir = osp_quda_last_solve.true_res[i];
					const double dchk = fabs(ir - r_osp) / r_osp;
					if(!(dchk <= w_chk)) w_chk = dchk;
					if(0 == devinfo.myrank)
						printf("     %3d  %12.5e  %10.3e  %10.3e  %10.3e  %10.3e\n", i, ra->RA_b[i], tr / res, r_osp / res, r_host / res, dx);
					if(!(tr <= w_true)) w_true = tr;
					if(!(r_osp <= w_osp)) w_osp = r_osp;
					if(!(r_host <= w_host)) w_host = r_host;
					if(!(dx <= w_diff)) w_diff = dx;
				}
				char lbl[200];
				if(0 == spm){ // QUDA's true_res_offset is meaningful in double only (QUDA bug, see interface)
					sprintf(lbl, "%s, %s%s: max_i QUDA true res / res", cases[ic].name, pname[sp], spm ? "/dev" : "/host");
					report(lbl, w_true / res, 1.0, "");
				}
				sprintf(lbl, "%s, %s%s: interface residual check vs test (rel)", cases[ic].name, pname[sp], spm ? "/dev" : "/host");
				report(lbl, w_chk, 1e-3, "");
				sprintf(lbl, "%s, %s%s: max_i host-reference res / res", cases[ic].name, pname[sp], spm ? "/dev" : "/host");
				report(lbl, w_host / res, 2.0, "");
				sprintf(lbl, "%s, %s%s: max_i OSP-operator res / res", cases[ic].name, pname[sp], spm ? "/dev" : "/host");
				report(lbl, w_osp / res, 2.0, "");
				sprintf(lbl, "%s, %s%s: max_i |Xq - Xo| / |Xo|", cases[ic].name, pname[sp], spm ? "/dev" : "/host");
				info(lbl, w_diff);
			}
		}
	}

	// (f) gauge MD on QUDA (QudaGaugeMD): force vs calc_ipdot_gauge_soloopenacc, one G(eps/2) vs
	// multistep_2MN_gauge from identical links and momenta
	{
		if(0 == devinfo.myrank) printf("\n (f) gauge MD on QUDA vs OSP\n");
		osp_quda_gauge_init();
		initialize_md_global_variables(md_parameters);
		tamat_soa * fq = (tamat_soa *) malloc(8 * sizeof(tamat_soa));
		#pragma acc enter data create(fq[0:8])
		calc_ipdot_gauge_soloopenacc(conf_acc, aux_conf_acc, ipdot_acc);
		osp_quda_gauge_force(conf_acc, fq);
		#pragma acc update self(ipdot_acc[0:8])
		#pragma acc update self(fq[0:8])
		double md = 0, mf = 0;
		for(int dp = 0; dp < 8; dp++) for(int ih = HOFF; ih < HOFF + VOLH; ih++){
				const d_complex a[3] = {fq[dp].c01[ih] - ipdot_acc[dp].c01[ih], fq[dp].c02[ih] - ipdot_acc[dp].c02[ih],
																fq[dp].c12[ih] - ipdot_acc[dp].c12[ih]};
				for(int k = 0; k < 3; k++) if(cabs(a[k]) > md) md = cabs(a[k]);
				const double b[2] = {fabs(fq[dp].ic00[ih] - ipdot_acc[dp].ic00[ih]), fabs(fq[dp].ic11[ih] - ipdot_acc[dp].ic11[ih])};
				for(int k = 0; k < 2; k++) if(b[k] > md) md = b[k];
				if(cabs(ipdot_acc[dp].c01[ih]) > mf) mf = cabs(ipdot_acc[dp].c01[ih]);
			}
		double gmd, gmf;
		MPI_Allreduce(&md, &gmd, 1, MPI_DOUBLE, MPI_MAX, comm);
		MPI_Allreduce(&mf, &gmf, 1, MPI_DOUBLE, MPI_MAX, comm);
		char lbl[160];
		snprintf(lbl, sizeof(lbl), "gauge force QUDA vs calc_ipdot_gauge, max abs diff (|F01| max %.3g)", gmf);
		report(lbl, gmd, 1e-12, "");

		// one G(eps/2) from the same start, momenta Gaussian
		su3_soa * ua = (su3_soa *) malloc(8 * sizeof(su3_soa));
		su3_soa * ub = (su3_soa *) malloc(8 * sizeof(su3_soa));
		thmat_soa * ha = (thmat_soa *) malloc(8 * sizeof(thmat_soa));
		thmat_soa * hb = (thmat_soa *) malloc(8 * sizeof(thmat_soa));
		generate_Momenta_gauss(momenta);
		memcpy(ua, conf_acc, 8 * sizeof(su3_soa)); memcpy(ub, conf_acc, 8 * sizeof(su3_soa));
		memcpy(ha, momenta, 8 * sizeof(thmat_soa)); memcpy(hb, momenta, 8 * sizeof(thmat_soa));
		#pragma acc enter data copyin(ua[0:8], ub[0:8], ha[0:8], hb[0:8])
		const int save = inverter_tricks.qudaGaugeMD;
		inverter_tricks.qudaGaugeMD = 0;
		double t0 = wtime();
		multistep_2MN_gauge(ua, aux_conf_acc, ipdot_acc, ha);
		const double t_osp = wtime() - t0;
		inverter_tricks.qudaGaugeMD = 1;
		osp_quda_gauge_md(ub, hb); // tuning
		memcpy(ub, conf_acc, 8 * sizeof(su3_soa)); memcpy(hb, momenta, 8 * sizeof(thmat_soa));
		#pragma acc update device(ub[0:8], hb[0:8])
		t0 = wtime();
		osp_quda_gauge_md(ub, hb);
		const double t_q = wtime() - t0;
		inverter_tricks.qudaGaugeMD = save;
		#pragma acc update self(ua[0:8], ub[0:8], ha[0:8], hb[0:8])
		double du = 0, dh = 0, hmax = 0, uchk = 0;
		for(int dp = 0; dp < 8; dp++) for(int ih = HOFF; ih < HOFF + VOLH; ih++){
				const d_complex x[6] = {ua[dp].r0.c0[ih] - ub[dp].r0.c0[ih], ua[dp].r0.c1[ih] - ub[dp].r0.c1[ih],
																ua[dp].r0.c2[ih] - ub[dp].r0.c2[ih], ua[dp].r1.c0[ih] - ub[dp].r1.c0[ih],
																ua[dp].r1.c1[ih] - ub[dp].r1.c1[ih], ua[dp].r1.c2[ih] - ub[dp].r1.c2[ih]};
				for(int k = 0; k < 6; k++) if(cabs(x[k]) > du) du = cabs(x[k]);
				const d_complex y[3] = {ha[dp].c01[ih] - hb[dp].c01[ih], ha[dp].c02[ih] - hb[dp].c02[ih], ha[dp].c12[ih] - hb[dp].c12[ih]};
				for(int k = 0; k < 3; k++) if(cabs(y[k]) > dh) dh = cabs(y[k]);
				const double z[2] = {fabs(ha[dp].rc00[ih] - hb[dp].rc00[ih]), fabs(ha[dp].rc11[ih] - hb[dp].rc11[ih])};
				for(int k = 0; k < 2; k++) if(z[k] > dh) dh = z[k];
				if(cabs(ha[dp].c01[ih]) > hmax) hmax = cabs(ha[dp].c01[ih]);
				// links must have moved: distance from the start conf
				const double mv = cabs(ub[dp].r0.c0[ih] - conf_acc[dp].r0.c0[ih]);
				if(mv > uchk) uchk = mv;
			}
		double g[4] = {du, dh, hmax, uchk}, gg[4];
		MPI_Allreduce(g, gg, 4, MPI_DOUBLE, MPI_MAX, comm);
		snprintf(lbl, sizeof(lbl), "G(eps/2) links QUDA vs OSP, max abs diff (links moved by up to %.3g)", gg[3]);
		report(lbl, gg[0], 1e-12, "");
		snprintf(lbl, sizeof(lbl), "G(eps/2) momenta QUDA vs OSP, max abs diff (|H01| max %.3g)", gg[2]);
		report(lbl, gg[1], 1e-11, "");
		if(0 == devinfo.myrank)
			printf("  G(eps/2) wall time: OSP %.4f s, QUDA %.4f s (%d gauge forces, %d link updates)\n", t_osp, t_q,
						 2 * md_parameters.gauge_scale + 1, 2 * md_parameters.gauge_scale);
		osp_quda_gauge_print_times("test");
		#pragma acc exit data delete(ua, ub, ha, hb, fq)
		free(ua); free(ub); free(ha); free(hb); free(fq);
		osp_quda_gauge_finalize();
	}

	// loadGaugeQuda with device pointers (QudaDeviceGauge 1, QUDA_NOTES §1.5 open question): last,
	// because an unsupported path aborts inside QUDA
	if(getenv("OSP_TEST_DEVICE_GAUGE")){
		if(0 == devinfo.myrank) printf("\n (e) loadGaugeQuda from device pointers\n");
		ferm_param * fp = &fermions_parameters[alloc_info.NDiffFlavs - 1];
		osp_quda_set_sloppy_precision(0);
		inverter_tricks.qudaDeviceSpinors = 1;
		inverter_tricks.qudaDeviceGauge = 0;
		osp_quda_invalidate_gauge();
		osp_quda_load_gauge(conf_acc, fp->phases);
		osp_quda_save_gauge(gref);
		osp_quda_dslash(vo, chi, 1);
		#pragma acc update self(vo[0:1])
		inverter_tricks.qudaDeviceGauge = 1;
		osp_quda_invalidate_gauge();
		osp_quda_load_gauge(conf_acc, fp->phases);
		osp_quda_save_gauge(gsav);
		long nb01, nb2; double md01, md2;
		cmp_gauge(gsav, gref, &nb01, &nb2, &md01, &md2);
		report("device-pointer loadGaugeQuda: saved field vs host-loaded, bit mismatches", (double) (nb01 + nb2), 0, "");
		osp_quda_dslash(vq, chi, 1);
		#pragma acc update self(vq[0:1])
		report("device-pointer loadGaugeQuda: D_oe bit mismatches", (double) bitdiff_slab(vq, vo, 0), 0, "");
		inverter_tricks.qudaDeviceGauge = 0;
	}

	if(0 == devinfo.myrank){
		printf("\nQUDA solver test: total time per pass, OSP %.3f s, QUDA (all sloppy precisions) %.3f s\n", t_osp_total, t_quda_total);
		printf("QUDA_SOLVER_TEST SUMMARY: %d checks, %d failed -> %s\n", nchecks, nfail, nfail ? "FAIL" : "PASS");
	}

	osp_quda_finalize();
#ifdef MULTIDEVICE
	MPI_Finalize();
#endif
	return nfail ? 1 : 0;
}
