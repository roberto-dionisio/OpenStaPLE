// OpenStaPLE <-> QUDA glue, see quda_interface.h and docs/QUDA_SOLVER.md.
// QUDA API: develop af7e150, include/quda.h (declarations cited in docs/QUDA_NOTES.md).

#ifdef USE_QUDA

// quda.h first, before the OSP geometry macros (nd0, sizeh, vol1, ...) exist.
#include <quda.h>
#include <mpi.h>
#include "./quda_params.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>

#ifndef __GNUC__
#include "openacc.h"
#endif

#include "./quda_interface.h"
#include "../Include/common_defines.h"
#include "../Include/inverter_tricks.h"
#include "../Mpi/multidev.h"
#include "../OpenAcc/geometry.h"
#include "../OpenAcc/struct_c_def.h"
#include "../OpenAcc/inverter_full.h"            // INVERTER_SUCCESS / INVERTER_FAILURE
#include "../OpenAcc/inverter_wrappers.h"        // multishift_invert_iterations
#include "../OpenAcc/fermion_matrix.h"
#include "../OpenAcc/fermionic_utilities.h"
#ifdef MULTIDEVICE
#include "../Mpi/communications.h"
#endif

extern int verbosity_lv;

// ---------------------------------------------------------------------------------------
// geometry of the local slab
// OSP half index of the first local (non-halo) site of each parity block
#define OSPQ_HOFF ((D3_HALO) * (LNH_VOL3) / 2)
// number of local sites per parity (= QUDA VolumeCB)
#define OSPQ_VOLH (LOC_SIZEH)
// QUDA parity of the OSP parity p (OSP parity is taken in LNH coordinates)
#define OSPQ_QPAR(p) (((p) + (D3_HALO)) & 1)
// doubles per direction in the QDP buffer
#define OSPQ_GDIR ((size_t)2 * OSPQ_VOLH * 18)
#define OSPQ_GSIZE (4 * OSPQ_GDIR)
#define OSPQ_VSIZE ((size_t)3 * OSPQ_VOLH)
#define OSPQ_NSLOTS (MAX_APPROX_ORDER + 1)

osp_quda_solve_info osp_quda_last_solve;
osp_quda_times osp_quda_prof;

static inline double wtime(void){ struct timeval t; gettimeofday(&t, NULL); return t.tv_sec + 1.0e-6 * t.tv_usec; }

void osp_quda_reset_times(void){ memset(&osp_quda_prof, 0, sizeof(osp_quda_prof)); }

void osp_quda_print_times(const char * label)
{
	const osp_quda_times * p = &osp_quda_prof;
	if(0 != devinfo.myrank) return;
	printf("QUDA PROFILE %s: calls %d, gauge loads %d, iterations %ld, total %.3f s: gauge pack %.3f, gauge D2H %.3f, "
				 "loadGaugeQuda %.3f, spinor in %.3f, invertMultiShiftQuda %.3f, spinor out %.3f, residual recheck %.3f\n",
				 label, p->ncalls, p->nloads, p->iters, p->total, p->gauge_pack, p->gauge_d2h, p->gauge_load, p->spinor_in,
				 p->solve, p->spinor_out, p->recheck);
}

static int quda_initialized = 0;
static int quda_mpi_initialized_here = 0;
static MPI_Comm osp_comm;

static double * gauge_h = NULL;     // QDP buffer [4][2][VolCB][18], host + device copy
static void * gauge_ptr[4];
static int gauge_valid = 0;         // QUDA holds what gauge_h holds
static QudaPrecision sloppy_prec = QUDA_DOUBLE_PRECISION;

static d_complex * stage = NULL;    // spinor staging [OSPQ_NSLOTS][VolCB][3], host + device copy
static vec3_soa * chk = NULL;       // [2] device work vectors for the residual check

static QudaVerbosity osp_quda_verbosity(void)
{
	switch(inverter_tricks.qudaVerbosity){
	case 0: return QUDA_SILENT;
	case 1: return QUDA_SUMMARIZE;
	case 2: return QUDA_VERBOSE;
	default: return QUDA_DEBUG_VERBOSE;
	}
}

static QudaPrecision osp_quda_sloppy_precision(void)
{
	switch(inverter_tricks.qudaSloppyPrecision){
	case 1: return QUDA_SINGLE_PRECISION;
	case 2: return QUDA_HALF_PRECISION;
	default: return QUDA_DOUBLE_PRECISION;
	}
}

int osp_quda_is_initialized(void){ return quda_initialized; }

void osp_quda_set_sloppy_precision(int code)
{
	inverter_tricks.qudaSloppyPrecision = code;
	const QudaPrecision p = osp_quda_sloppy_precision();
	if(p != sloppy_prec){
		sloppy_prec = p;
		gauge_valid = 0; // reload with the new sloppy copies
	}
}

void osp_quda_init(int device)
{
	if(quda_initialized) return;

	int mpi_init_flag;
	MPI_Initialized(&mpi_init_flag);
	if(!mpi_init_flag){ // single-rank OSP builds never call MPI_Init, QUDA (MPI build) needs it
		MPI_Init(NULL, NULL);
		quda_mpi_initialized_here = 1;
	}
#ifdef MULTIDEVICE
	osp_comm = devinfo.mpi_comm;
#else
	osp_comm = MPI_COMM_WORLD;
#endif
	int nranks;
	MPI_Comm_size(osp_comm, &nranks);
	if(nranks != NRANKS_D3){
		printf("MPI%02d - osp_quda_init: communicator size %d != NRANKS_D3 %d\n",
					 devinfo.myrank, nranks, NRANKS_D3);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}

	sloppy_prec = osp_quda_sloppy_precision();

	setVerbosityQuda(osp_quda_verbosity(), "QUDA: ", stdout);
	// quda.h:1934; must precede initCommsGridQuda (lib/interface_quda.cpp:394-398)
	setMPICommHandleQuda((void *) &osp_comm);
	// 1-D decomposition along logical d3; default lexicographic map, 4th index fastest
	// (quda.h:1015): coords (0,0,0,r) <-> rank r of osp_comm, as OSP's slab r.
	const int dims[4] = {1, 1, 1, NRANKS_D3};
	initCommsGridQuda(4, dims, NULL, NULL);
	initQuda(device); // quda.h:1046, same device as the OpenACC one

	if(posix_memalign((void **) &gauge_h, 128, OSPQ_GSIZE * sizeof(double))
		 || posix_memalign((void **) &stage, 128, OSPQ_NSLOTS * OSPQ_VSIZE * sizeof(d_complex))){
		printf("MPI%02d - osp_quda_init: host allocation failed\n", devinfo.myrank);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
	memset(gauge_h, 0, OSPQ_GSIZE * sizeof(double));
	memset(stage, 0, OSPQ_NSLOTS * OSPQ_VSIZE * sizeof(d_complex));
	if(posix_memalign((void **) &chk, 128, 2 * sizeof(vec3_soa))){
		printf("MPI%02d - osp_quda_init: host allocation failed\n", devinfo.myrank);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
	memset(chk, 0, 2 * sizeof(vec3_soa));
	#pragma acc enter data copyin(gauge_h[0:OSPQ_GSIZE])
	#pragma acc enter data copyin(stage[0:OSPQ_NSLOTS*OSPQ_VSIZE])
	#pragma acc enter data copyin(chk[0:2])
	for(int mu = 0; mu < 4; mu++) gauge_ptr[mu] = (void *) (gauge_h + mu * OSPQ_GDIR);
	gauge_valid = 0;

	memset(&osp_quda_last_solve, 0, sizeof(osp_quda_last_solve));
	quda_initialized = 1;
	if(0 == devinfo.myrank)
		printf("QUDA initialised: device %d, comms grid 1x1x1x%d, local %dx%dx%dx%d, sloppy precision %d, reliable_delta %g\n",
					 device, NRANKS_D3, LOC_N0, LOC_N1, LOC_N2, LOC_N3, (int) sloppy_prec,
					 inverter_tricks.qudaReliableDelta);
}

void osp_quda_finalize(void)
{
	if(!quda_initialized) return;
	if(0 == devinfo.myrank)
		printf("QUDA finalise: %d gauge loads, %d skipped (unchanged field)\n",
					 osp_quda_last_solve.gauge_reloads, osp_quda_last_solve.gauge_skips);
	osp_quda_print_times("since last reset");
	endQuda(); // quda.h:1051
	#pragma acc exit data delete(gauge_h)
	#pragma acc exit data delete(stage)
	#pragma acc exit data delete(chk)
	free(gauge_h); gauge_h = NULL;
	free(stage); stage = NULL;
	free(chk); chk = NULL;
	quda_initialized = 0;
	if(quda_mpi_initialized_here){
		MPI_Finalize();
		quda_mpi_initialized_here = 0;
	}
}

// ---------------------------------------------------------------------------------------
// gauge field

static void set_gauge_param(QudaGaugeParam * gp)
{
	const int X[4] = {LOC_N0, LOC_N1, LOC_N2, LOC_N3};
	ospq_gauge_param(gp, X, sloppy_prec);
}

// Pack exp(i theta) u into gauge_h on the device, counting the doubles that differ from
// the previous content. Third row rebuilt as in OpenAcc/matvecmul.h (mat_vec_mul_arg).
#define OSPQ_STORE(k, val)	{																					\
		const d_complex _v = (val);																						\
		const double _re = creal(_v), _im = cimag(_v);												\
		const size_t _o = base + 2*(k);																				\
		ndiff += (gauge_h[_o] != _re) + (gauge_h[_o+1] != _im);								\
		gauge_h[_o] = _re; gauge_h[_o+1] = _im; }

static int pack_gauge_dev(const su3_soa * u, const double_soa * phases)
{
	int ndiff = 0;
	if(phases){
		#pragma acc parallel loop collapse(2) present(u) present(phases) present(gauge_h) reduction(+:ndiff)
		for(int dp = 0; dp < 8; dp++){
			for(int i = 0; i < OSPQ_VOLH; i++){
				const int mu = dp >> 1;
				const int q = OSPQ_QPAR(dp & 1);
				const int ih = i + OSPQ_HOFF;
				const size_t base = (((size_t) mu * 2 + q) * OSPQ_VOLH + i) * 18;
				const double arg = phases[dp].d[ih];
				const d_complex ph = cos(arg) + I * sin(arg);
				const d_complex m00 = u[dp].r0.c0[ih], m01 = u[dp].r0.c1[ih], m02 = u[dp].r0.c2[ih];
				const d_complex m10 = u[dp].r1.c0[ih], m11 = u[dp].r1.c1[ih], m12 = u[dp].r1.c2[ih];
				const d_complex m20 = conj((m01 * m12) - (m02 * m11));
				const d_complex m21 = conj((m02 * m10) - (m00 * m12));
				const d_complex m22 = conj((m00 * m11) - (m01 * m10));
				OSPQ_STORE(0, ph * m00); OSPQ_STORE(1, ph * m01); OSPQ_STORE(2, ph * m02);
				OSPQ_STORE(3, ph * m10); OSPQ_STORE(4, ph * m11); OSPQ_STORE(5, ph * m12);
				OSPQ_STORE(6, ph * m20); OSPQ_STORE(7, ph * m21); OSPQ_STORE(8, ph * m22);
			}
		}
	}else{
		#pragma acc parallel loop collapse(2) present(u) present(gauge_h) reduction(+:ndiff)
		for(int dp = 0; dp < 8; dp++){
			for(int i = 0; i < OSPQ_VOLH; i++){
				const int mu = dp >> 1;
				const int q = OSPQ_QPAR(dp & 1);
				const int ih = i + OSPQ_HOFF;
				const size_t base = (((size_t) mu * 2 + q) * OSPQ_VOLH + i) * 18;
				const d_complex m00 = u[dp].r0.c0[ih], m01 = u[dp].r0.c1[ih], m02 = u[dp].r0.c2[ih];
				const d_complex m10 = u[dp].r1.c0[ih], m11 = u[dp].r1.c1[ih], m12 = u[dp].r1.c2[ih];
				OSPQ_STORE(0, m00); OSPQ_STORE(1, m01); OSPQ_STORE(2, m02);
				OSPQ_STORE(3, m10); OSPQ_STORE(4, m11); OSPQ_STORE(5, m12);
				OSPQ_STORE(6, conj((m01 * m12) - (m02 * m11)));
				OSPQ_STORE(7, conj((m02 * m10) - (m00 * m12)));
				OSPQ_STORE(8, conj((m00 * m11) - (m01 * m10)));
			}
		}
	}
	return ndiff;
}
#undef OSPQ_STORE

int osp_quda_load_gauge(const su3_soa * u, const double_soa * phases)
{
	if(!quda_initialized){
		printf("MPI%02d - osp_quda_load_gauge: QUDA not initialised\n", devinfo.myrank);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
	double t0 = wtime();
	int ndiff = pack_gauge_dev(u, phases);
	int gdiff = 0;
	MPI_Allreduce(&ndiff, &gdiff, 1, MPI_INT, MPI_SUM, osp_comm); // loadGaugeQuda is collective
	double t1 = wtime();
	osp_quda_prof.gauge_pack += t1 - t0;
	if(gauge_valid && 0 == gdiff){
		osp_quda_last_solve.gauge_skips++;
		return 0;
	}
	#pragma acc update self(gauge_h[0:OSPQ_GSIZE])
	double t2 = wtime();
	QudaGaugeParam gp;
	set_gauge_param(&gp);
	loadGaugeQuda((void *) gauge_ptr, &gp); // quda.h:1164; frees and replaces the previous field
	double t3 = wtime();
	osp_quda_prof.gauge_d2h += t2 - t1;
	osp_quda_prof.gauge_load += t3 - t2;
	osp_quda_prof.nloads++;
	gauge_valid = 1;
	osp_quda_last_solve.gauge_reloads++;
	if(0 == devinfo.myrank && verbosity_lv > 3)
		printf("QUDA: gauge field (re)loaded (%d changed doubles on all ranks)\n", gdiff);
	return 1;
}

void osp_quda_invalidate_gauge(void){ gauge_valid = 0; }

const double * osp_quda_gauge_host_buffer(void){ return gauge_h; }

void osp_quda_save_gauge(double * qdp_out)
{
	void * ptr[4];
	for(int mu = 0; mu < 4; mu++) ptr[mu] = (void *) (qdp_out + mu * OSPQ_GDIR);
	QudaGaugeParam gp;
	set_gauge_param(&gp);
	saveGaugeQuda((void *) ptr, &gp); // quda.h:1192, CPU output only
}

// ---------------------------------------------------------------------------------------
// spinors

static void pack_vec_dev(const vec3_soa * in, int slot)
{
	const size_t off = (size_t) slot * OSPQ_VSIZE;
	#pragma acc parallel loop present(in) present(stage)
	for(int i = 0; i < OSPQ_VOLH; i++){
		const int ih = i + OSPQ_HOFF;
		stage[off + 3*i + 0] = in->c0[ih];
		stage[off + 3*i + 1] = in->c1[ih];
		stage[off + 3*i + 2] = in->c2[ih];
	}
	#pragma acc update self(stage[off:OSPQ_VSIZE])
}

// out = scale * stage[slot] on the local slab, 0 on all other half-sites, then halo exchange
static void unpack_vec_dev(int slot, vec3_soa * out, double scale)
{
	const size_t off = (size_t) slot * OSPQ_VSIZE;
	#pragma acc update device(stage[off:OSPQ_VSIZE])
	#pragma acc parallel loop present(out) present(stage)
	for(int ih = 0; ih < sizeh; ih++){
		const int i = ih - OSPQ_HOFF;
		if(i >= 0 && i < OSPQ_VOLH){
			out->c0[ih] = scale * stage[off + 3*i + 0];
			out->c1[ih] = scale * stage[off + 3*i + 1];
			out->c2[ih] = scale * stage[off + 3*i + 2];
		}else{
			out->c0[ih] = 0.0;
			out->c1[ih] = 0.0;
			out->c2[ih] = 0.0;
		}
	}
#ifdef MULTIDEVICE
	communicate_fermion_borders(out);
#endif
}

void osp_quda_pack_vec(const vec3_soa * in, d_complex * host_out)
{
	pack_vec_dev(in, 0);
	memcpy(host_out, stage, OSPQ_VSIZE * sizeof(d_complex));
}

void osp_quda_unpack_vec(const d_complex * host_in, vec3_soa * out, double scale)
{
	memcpy(stage, host_in, OSPQ_VSIZE * sizeof(d_complex));
	unpack_vec_dev(0, out, scale);
}

static void set_invert_param(QudaInvertParam * ip, double mass)
{
	// OSP even sites have QUDA parity D3_HALO & 1
	ospq_invert_param(ip, mass, OSPQ_QPAR(0), sloppy_prec, inverter_tricks.qudaReliableDelta, osp_quda_verbosity());
}

void osp_quda_dslash(vec3_soa * out, const vec3_soa * in, int osp_out_parity)
{
	QudaInvertParam ip;
	set_invert_param(&ip, 0.0);
	pack_vec_dev(in, 0);
	dslashQuda((void *) (stage + OSPQ_VSIZE), (void *) stage, &ip,
						 OSPQ_QPAR(osp_out_parity) ? QUDA_ODD_PARITY : QUDA_EVEN_PARITY); // quda.h:1316, destination parity
	unpack_vec_dev(1, out, 1.0);
}

void osp_quda_mat(vec3_soa * out, const vec3_soa * in, double mass)
{
	QudaInvertParam ip;
	set_invert_param(&ip, mass);
	pack_vec_dev(in, 0);
	MatQuda((void *) (stage + OSPQ_VSIZE), (void *) stage, &ip); // quda.h:1378
	unpack_vec_dev(1, out, 1.0);
}

// ---------------------------------------------------------------------------------------
// host-only variants

int osp_quda_even_parity(void){ return OSPQ_QPAR(0); }

void osp_quda_load_gauge_host(const double * qdp)
{
	void * ptr[4];
	for(int mu = 0; mu < 4; mu++) ptr[mu] = (void *) (qdp + mu * OSPQ_GDIR);
	QudaGaugeParam gp;
	set_gauge_param(&gp);
	loadGaugeQuda((void *) ptr, &gp);
	gauge_valid = 0; // gauge_h no longer describes the resident field
	osp_quda_last_solve.gauge_reloads++;
}

void osp_quda_dslash_host(d_complex * out, const d_complex * in, int quda_out_parity)
{
	QudaInvertParam ip;
	set_invert_param(&ip, 0.0);
	dslashQuda((void *) out, (void *) in, &ip, quda_out_parity ? QUDA_ODD_PARITY : QUDA_EVEN_PARITY);
}

void osp_quda_mat_host(d_complex * out, const d_complex * in, double mass)
{
	QudaInvertParam ip;
	set_invert_param(&ip, mass);
	MatQuda((void *) out, (void *) in, &ip);
}

static int multishift_core(void ** hx, void * hb, double mass, int n, const double * shifts, const int * order,
													 double res, int max_cg)
{
	QudaInvertParam ip;
	set_invert_param(&ip, mass);
	ip.tol = res;
	ip.maxiter = max_cg;
	ip.num_offset = n;
	for(int k = 0; k < n; k++){
		ip.offset[k] = 4.0 * (mass * mass + shifts[order[k]]); // 4 (M_OSP + b) = M_pc(QUDA) at mass^2 + b
		ip.tol_offset[k] = res;                                // relative L2 norm in both codes
	}
	invertMultiShiftQuda(hx, hb, &ip); // quda.h:1271
	for(int k = 0; k < n; k++){
		osp_quda_last_solve.true_res[order[k]] = ip.true_res_offset[k]; // overwritten by osp_quda_multishift
		osp_quda_last_solve.quda_true_res[order[k]] = ip.true_res_offset[k];
		osp_quda_last_solve.iter_res[order[k]] = ip.iter_res_offset[k];
	}
	osp_quda_last_solve.nshifts = n;
	osp_quda_last_solve.iter = ip.iter;
	osp_quda_last_solve.secs = ip.secs;
	osp_quda_last_solve.gflops = ip.gflops;
	return ip.iter;
}

static void sort_shifts(int n, const double * shifts, int * order)
{
	for(int i = 0; i < n; i++) order[i] = i;
	for(int i = 1; i < n; i++){
		int k = order[i], j = i - 1;
		while(j >= 0 && shifts[order[j]] > shifts[k]){ order[j+1] = order[j]; j--; }
		order[j+1] = k;
	}
}

int osp_quda_multishift_host(d_complex ** x, const d_complex * b, double mass, int n, const double * shifts,
														 double res, int max_cg)
{
	int order[MAX_APPROX_ORDER];
	void * hx[QUDA_MAX_MULTI_SHIFT];
	sort_shifts(n, shifts, order);
	for(int k = 0; k < n; k++) hx[k] = (void *) x[order[k]];
	const int iter = multishift_core(hx, (void *) b, mass, n, shifts, order, res, max_cg);
	for(int i = 0; i < n; i++)
		for(size_t k = 0; k < OSPQ_VSIZE; k++) x[i][k] *= 4.0; // X_i(OSP) = 4 x_i(QUDA)
	return iter;
}

// ---------------------------------------------------------------------------------------
// multishift

int osp_quda_multishift(const su3_soa * u, ferm_param * pars, const RationalApprox * approx,
												vec3_soa * out, const vec3_soa * in, double res, int max_cg, int * cg_return)
{
	struct timeval t0, t1, t2;
	gettimeofday(&t0, NULL);
	const int n = approx->approx_order;
	if(n < 1 || n > MAX_APPROX_ORDER || n > QUDA_MAX_MULTI_SHIFT){
		printf("MPI%02d - osp_quda_multishift: unsupported number of shifts %d\n", devinfo.myrank, n);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}

	const double tw0 = wtime();
	osp_quda_load_gauge(u, pars->phases);

	// QUDA needs ascending offsets: sort the shifts (OSP Remez files are ascending, nothing enforces it)
	int order[MAX_APPROX_ORDER];
	sort_shifts(n, approx->RA_b, order);

	const double tw1 = wtime();
	pack_vec_dev(in, 0);
	double norm2_loc = 0.0, norm2 = 0.0;
	for(size_t k = 0; k < OSPQ_VSIZE; k++){
		const double re = creal(stage[k]), im = cimag(stage[k]);
		norm2_loc += re*re + im*im;
	}
	MPI_Allreduce(&norm2_loc, &norm2, 1, MPI_DOUBLE, MPI_SUM, osp_comm);

	osp_quda_last_solve.nshifts = n;
	osp_quda_last_solve.iter = 0;
	osp_quda_last_solve.secs = 0;
	osp_quda_last_solve.gflops = 0;
	if(0.0 == norm2){ // QUDA errors out on a zero source; the solution is 0
		for(int i = 0; i < n; i++){
			memset(stage + (size_t)(1 + i) * OSPQ_VSIZE, 0, OSPQ_VSIZE * sizeof(d_complex));
			unpack_vec_dev(1 + i, &out[i], 0.0);
			osp_quda_last_solve.true_res[i] = 0.0;
			osp_quda_last_solve.iter_res[i] = 0.0;
		}
		*cg_return = 0;
		return INVERTER_SUCCESS;
	}

	void * hx[QUDA_MAX_MULTI_SHIFT];
	for(int k = 0; k < n; k++) hx[k] = (void *) (stage + (size_t)(1 + k) * OSPQ_VSIZE);
	gettimeofday(&t1, NULL);
	const double ts0 = wtime();
	const int iter = multishift_core(hx, (void *) stage, pars->ferm_mass, n, approx->RA_b, order, res, max_cg);
	const double ts1 = wtime();
	gettimeofday(&t2, NULL);

	const double tw2 = wtime();
	for(int k = 0; k < n; k++) unpack_vec_dev(1 + k, &out[order[k]], 4.0); // X_i(OSP) = 4 x_k(QUDA)
	const double tw3 = wtime();

	// True residual of every shift with OSP's operator, as at the end of multishift_invert()
	// (~2 dslash per shift, ~1% of the solve). QUDA's own true_res_offset is not usable with
	// mixed precision (see quda_interface.h).
	int check = 1;
	const double source_norm = l2norm2_global(in);
	for(int i = 0; i < n; i++){
		fermion_matrix_multiplication_shifted(u, &chk[0], &out[i], &chk[1], pars, approx->RA_b[i]);
		combine_in1_minus_in2(in, &chk[0], &chk[1]);
		const double r2 = l2norm2_global(&chk[1]) / source_norm;
		osp_quda_last_solve.true_res[i] = sqrt(r2);
		// same acceptance as multishift_invert(): only divergence is a failure
		if(!(r2 <= 1.0)) check = 0;
	}
	*cg_return = iter;
	multishift_invert_iterations += iter;
	const double tw4 = wtime();
	osp_quda_prof.ncalls++;
	osp_quda_prof.iters += iter;
	osp_quda_prof.spinor_in += ts0 - tw1;
	osp_quda_prof.solve += ts1 - ts0;
	osp_quda_prof.spinor_out += tw3 - tw2;
	osp_quda_prof.recheck += tw4 - tw3;
	osp_quda_prof.total += tw4 - tw0;

	if(0 == devinfo.myrank && verbosity_lv > 0){
		struct timeval t3;
		gettimeofday(&t3, NULL);
		const double dt_solve = (double)(t2.tv_sec - t1.tv_sec) + 1.0e-6 * (double)(t2.tv_usec - t1.tv_usec);
		const double dt_tot = (double)(t3.tv_sec - t0.tv_sec) + 1.0e-6 * (double)(t3.tv_usec - t0.tv_usec);
		printf("QUDA multishift: %d shifts, target res %1.1e, CG count %d, solve %f s (%.1f Gflops), total with staging %f s\n",
					 n, res, iter, dt_solve, osp_quda_last_solve.gflops / (osp_quda_last_solve.secs > 0 ? osp_quda_last_solve.secs : 1.0), dt_tot);
		if(verbosity_lv > 2){
			printf("QUDA multishift, true res/target (OSP operator):");
			for(int i = 0; i < n; i++) printf("\t%1.1e", osp_quda_last_solve.true_res[i] / res);
			printf("\n");
		}
	}
	return check ? INVERTER_SUCCESS : INVERTER_FAILURE;
}

#endif // USE_QUDA
