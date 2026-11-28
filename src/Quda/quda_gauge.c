// Gauge MD on QUDA, see quda_gauge.h and docs/QUDA_SOLVER.md §9.
// QUDA API (develop af7e150): computeGaugeForceQuda (quda.h:1434), updateGaugeFieldQuda (quda.h:1478),
// loadGaugeQuda with device pointers (validated, QUDA_SOLVER.md §8b), and the device-to-device shim
// (quda_shim.cpp) for the momentum and for returning the links.

#ifdef USE_QUDA

#include <quda.h>
#include <mpi.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>

#ifndef __GNUC__
#include "openacc.h"
#endif

#include "./quda_params.h"
#include "./quda_shim.h"
#include "./quda_gauge.h"
#include "./quda_interface.h"
#include "../Include/common_defines.h"
#include "../Mpi/multidev.h"
#include "../OpenAcc/geometry.h"
#include "../OpenAcc/struct_c_def.h"
#include "../OpenAcc/md_parameters.h"
#ifdef MULTIDEVICE
#include "../Mpi/communications.h"
#endif

extern int verbosity_lv;

#define OSPG_HOFF ((D3_HALO) * (LNH_VOL3) / 2)
#define OSPG_VOLH (LOC_SIZEH)
#define OSPG_QPAR(p) (((p) + (D3_HALO)) & 1)
#define OSPG_MSIZE ((size_t) 4 * 2 * OSPG_VOLH * 10)

osp_quda_gauge_times osp_quda_gauge_prof;

static int initialized = 0;
static int npaths = 0;
static int *** paths = NULL;
static int * lengths = NULL;
static double * coeffs = NULL;
static double * mom_h = NULL;       // QDP recon-10 momentum buffer [4][2][VolCB][10], device copy used
static void * mom_ptr_d[4];

static inline double wtime(void){ struct timeval t; gettimeofday(&t, NULL); return t.tv_sec + 1.0e-6 * t.tv_usec; }

void osp_quda_gauge_reset_times(void){ memset(&osp_quda_gauge_prof, 0, sizeof(osp_quda_gauge_prof)); }

void osp_quda_gauge_print_times(const char * label)
{
	const osp_quda_gauge_times * p = &osp_quda_gauge_prof;
	if(0 != devinfo.myrank || 0 == p->ncalls) return;
	printf("QUDA GAUGE MD PROFILE %s: G calls %d, forces %d, updates %d, total %.3f s: pack+load %.3f, mom in %.3f, "
				 "forces %.3f, updates %.3f, links out %.3f, mom out %.3f\n", label, p->ncalls, p->nforces, p->nupdates,
				 p->total, p->pack_load, p->mom_in, p->forces, p->updates, p->conf_out, p->mom_out);
}

static void thin_param(QudaGaugeParam * gp)
{
	const int X[4] = {LOC_N0, LOC_N1, LOC_N2, LOC_N3};
	ospq_thin_gauge_param(gp, X, QUDA_RECONSTRUCT_NO); // recon 18: faster force than 12 (QUDA_SOLVER.md §9)
	gp->location = QUDA_CUDA_FIELD_LOCATION;           // our buffers are device memory
}

void osp_quda_gauge_init(void)
{
	if(initialized) return;
	if(!osp_quda_is_initialized()){
		printf("MPI%02d - osp_quda_gauge_init: QUDA not initialised\n", devinfo.myrank);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
	// OSP gauge action: S_g = -(beta/3) sum [c0 ReTr P + c1 ReTr R] (Include/common_defines.h:77-102)
	npaths = ospq_gauge_paths(C_ZERO, C_ONE, &paths, &lengths, &coeffs);
	if(posix_memalign((void **) &mom_h, 128, OSPG_MSIZE * sizeof(double))){
		printf("MPI%02d - osp_quda_gauge_init: allocation failed\n", devinfo.myrank);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
	memset(mom_h, 0, OSPG_MSIZE * sizeof(double));
	#pragma acc enter data copyin(mom_h[0:OSPG_MSIZE])
	double * md = (double *) acc_deviceptr(mom_h);
	for(int mu = 0; mu < 4; mu++) mom_ptr_d[mu] = (void *) (md + (size_t) mu * 2 * OSPG_VOLH * 10);
	osp_quda_gauge_reset_times();
	initialized = 1;
	if(0 == devinfo.myrank)
		printf("QUDA gauge MD initialised: %d paths per direction (c0 = %.16g, c1 = %.16g), recon 18\n", npaths,
					 (double) C_ZERO, (double) C_ONE);
}

void osp_quda_gauge_finalize(void)
{
	if(!initialized) return;
	osp_quda_gauge_print_times("since last reset");
	ospq_free_gauge_paths(paths, lengths, coeffs, npaths);
	#pragma acc exit data delete(mom_h)
	free(mom_h); mom_h = NULL;
	initialized = 0;
}

// OSP momentum H (traceless Hermitian) -> QUDA P = i H, recon-10 layout
// [P01.re, P01.im, P02.re, P02.im, P12.re, P12.im, P00.im, P11.im, P22.im, 0]
// (include/gauge_field_order.h:1264-1276)
static void mom_osp_to_qdp(const thmat_soa * H)
{
	#pragma acc parallel loop collapse(2) present(H) present(mom_h)
	for(int dp = 0; dp < 8; dp++){
		for(int i = 0; i < OSPG_VOLH; i++){
			const int mu = dp >> 1, q = OSPG_QPAR(dp & 1), ih = i + OSPG_HOFF;
			double * m = mom_h + (((size_t) mu * 2 + q) * OSPG_VOLH + i) * 10;
			const d_complex c01 = H[dp].c01[ih], c02 = H[dp].c02[ih], c12 = H[dp].c12[ih];
			const double r00 = H[dp].rc00[ih], r11 = H[dp].rc11[ih];
			m[0] = -cimag(c01); m[1] = creal(c01);
			m[2] = -cimag(c02); m[3] = creal(c02);
			m[4] = -cimag(c12); m[5] = creal(c12);
			m[6] = r00; m[7] = r11; m[8] = -r00 - r11; m[9] = 0.0;
		}
	}
}

// QUDA P -> OSP H = -i P on the local slab (halos untouched)
static void mom_qdp_to_osp(thmat_soa * H)
{
	#pragma acc parallel loop collapse(2) present(H) present(mom_h)
	for(int dp = 0; dp < 8; dp++){
		for(int i = 0; i < OSPG_VOLH; i++){
			const int mu = dp >> 1, q = OSPG_QPAR(dp & 1), ih = i + OSPG_HOFF;
			const double * m = mom_h + (((size_t) mu * 2 + q) * OSPG_VOLH + i) * 10;
			H[dp].c01[ih] = m[1] - I * m[0];
			H[dp].c02[ih] = m[3] - I * m[2];
			H[dp].c12[ih] = m[5] - I * m[4];
			H[dp].rc00[ih] = m[6];
			H[dp].rc11[ih] = m[7];
		}
	}
}

// QUDA P (anti-Hermitian) -> OSP tamat (anti-Hermitian: c01, c02, c12, Im A00, Im A11)
static void mom_qdp_to_tamat(tamat_soa * A)
{
	#pragma acc parallel loop collapse(2) present(A) present(mom_h)
	for(int dp = 0; dp < 8; dp++){
		for(int i = 0; i < OSPG_VOLH; i++){
			const int mu = dp >> 1, q = OSPG_QPAR(dp & 1), ih = i + OSPG_HOFF;
			const double * m = mom_h + (((size_t) mu * 2 + q) * OSPG_VOLH + i) * 10;
			A[dp].c01[ih] = m[0] + I * m[1];
			A[dp].c02[ih] = m[2] + I * m[3];
			A[dp].c12[ih] = m[4] + I * m[5];
			A[dp].ic00[ih] = m[6];
			A[dp].ic11[ih] = m[7];
		}
	}
}

// links from the QDP buffer back to OSP rows 0,1, with the Gram-Schmidt re-unitarisation OSP applies
// after every link update (OpenAcc/su3_utilities.h:1496-1535); then the gauge halo exchange.
static void conf_qdp_to_osp(su3_soa * U)
{
	const double * g = osp_quda_qdp_gauge_buffer();
	#pragma acc parallel loop collapse(2) present(U) present(g[0:(size_t)4*2*OSPG_VOLH*18])
	for(int dp = 0; dp < 8; dp++){
		for(int i = 0; i < OSPG_VOLH; i++){
			const int mu = dp >> 1, q = OSPG_QPAR(dp & 1), ih = i + OSPG_HOFF;
			const double * s = g + (((size_t) mu * 2 + q) * OSPG_VOLH + i) * 18;
			d_complex a0 = s[0] + I * s[1], a1 = s[2] + I * s[3], a2 = s[4] + I * s[5];
			d_complex b0 = s[6] + I * s[7], b1 = s[8] + I * s[9], b2 = s[10] + I * s[11];
			double n = creal(a0)*creal(a0) + cimag(a0)*cimag(a0) + creal(a1)*creal(a1) + cimag(a1)*cimag(a1)
				+ creal(a2)*creal(a2) + cimag(a2)*cimag(a2);
			n = 1.0 / sqrt(n);
			a0 *= n; a1 *= n; a2 *= n;
			const d_complex sp = conj(a0) * b0 + conj(a1) * b1 + conj(a2) * b2;
			b0 -= sp * a0; b1 -= sp * a1; b2 -= sp * a2;
			n = creal(b0)*creal(b0) + cimag(b0)*cimag(b0) + creal(b1)*creal(b1) + cimag(b1)*cimag(b1)
				+ creal(b2)*creal(b2) + cimag(b2)*cimag(b2);
			n = 1.0 / sqrt(n);
			U[dp].r0.c0[ih] = a0; U[dp].r0.c1[ih] = a1; U[dp].r0.c2[ih] = a2;
			U[dp].r1.c0[ih] = b0 * n; U[dp].r1.c1[ih] = b1 * n; U[dp].r1.c2[ih] = b2 * n;
		}
	}
#ifdef MULTIDEVICE
	communicate_su3_borders(U, GAUGE_HALO);
#endif
}

static void quda_force(const QudaGaugeParam * gp, double eps)
{
	QudaGaugeParam fp = *gp;
	fp.use_resident_gauge = 1;
	fp.use_resident_mom = 1;
	fp.make_resident_mom = 1;
	fp.return_result_mom = 0;
	fp.overwrite_mom = 0;
	const double t0 = wtime();
	// P <- TA(P - eps U sum_p c_p W_p) (include/kernels/gauge_force.cuh:83-87)
	computeGaugeForceQuda(NULL, NULL, paths, lengths, coeffs, npaths, 5, eps, &fp);
	osp_quda_gauge_prof.forces += wtime() - t0;
	osp_quda_gauge_prof.nforces++;
}

static void quda_update(const QudaGaugeParam * gp, double dt)
{
	QudaGaugeParam up = *gp;
	up.use_resident_gauge = 1;
	up.use_resident_mom = 1;
	up.make_resident_gauge = 1;
	up.make_resident_mom = 1;
	up.return_result_gauge = 0;
	const double t0 = wtime();
	// U <- exp(dt P) U. exact = 0: 8th-order Taylor/Horner (lib/gauge_update_quda.cu:13), error
	// |dt P|^9/9! ~ 1e-17 here. The "exact" TIFR expsu3 (include/quda_matrix.h:987) is an eigen-decomposition
	// that loses precision for the small, nearly degenerate dt P of an MD step: 1e-11 link differences vs
	// OSP's Cayley-Hamilton exponential after one G (job 65437974).
	updateGaugeFieldQuda(NULL, NULL, dt, 0, 0, &up);
	osp_quda_gauge_prof.updates += wtime() - t0;
	osp_quda_gauge_prof.nupdates++;
}

// gauge kick of OSP: H <- H - i deltas[k] F, F = TA(U S) (mom_sum_mult); with P = i H this is
// P <- P + deltas[k] F, i.e. QUDA's eps = -deltas[k]. Drift exp(i deltas[4] H) = exp(deltas[4] P).
void osp_quda_gauge_md(su3_soa * tconf_acc, thmat_soa * tmomenta)
{
	const double t0 = wtime();
	QudaGaugeParam gp;
	thin_param(&gp);
	void ** gd = osp_quda_pack_thin_gauge(tconf_acc);
	loadGaugeQuda((void *) gd, &gp);
	const double t1 = wtime();
	mom_osp_to_qdp(tmomenta);
	ospq_shim_load_mom_device(mom_ptr_d, &gp);
	const double t2 = wtime();

	quda_force(&gp, -deltas_Omelyan[3]);
	quda_update(&gp, deltas_Omelyan[4]);
	for(int md = 1; md < md_parameters.gauge_scale; md++){
		quda_force(&gp, -deltas_Omelyan[5]);
		quda_update(&gp, deltas_Omelyan[4]);
		quda_force(&gp, -deltas_Omelyan[6]);
		quda_update(&gp, deltas_Omelyan[4]);
	}
	quda_force(&gp, -deltas_Omelyan[5]);
	quda_update(&gp, deltas_Omelyan[4]);
	quda_force(&gp, -deltas_Omelyan[3]);

	const double t3 = wtime();
	ospq_shim_save_gauge_device(gd, &gp);
	conf_qdp_to_osp(tconf_acc);
	const double t4 = wtime();
	ospq_shim_save_mom_device(mom_ptr_d, &gp);
	ospq_shim_free_mom();
	mom_qdp_to_osp(tmomenta);
	const double t5 = wtime();
	osp_quda_invalidate_gauge(); // the solver must reload its phased smeared field

	osp_quda_gauge_prof.ncalls++;
	osp_quda_gauge_prof.pack_load += t1 - t0;
	osp_quda_gauge_prof.mom_in += t2 - t1;
	osp_quda_gauge_prof.conf_out += t4 - t3;
	osp_quda_gauge_prof.mom_out += t5 - t4;
	osp_quda_gauge_prof.total += t5 - t0;
	if(verbosity_lv > 3 && 0 == devinfo.myrank) printf("QUDA gauge MD: G done in %.4f s\n", t5 - t0);
}

void osp_quda_gauge_md_checked(void * tconf_acc, void * tmomenta, size_t conf_size, size_t mom_size)
{
	if(conf_size != sizeof(su3_soa) || mom_size != sizeof(thmat_soa)){
		printf("MPI%02d - QudaGaugeMD called with single-precision fields: not supported\n", devinfo.myrank);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
	osp_quda_gauge_md((su3_soa *) tconf_acc, (thmat_soa *) tmomenta);
}

void osp_quda_gauge_force(const su3_soa * u, tamat_soa * ipdot)
{
	QudaGaugeParam gp;
	thin_param(&gp);
	void ** gd = osp_quda_pack_thin_gauge(u);
	loadGaugeQuda((void *) gd, &gp);
	#pragma acc parallel loop present(mom_h)
	for(size_t k = 0; k < OSPG_MSIZE; k++) mom_h[k] = 0.0;
	ospq_shim_load_mom_device(mom_ptr_d, &gp);
	QudaGaugeParam fp = gp;
	fp.use_resident_gauge = 1; fp.use_resident_mom = 1; fp.make_resident_mom = 1; fp.return_result_mom = 0;
	fp.overwrite_mom = 1;
	computeGaugeForceQuda(NULL, NULL, paths, lengths, coeffs, npaths, 5, -1.0, &fp); // P = TA(U S)
	ospq_shim_save_mom_device(mom_ptr_d, &gp);
	ospq_shim_free_mom();
	mom_qdp_to_tamat(ipdot);
	osp_quda_invalidate_gauge();
}

#endif // USE_QUDA
