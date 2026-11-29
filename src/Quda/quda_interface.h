#ifndef QUDA_INTERFACE_H_
#define QUDA_INTERFACE_H_

// OpenStaPLE <-> QUDA glue (Phase 2: multishift CG through QUDA, host staging).
// Compiled only with configure --with-quda (-DUSE_QUDA). See docs/QUDA_SOLVER.md.
//
// Conventions (docs/QUDA_NOTES.md sections 1-3):
//  - gauge: Utilde_mu(x) = exp(i theta_mu(x)) V_mu(x), all 3 rows (row 2 rebuilt as
//    conj(r0 x r1), as OSP kernels do), QDP order, recon 18, MILC phase type, applied = 1;
//  - spinors: one parity, QUDA_DIRAC_ORDER = [x_cb][colour][re,im];
//  - local slab of OSP half index idxh <-> QUDA x_cb = idxh - D3_HALO*LNH_VOL3/2,
//    OSP parity p <-> QUDA parity (p + D3_HALO) & 1;
//  - D_QUDA = 2 D_OSP, M_pc(QUDA) = 4 M_OSP, offset_i = 4 (m^2 + b_i), X_i(OSP) = 4 x_i(QUDA).

#ifdef USE_QUDA

#include "../OpenAcc/struct_c_def.h"
#include "../Include/fermion_parameters.h"
#include "../RationalApprox/rationalapprox.h"

// statistics of the last QUDA solve (multishift or test calls), host side
typedef struct osp_quda_solve_info_t {
	int nshifts;
	int iter;
	double secs;
	double gflops;
	// OSP shift order. true_res = |chi - (M_OSP + b_i) X_i| / |chi| recomputed with OSP's own
	// operator after the solve (osp_quda_multishift only; always valid). quda_true_res = what QUDA
	// reports in true_res_offset: valid with sloppy double only; with mixed precision QUDA af7e150
	// reads it out of bounds for the refined shifts i > 0 (docs/QUDA_NOTES.md, solver port notes).
	double true_res[MAX_APPROX_ORDER];
	double quda_true_res[MAX_APPROX_ORDER];
	double iter_res[MAX_APPROX_ORDER];  // QUDA iterated residuals of the multishift CG
	int gauge_reloads;                   // number of loadGaugeQuda calls since init
	int gauge_skips;                     // number of skipped (unchanged) reloads since init
} osp_quda_solve_info;

extern osp_quda_solve_info osp_quda_last_solve;

// cumulative wall-clock profile of osp_quda_multishift (rank 0 values, seconds), printed by
// osp_quda_finalize; reset with osp_quda_reset_times
typedef struct osp_quda_times_t {
	int ncalls, nloads;
	long iters;
	double gauge_pack;   // device pack + change detection (+ allreduce)
	double gauge_d2h;    // copy of the packed field to the host (only when changed)
	double gauge_load;   // loadGaugeQuda
	double spinor_in;    // source pack + D2H
	double solve;        // invertMultiShiftQuda (incl. QUDA's own H2D/D2H and refinement)
	double spinor_out;   // H2D + unpack (x4) + fermion halo exchange
	double recheck;      // residual recomputation with OSP's operator
	double total;
} osp_quda_times;
extern osp_quda_times osp_quda_prof;
void osp_quda_reset_times(void);
void osp_quda_print_times(const char * label);

// Life cycle. osp_quda_init() must be called after MPI/geometry init and OpenACC device
// selection, with the same device index; it initialises MPI itself if OSP did not
// (single-rank builds) and finalises it again in osp_quda_finalize().
// Precision knobs come from inverter_tricks (QudaSloppyPrecision, QudaReliableDelta, QudaVerbosity).
void osp_quda_init(int device);
void osp_quda_finalize(void);
int  osp_quda_is_initialized(void);
// change the sloppy precision at run time (0 double, 1 single, 2 half; tests). The gauge
// field is reloaded at the next solve.
void osp_quda_set_sloppy_precision(int code);

// Gauge field: pack exp(i phases) u (device arrays, `present`) into the QDP buffer on the
// device, compare with what was loaded last time (exact, all ranks), and call loadGaugeQuda
// only if something changed. phases == NULL: no phases (layout tests only).
// Returns 1 if the field was (re)loaded, 0 if QUDA already had it.
int  osp_quda_load_gauge(const su3_soa * u, const double_soa * phases);
void osp_quda_invalidate_gauge(void);
// Pack u (no phases) into the shared QDP device buffer for other QUDA users (gauge MD, quda_gauge.c);
// invalidates the solver's cached fermion field. Returns the host array of the 4 device pointers.
void ** osp_quda_pack_thin_gauge(const su3_soa * u);
// host address of the QDP buffer ([4][2][LOC_SIZEH][18] doubles, present on the device)
double * osp_quda_qdp_gauge_buffer(void);
// host copy of the QDP buffer last loaded ([4][2*LOC_SIZEH*18] doubles, QUDA parity order)
const double * osp_quda_gauge_host_buffer(void);
// saveGaugeQuda of the resident field into a host QDP buffer of the same size
void osp_quda_save_gauge(double * qdp_out);

// Spinor staging (device vec3_soa <-> host QUDA order, local slab only, LOC_SIZEH*3 complex).
void osp_quda_pack_vec(const vec3_soa * in, d_complex * host_out);
// out = scale * host_in on the local slab, 0 elsewhere; then fermion halo exchange.
void osp_quda_unpack_vec(const d_complex * host_in, vec3_soa * out, double scale);

// Operators on the currently loaded gauge field (tests). Inputs/outputs are OSP device fields.
// out = D_QUDA in on OSP parity out_parity (D_QUDA = 2 D_OSP), out has valid halos.
void osp_quda_dslash(vec3_soa * out, const vec3_soa * in, int osp_out_parity);
// out = MatQuda in = (4 m^2 - D_eo D_oe)_QUDA on OSP even sites (= 4 M_OSP).
void osp_quda_mat(vec3_soa * out, const vec3_soa * in, double mass);

// Host-only variants (no OpenACC involved): buffers in QUDA order on the host, local slab,
// gauge [4][2][LOC_SIZEH][18] QDP with QUDA parity, spinors [LOC_SIZEH][3] complex.
// Used to validate the QUDA mapping against reference data independently of OSP kernels.
void osp_quda_load_gauge_host(const double * qdp);   // unconditional loadGaugeQuda
// out = D_QUDA in, quda_out_parity = destination parity in QUDA convention
void osp_quda_dslash_host(d_complex * out, const d_complex * in, int quda_out_parity);
void osp_quda_mat_host(d_complex * out, const d_complex * in, double mass);
// x[i] = (M_OSP + b_i)^-1 b in OSP normalisation (factor 4 applied), returns iterations;
// fills osp_quda_last_solve
int osp_quda_multishift_host(d_complex ** x, const d_complex * b, double mass, int n, const double * shifts,
														 double res, int max_cg);
// QUDA parity of OSP's even sites (D3_HALO & 1)
int osp_quda_even_parity(void);

// Phase 4.1 (WIP): with keep = 1 the next osp_quda_multishift keeps its solutions resident in QUDA and does
// NOT return them (out[] untouched, no residual recheck); osp_quda_oprod_accumulate then adds OSP's phase-free
// outer product O (fermion_force_utilities.c:30-93) of those solutions with coefficients a_i to aux (gl3, device).
void osp_quda_set_keep_solutions(int keep);
void osp_quda_oprod_accumulate(ferm_param * pars, const RationalApprox * approx, su3_soa * aux);

// Same contract as multishift_invert(): out[i] = (M_OSP[u] + RA_b[i])^-1 in, i < approx_order,
// with valid fermion halos; adds the iterations to multishift_invert_iterations.
// The residual of every shift is recomputed with OSP's operator (as multishift_invert does);
// returns INVERTER_FAILURE if some |r|/|chi| > 1 or NaN (same acceptance as OSP), else SUCCESS.
int osp_quda_multishift(const su3_soa * u, ferm_param * pars, const RationalApprox * approx,
												vec3_soa * out, const vec3_soa * in, double res, int max_cg, int * cg_return);

#endif // USE_QUDA
#endif // QUDA_INTERFACE_H_
