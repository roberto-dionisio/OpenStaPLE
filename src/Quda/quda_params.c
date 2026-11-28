// See quda_params.h. QUDA API: develop af7e150, include/quda.h, include/enum_quda.h.
#ifdef USE_QUDA
#include <quda.h>
#include "./quda_params.h"

void ospq_gauge_param(QudaGaugeParam * gp, const int X[4], QudaPrecision sloppy)
{
	*gp = newQudaGaugeParam();               // quda.h:1067
	gp->location = QUDA_CPU_FIELD_LOCATION;
	for(int d = 0; d < 4; d++) gp->X[d] = X[d];
	gp->anisotropy = 1.0;                    // checked for QUDA_WILSON_LINKS (lib/check_params.h)
	gp->tadpole_coeff = 1.0;
	gp->type = QUDA_WILSON_LINKS;            // QUDA_STAGGERED_DSLASH uses gaugePrecise
	gp->gauge_order = QUDA_QDP_GAUGE_ORDER;  // gauge[mu][(parity*VolCB + x_cb)*18 + 2(3r+c) + reim]
	gp->t_boundary = QUDA_PERIODIC_T;        // all boundary signs are in our phases
	gp->cpu_prec = QUDA_DOUBLE_PRECISION;
	gp->cuda_prec = QUDA_DOUBLE_PRECISION;
	gp->reconstruct = QUDA_RECONSTRUCT_NO;   // U(3) links with OSP's KS pattern: no 12/8
	gp->cuda_prec_sloppy = sloppy;
	gp->reconstruct_sloppy = QUDA_RECONSTRUCT_NO;
	gp->cuda_prec_refinement_sloppy = sloppy;
	gp->reconstruct_refinement_sloppy = QUDA_RECONSTRUCT_NO;
	gp->cuda_prec_precondition = sloppy;
	gp->reconstruct_precondition = QUDA_RECONSTRUCT_NO;
	gp->cuda_prec_eigensolver = sloppy;
	gp->reconstruct_eigensolver = QUDA_RECONSTRUCT_NO;
	gp->gauge_fix = QUDA_GAUGE_FIXED_NO;
	gp->ga_pad = 0;
	// the only phase type with an instantiated staggered dslash for SU3 links
	// (lib/dslash_staggered.hpp:54-76); any other value silently computes nothing
	gp->staggered_phase_type = QUDA_STAGGERED_PHASE_MILC;
	gp->staggered_phase_applied = 1;
	gp->i_mu = 0.0;
}

void ospq_invert_param(QudaInvertParam * ip, double mass, int matpc_odd, QudaPrecision sloppy,
											 double reliable_delta, QudaVerbosity verbosity)
{
	*ip = newQudaInvertParam();              // quda.h:1076
	ip->dslash_type = QUDA_STAGGERED_DSLASH;
	ip->inv_type = QUDA_CG_INVERTER;
	ip->mass = mass;                         // overwritten by sqrt(offset[0]/4) in invertMultiShiftQuda
	// MatQuda rescales a PC result by 0.25/kappa^2 with QUDA_MASS_NORMALIZATION, also for
	// staggered (lib/interface_quda.cpp:2467-2469): kappa = 1/2 makes it the identity.
	ip->kappa = 0.5;
	ip->tol = 1e-10;
	ip->maxiter = 10000;
	ip->reliable_delta = (sloppy == QUDA_DOUBLE_PRECISION) ? 0.0 : reliable_delta;
	ip->reliable_delta_refinement = ip->reliable_delta;
	ip->residual_type = QUDA_L2_RELATIVE_RESIDUAL;
	ip->solution_type = QUDA_MATPC_SOLUTION;
	ip->solve_type = QUDA_DIRECT_PC_SOLVE;
	ip->matpc_type = matpc_odd ? QUDA_MATPC_ODD_ODD : QUDA_MATPC_EVEN_EVEN;
	ip->dagger = QUDA_DAG_NO;
	ip->mass_normalization = QUDA_MASS_NORMALIZATION;   // no source rescaling (lib/solve.cpp:37-50)
	ip->solver_normalization = QUDA_DEFAULT_NORMALIZATION;
	ip->cpu_prec = QUDA_DOUBLE_PRECISION;
	ip->cuda_prec = QUDA_DOUBLE_PRECISION;
	// all sloppy precisions equal to the loaded gauge copies (else checkGauge reloads them)
	ip->cuda_prec_sloppy = sloppy;
	ip->cuda_prec_refinement_sloppy = sloppy;
	ip->cuda_prec_precondition = sloppy;
	ip->cuda_prec_eigensolver = sloppy;
	ip->dirac_order = QUDA_DIRAC_ORDER;      // [x_cb][colour][re,im] for nSpin = 1
	ip->gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
	ip->input_location = QUDA_CPU_FIELD_LOCATION;
	ip->output_location = QUDA_CPU_FIELD_LOCATION;
	ip->use_init_guess = QUDA_USE_INIT_GUESS_NO;
	ip->compute_true_res = 1;
	ip->verbosity = verbosity;
}
#endif
