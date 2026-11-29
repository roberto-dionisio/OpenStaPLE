// See quda_params.h. QUDA API: develop af7e150, include/quda.h, include/enum_quda.h.
#ifdef USE_QUDA
#include <quda.h>
#include <stdlib.h>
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

void ospq_thin_gauge_param(QudaGaugeParam * gp, const int X[4], QudaReconstructType recon)
{
	*gp = newQudaGaugeParam();
	gp->location = QUDA_CPU_FIELD_LOCATION;
	for(int d = 0; d < 4; d++) gp->X[d] = X[d];
	gp->anisotropy = 1.0;
	gp->tadpole_coeff = 1.0;
	gp->type = QUDA_WILSON_LINKS;            // gaugePrecise, used by computeGaugeForceQuda / updateGaugeFieldQuda
	gp->gauge_order = QUDA_QDP_GAUGE_ORDER;
	gp->t_boundary = QUDA_PERIODIC_T;
	gp->cpu_prec = QUDA_DOUBLE_PRECISION;
	gp->cuda_prec = QUDA_DOUBLE_PRECISION;
	gp->reconstruct = recon;                 // SU(3) links: 12 allowed (lib/gauge_field.cpp:78-80)
	gp->cuda_prec_sloppy = QUDA_DOUBLE_PRECISION;
	gp->reconstruct_sloppy = recon;
	gp->cuda_prec_refinement_sloppy = QUDA_DOUBLE_PRECISION;
	gp->reconstruct_refinement_sloppy = recon;
	gp->cuda_prec_precondition = QUDA_DOUBLE_PRECISION;
	gp->reconstruct_precondition = recon;
	gp->cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;
	gp->reconstruct_eigensolver = recon;
	gp->gauge_fix = QUDA_GAUGE_FIXED_NO;
	gp->ga_pad = 0;
	gp->staggered_phase_type = QUDA_STAGGERED_PHASE_NO;
	gp->staggered_phase_applied = 0;
	gp->i_mu = 0.0;
	gp->overwrite_mom = 0;
	gp->use_resident_gauge = 0;
	gp->use_resident_mom = 0;
	gp->make_resident_gauge = 0;
	gp->make_resident_mom = 0;
	gp->return_result_gauge = 0;
	gp->return_result_mom = 0;
}

int ospq_gauge_paths(double c0, double c1, int **** paths_out, int ** lengths_out, double ** coeffs_out)
{
	const int num = (c1 != 0.0) ? 24 : 6;
	const int maxlen = 5;
	int *** paths = (int ***) malloc(4 * sizeof(int **));
	int * lengths = (int *) malloc(num * sizeof(int));
	double * coeffs = (double *) malloc(num * sizeof(double));
	for(int mu = 0; mu < 4; mu++){
		paths[mu] = (int **) malloc(num * sizeof(int *));
		for(int i = 0; i < num; i++) paths[mu][i] = (int *) calloc(maxlen, sizeof(int));
		const int M = mu, m = 7 - mu;
		int k = 0;
		for(int nu = 0; nu < 4; nu++){ // plaquette staples, from x+mu back to x
			if(nu == mu) continue;
			const int N = nu, n = 7 - nu;
			int a[3] = {N, m, n}, b[3] = {n, m, N};
			for(int j = 0; j < 3; j++){ paths[mu][k][j] = a[j]; paths[mu][k + 1][j] = b[j]; }
			k += 2;
		}
		if(num == 24){
			for(int nu = 0; nu < 4; nu++){ // 1x2 rectangle staples: 4 of type 2mu x nu, 2 of type mu x 2nu
				if(nu == mu) continue;
				const int N = nu, n = 7 - nu;
				const int r[6][5] = {{M, N, m, m, n}, {N, m, m, n, M}, {n, m, m, N, M}, {M, n, m, m, N},
														 {n, n, m, N, N}, {N, N, m, n, n}};
				for(int t = 0; t < 6; t++, k++) for(int j = 0; j < 5; j++) paths[mu][k][j] = r[t][j];
			}
		}
	}
	for(int i = 0; i < num; i++){
		lengths[i] = (i < 6) ? 3 : 5;
		coeffs[i] = (i < 6) ? c0 : c1;
	}
	*paths_out = paths; *lengths_out = lengths; *coeffs_out = coeffs;
	return num;
}

void ospq_free_gauge_paths(int *** paths, int * lengths, double * coeffs, int num)
{
	for(int mu = 0; mu < 4; mu++){
		for(int i = 0; i < num; i++) free(paths[mu][i]);
		free(paths[mu]);
	}
	free(paths); free(lengths); free(coeffs);
}
#endif
