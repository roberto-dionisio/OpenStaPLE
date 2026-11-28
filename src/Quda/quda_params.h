#ifndef QUDA_PARAMS_H_
#define QUDA_PARAMS_H_

// QUDA parameter sets used by OpenStaPLE (docs/QUDA_SOLVER.md §3-4). QUDA-only: no OpenStaPLE
// headers, so that standalone drivers (quda_ref_check) use exactly the production settings.
// Include after <quda.h>.

#ifdef USE_QUDA
#include <quda.h>

// Phased U(3) links (all OSP phases multiplied in): QDP order, recon 18 at every precision,
// MILC phase type with applied = 1 (QUDA never touches the phases), periodic t.
// X = local dimensions in OSP logical order (d0 fastest).
void ospq_gauge_param(QudaGaugeParam * gp, const int X[4], QudaPrecision sloppy);

// Naive staggered, even-even (or odd-odd) preconditioned, MATPC solution + DIRECT_PC solve,
// mass normalisation, L2 relative residual, true residual + refinement, host spinors in
// QUDA_DIRAC_ORDER. kappa = 1/2 (makes MatQuda's PC rescaling 0.25/kappa^2 the identity).
void ospq_invert_param(QudaInvertParam * ip, double mass, int matpc_odd, QudaPrecision sloppy,
											 double reliable_delta, QudaVerbosity verbosity);

// Thin SU(3) links for the gauge MD (no phases): QDP order, QUDA_STAGGERED_PHASE_NO, applied 0,
// periodic t, reconstruct `recon` (18 or 12) for every copy, double precision.
void ospq_thin_gauge_param(QudaGaugeParam * gp, const int X[4], QudaReconstructType recon);

// Gauge-force paths of the plaquette + 1x2 rectangle action, QUDA encoding (0..3 = +dir, 7-d = -d,
// paths start at x+mu, tests/gauge_path_test.cpp): per direction 6 plaquette staples (coefficient c0)
// and, if c1 != 0, 18 rectangle staples (coefficient c1). Allocates paths[4][num][5], lengths[num],
// coeffs[num]; returns num.
int ospq_gauge_paths(double c0, double c1, int **** paths, int ** lengths, double ** coeffs);
void ospq_free_gauge_paths(int *** paths, int * lengths, double * coeffs, int num);

#endif
#endif
