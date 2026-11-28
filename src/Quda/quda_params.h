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

#endif
#endif
