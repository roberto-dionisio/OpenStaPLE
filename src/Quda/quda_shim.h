#ifndef QUDA_SHIM_H_
#define QUDA_SHIM_H_

// C entry points into QUDA internals that the public quda.h does not provide (docs/QUDA_SOLVER.md §9):
// device-to-device copies between QUDA's resident fields and OpenStaPLE-owned device buffers in QDP
// order. Implemented in quda_shim.cpp (compiled with QUDA's host compiler and QUDA's headers).
// d_ptrs: host array of 4 device pointers (one per direction), QDP order; param: the QudaGaugeParam
// describing the buffer (X, order, precision, reconstruct of the resident field).

#ifdef USE_QUDA
#include <quda.h>
#ifdef __cplusplus
extern "C" {
#endif
// *gaugePrecise -> our device buffer [4][2*VolCB*18]
void ospq_shim_save_gauge_device(void ** d_ptrs, QudaGaugeParam * param);
// our device momentum buffer [4][2*VolCB*10] (recon-10 layout) -> momResident (created)
void ospq_shim_load_mom_device(void ** d_ptrs, QudaGaugeParam * param);
// momResident -> our device momentum buffer (momResident kept)
void ospq_shim_save_mom_device(void ** d_ptrs, QudaGaugeParam * param);
// free momResident
void ospq_shim_free_mom(void);
// Phase-free staggered outer product of the resident multishift solutions (Phase 4.1, WIP):
// O_mu(x) += sum_i coeff[i] * [x_i(x+mu) x_i(x)^dag] with x_i = (x_e = solutionResident[i], x_o = D^Q_oe x_e),
// computeStaggeredOprod (include/staggered_oprod.h); result (GL(3), recon 18) written to our QDP device
// buffer d_oprod. With coeff[i] = 8 a_i (QUDA units x_e = X/4, x_o = h/2) this is OSP's O (QUDA_NOTES §4.1).
// gparam: QDP device buffer description (X, double); iparam: the solver's invert parameters (dirac).
void ospq_shim_oprod_resident(void ** d_oprod, QudaGaugeParam * gparam, QudaInvertParam * iparam,
															const double * coeff, int n);
#ifdef __cplusplus
}
#endif
#endif
#endif
