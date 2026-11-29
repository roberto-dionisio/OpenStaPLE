// See quda_shim.h. Uses QUDA internals of develop af7e150:
//  - globals `quda::GaugeField *gaugePrecise` (lib/interface_quda.cpp:79) and `quda::GaugeField momResident`
//    (lib/interface_quda.cpp:111), exported by libquda.so;
//  - quda::GaugeFieldParam(const QudaGaugeParam &, void *, QudaLinkType) (include/gauge_field.h:104) wrapping
//    our device buffer as a reference field (QDP order, location CUDA) and GaugeField::copy, which copies
//    device -> device with reordering (lib/gauge_field.cpp:1009-1017; the same path loadGaugeQuda takes for
//    device pointers, validated in quda_solver_test (e));
//  - momResident creation as in momResidentQuda (lib/interface_quda.cpp, native recon-10 field).
// Must be compiled with the definitions QUDA was built with (MPI_COMMS, MULTI_GPU, QUDA_PRECISION,
// QUDA_RECONSTRUCT, interfaces), see configure.ac.
#ifdef USE_QUDA
#include <quda.h>
#include <gauge_field.h>
#include <quda_api.h>
#include <color_spinor_field.h>
#include <dirac_quda.h>
#include <staggered_oprod.h>
#include "quda_shim.h"

extern quda::GaugeField *gaugePrecise;
extern quda::GaugeField momResident;
namespace quda {
  extern std::vector<ColorSpinorField> solutionResident; // lib/interface_quda.cpp:142
  void setDiracParam(DiracParam &diracParam, QudaInvertParam *inv_param, bool pc); // :1649
}

namespace {
  quda::GaugeField wrap(void **d_ptrs, QudaGaugeParam *param, QudaLinkType type)
  {
    quda::GaugeFieldParam gp(*param, (void *)d_ptrs, type);
    gp.location = QUDA_CUDA_FIELD_LOCATION;
    gp.create = QUDA_REFERENCE_FIELD_CREATE;
    gp.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
    return quda::GaugeField(gp);
  }
}

extern "C" void ospq_shim_save_gauge_device(void **d_ptrs, QudaGaugeParam *param)
{
  if (!gaugePrecise) errorQuda("ospq_shim_save_gauge_device: no resident gauge field");
  quda::GaugeField out = wrap(d_ptrs, param, QUDA_WILSON_LINKS);
  out.copy(*gaugePrecise);
  qudaDeviceSynchronize();
}

extern "C" void ospq_shim_load_mom_device(void **d_ptrs, QudaGaugeParam *param)
{
  quda::GaugeField in = wrap(d_ptrs, param, QUDA_ASQTAD_MOM_LINKS);
  quda::GaugeFieldParam np(*param, nullptr, QUDA_ASQTAD_MOM_LINKS);
  np.location = QUDA_CUDA_FIELD_LOCATION;
  np.create = QUDA_NULL_FIELD_CREATE;
  np.reconstruct = QUDA_RECONSTRUCT_10;
  np.link_type = QUDA_ASQTAD_MOM_LINKS;
  np.setPrecision(param->cuda_prec, true);
  momResident = quda::GaugeField(np);
  momResident.copy(in);
  qudaDeviceSynchronize();
}

extern "C" void ospq_shim_save_mom_device(void **d_ptrs, QudaGaugeParam *param)
{
  if (momResident.empty()) errorQuda("ospq_shim_save_mom_device: no resident momentum");
  quda::GaugeField out = wrap(d_ptrs, param, QUDA_ASQTAD_MOM_LINKS);
  out.copy(momResident);
  qudaDeviceSynchronize();
}

extern "C" void ospq_shim_oprod_resident(void **d_oprod, QudaGaugeParam *gparam, QudaInvertParam *iparam,
                                         const double *coeff, int n)
{
  if (quda::solutionResident.size() < (size_t)n) errorQuda("ospq_shim_oprod_resident: %d resident solutions needed", n);
  // device force field as in computeStaggeredForceQuda (lib/interface_quda.cpp:4406-4411)
  quda::GaugeFieldParam fp(*gparam, nullptr, QUDA_GENERAL_LINKS);
  fp.location = QUDA_CUDA_FIELD_LOCATION;
  fp.reconstruct = QUDA_RECONSTRUCT_NO;
  fp.create = QUDA_ZERO_FIELD_CREATE;
  fp.setPrecision(QUDA_DOUBLE_PRECISION, true);
  quda::GaugeField force(fp);
  quda::GaugeField *force_[2] = {&force, nullptr};
  // full-parity spinor (lib/interface_quda.cpp:4413-4427)
  quda::ColorSpinorParam qp;
  qp.location = QUDA_CUDA_FIELD_LOCATION;
  qp.nColor = 3;
  qp.nSpin = 1;
  qp.siteSubset = QUDA_FULL_SITE_SUBSET;
  qp.siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
  qp.nDim = 4;
  qp.pc_type = QUDA_4D_PC;
  qp.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_DOUBLE_PRECISION, true);
  qp.pad = 0;
  for (int d = 0; d < 4; d++) qp.x[d] = gparam->X[d];
  qp.x[4] = 1;
  qp.create = QUDA_NULL_FIELD_CREATE;
  qp.gammaBasis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
  quda::ColorSpinorField x(qp);
  quda::DiracParam dp;
  quda::setDiracParam(dp, iparam, true);
  quda::Dirac *dirac = quda::Dirac::create(dp);
  for (int i = 0; i < n; i++) {
    x.Even() = quda::solutionResident[i];
    dirac->Dslash(x.Odd(), x.Even(), QUDA_ODD_PARITY);
    double c[2] = {coeff[i], 0.0};
    quda::computeStaggeredOprod(force_, x, c, 1);
  }
  delete dirac;
  // output buffer: device (gparam->location CUDA) or host (CPU) QDP buffer
  quda::GaugeFieldParam op(*gparam, (void *)d_oprod, QUDA_GENERAL_LINKS);
  op.create = QUDA_REFERENCE_FIELD_CREATE;
  op.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
  quda::GaugeField out(op);
  out.copy(force);
  qudaDeviceSynchronize();
}

extern "C" void ospq_shim_free_mom(void) { momResident = quda::GaugeField(); }
#endif
