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
#include "quda_shim.h"

extern quda::GaugeField *gaugePrecise;
extern quda::GaugeField momResident;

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

extern "C" void ospq_shim_free_mom(void) { momResident = quda::GaugeField(); }
#endif
