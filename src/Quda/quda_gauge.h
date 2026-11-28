#ifndef QUDA_GAUGE_H_
#define QUDA_GAUGE_H_

// Gauge part of the MD on QUDA (Phase 3a, docs/QUDA_SOLVER.md §9): one call replaces
// multistep_2MN_gauge (the inner Omelyan G(eps/2) of OpenAcc/md_integrator.c): 2 n_g + 1
// plaquette+rectangle gauge forces (computeGaugeForceQuda) and 2 n_g link updates (updateGaugeFieldQuda)
// on QUDA's resident thin links and momentum, with device-to-device transfers only at entry and exit.
// Enabled by InverterTricks QudaGaugeMD 1 (needs UseQuda 1; no PAR_TEMP).

#ifdef USE_QUDA
#include <stddef.h>
#include "../OpenAcc/struct_c_def.h"

typedef struct osp_quda_gauge_times_t {
	int ncalls, nforces, nupdates;
	double pack_load;   // thin-link pack + loadGaugeQuda
	double mom_in;      // H -> P conversion + momentum to QUDA
	double forces;      // computeGaugeForceQuda
	double updates;     // updateGaugeFieldQuda
	double conf_out;    // links back to OSP (+ reunitarisation, halo exchange)
	double mom_out;     // P -> H
	double total;
} osp_quda_gauge_times;
extern osp_quda_gauge_times osp_quda_gauge_prof;

void osp_quda_gauge_init(void);       // after osp_quda_init
void osp_quda_gauge_finalize(void);   // before osp_quda_finalize
// G(eps/2) with the deltas of OpenAcc/md_parameters.c; same contract as multistep_2MN_gauge:
// tconf_acc (thin links, device) and tmomenta (device) are updated in place, halos refreshed.
void osp_quda_gauge_md(su3_soa * tconf_acc, thmat_soa * tmomenta);
// call-site hook for OpenAcc/md_integrator.c, which is also the template of the generated single-precision
// sp_md_integrator.c: the size check aborts if the single-precision MD ever reached it (the input parser
// forbids SinglePrecMD with QudaGaugeMD)
void osp_quda_gauge_md_checked(void * tconf_acc, void * tmomenta, size_t conf_size, size_t mom_size);
#define OSP_QUDA_GAUGE_MD_HOOK(conf, mom) \
	osp_quda_gauge_md_checked((void *) (conf), (void *) (mom), sizeof(*(conf)), sizeof(*(mom)))
// pieces, for tests: F = TA(U S) of OSP's gauge action on QUDA into a tamat_soa (device)
void osp_quda_gauge_force(const su3_soa * u, tamat_soa * ipdot);
void osp_quda_gauge_print_times(const char * label);
void osp_quda_gauge_reset_times(void);
#endif
#endif
