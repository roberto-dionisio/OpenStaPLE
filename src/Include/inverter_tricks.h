#ifndef INVERTER_TRICKS_H_
#define INVERTER_TRICKS_H_

typedef struct inv_tricks_t{

	int singlePInvAccelMultiInv;
	int useMixedPrecision;
	double mixedPrecisionDelta;
	int restartingEvery;

	// QUDA solver (Phase 2), see docs/QUDA_SOLVER.md. Read in every build; useQuda = 1
	// requires a build configured --with-quda.
	int useQuda;             // 0: OpenACC multishift CG (default), 1: QUDA invertMultiShiftQuda
	int qudaSloppyPrecision; // 0 double, 1 single, 2 half (sloppy precision of the QUDA CG-M)
	double qudaReliableDelta;// reliable update delta for mixed precision
	int qudaVerbosity;       // 0 silent, 1 summarize, 2 verbose, 3 debug
	int qudaDeviceSpinors;   // 1 (default): spinors handed to QUDA as device pointers (no host staging)
	int qudaDeviceGauge;     // 1 (default): phased links handed to loadGaugeQuda as device pointers
	int qudaResidualCheck;   // 1: recompute every shift's residual with OSP's operator after the solve
	int qudaFermionForce;    // 1: fermion-force outer products from QUDA's resident solutions (Phase 4.1, WIP)
	int qudaGaugeMD;         // 1: gauge MD (forces, link and momentum updates of G(eps/2)) on QUDA

} inv_tricks;

extern inv_tricks inverter_tricks;


#endif
