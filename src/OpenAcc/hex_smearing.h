#ifndef HEX_SMEARING_H
#define HEX_SMEARING_H

#include "./struct_c_def.h"
#include "../Include/common_defines.h"

// if using GCC, there are some problems with __restrict.
#ifdef __GNUC__
#define __restrict
#endif

// HEX smearing: hypercubically nested stout (EXP) smearing, see
// S. Capitani, S. Durr, C. Hoelbling, JHEP 0611 (2006) 028, hep-lat/0607006, App. A.
//
// One HEX step is made of three nested stout sub-levels. All of them
// exponentiate the THIN link U_mu(x), only the staples change:
//
//  level 1: Vbar_{mu;nu rho}(x) = exp(iQ[HexRho1, staples of U    along +-sigma, sigma != mu,nu,rho]) U_mu(x)
//  level 2: Vtil_{mu;nu}(x)     = exp(iQ[HexRho2, staples of Vbar along +-sigma, sigma != mu,nu    ]) U_mu(x)
//           with staple Vbar_{sigma;mu nu}(x) Vbar_{mu;nu sigma}(x+sigma) Vbar_{sigma;mu nu}(x+mu)^dag
//  level 3: V_mu(x)             = exp(iQ[HexRho3, staples of Vtil along +-nu,    nu != mu       ]) U_mu(x)
//           with staple Vtil_{nu;mu}(x) Vtil_{mu;nu}(x+nu) Vtil_{nu;mu}(x+mu)^dag
//
// HexRho{1,2,3} are per-staple stout weights in the Morningstar-Peardon
// convention (the same as StoutRho), so HexRho1 = HexRho2 = 0 turns a HEX step
// into a stout step with rho = HexRho3. Level 3 (HexRho3) is the outermost one.
//
// Smeared configurations are stored exactly as for stout smearing:
// tsmeared_conf_acc_arr[8*istep] is the conf after istep+1 HEX steps, and the
// number of steps is act_params.stout_steps.
//
// Only double precision is implemented.

// Smears the configuration used by the fermion matrix, with either stout or
// HEX smearing according to act_params.hex_smearing.
// Replaces stout_wrapper(tconf_acc, tsmeared_conf_acc_arr, 0).
void fermion_smearing_wrapper(__restrict const su3_soa * const tconf_acc,
                              __restrict su3_soa * tsmeared_conf_acc_arr);

void hex_wrapper(__restrict const su3_soa * const tconf_acc,
                 __restrict su3_soa * thex_conf_acc_arr);

// Single HEX step, uout = HEX(u). The output borders are NOT communicated.
void hex_smear_step(__restrict const su3_soa * const u,
                    __restrict su3_soa * const uout);

// Chain rule through all the HEX steps.
// In input Sigma is Sigma' = dS/dV, V being the last HEX smeared conf in
// thex_conf_acc_arr (as filled by hex_wrapper(tconf_acc,...));
// in output it is Sigma = dS/dU, U being tconf_acc (the thin conf),
// with the same conventions as compute_sigma_from_sigma_prime_backinto_sigma_prime().
void hex_sigma_prime_to_sigma(__restrict const su3_soa * const tconf_acc,
                              __restrict const su3_soa * const thex_conf_acc_arr,
                              __restrict su3_soa * const Sigma,
                              __restrict su3_soa * const TMP); // parking variable [8]

// Chain rule through a single HEX step uout = HEX(u):
// Sigma: in input dS/duout, in output dS/du.
void hex_sigma_prime_to_sigma_step(__restrict const su3_soa * const u,
                                   __restrict su3_soa * const Sigma,
                                   __restrict su3_soa * const TMP); // parking variable [8]

void hex_mem_free();

#endif
