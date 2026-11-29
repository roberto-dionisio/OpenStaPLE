#ifndef HEX_SMEARING_C
#define HEX_SMEARING_C

// HEX smearing and its force (chain rule), see hex_smearing.h for the definitions.
//
// Notation used in this file:
// - all the fields are "conf-like" arrays of su3_soa, the link of direction mu
//   on sites of parity p is F[2*mu+p];
// - decorated links of level 1 and 2 are stored in arrays of 3 conf-like
//   arrays, F[8*k+2*mu+p], with k = hex_kidx(mu,nu) the position of the
//   decorating direction nu among the 3 directions != mu:
//     hex_w1[8*k+2*mu+p] = Vbar_mu with staples along sigma = hex_perp(mu,k)
//                          (i.e. Vbar_{mu;nu rho} with {nu,rho,sigma,mu} all different)
//     hex_w2[8*k+2*mu+p] = Vtil_{mu;nu}, nu = hex_perp(mu,k) (staples along the other 2)
// - staples S are in the same convention as calc_loc_staples_nnptrick_all(),
//   i.e. S = C^dag/rho in the Morningstar-Peardon notation (U*S is a closed loop),
//   and Q_A = rho * TA(U*S), exp(iQ) = exp(-Q_A), as in stouting.c;
// - Sigma (dS/dlink) has the same convention as compute_sigma(); for every
//   exponentiated link the chain rule gives (Morningstar-Peardon, eq. 75)
//     Sigma_thin += Sigma' exp(iQ) + i C^dag Lambda
//   and Lambda enters the derivative w.r.t. the links in the staples through
//     X = -i rho U^dag Lambda,
//   which is stored in place of Sigma'. The dS/dlink of the previous level
//   is then gathered from the X fields of the next one.

#include "../Include/common_defines.h"
#include "../Include/memory_wrapper.h"
#include "../Mpi/multidev.h"
#include "./action.h"
#include "./alloc_vars.h"
#include "./cayley_hamilton.h"
#include "./geometry.h"
#include "./hex_smearing.h"
#include "./single_types.h"
#include "./stouting.h"
#include "./struct_c_def.h"
#include "./su3_measurements.h"
#include "./su3_utilities.h"

#ifdef MULTIDEVICE
#include "../Mpi/communications.h"
#endif

#include <stdio.h>
#include <stdlib.h>

extern int verbosity_lv;

#define HEX_ALIGN 128

// work space, allocated on first use
static su3_soa   * hex_w1;   // [24] level 1 links; in the force: dS/dVbar (see below)
static su3_soa   * hex_w2;   // [24] level 2 links; in the force, after level 3 is
                             //      done, reused for dS/dVbar and then X1
static su3_soa   * hex_sig2; // [24] dS/dVtil, then X2
static su3_soa   * hex_thin; // [8]  dS/dU accumulator
static tamat_soa * hex_qa1;  // [24]
static tamat_soa * hex_qa2;  // [24]
static tamat_soa * hex_qa3;  // [8]
static int hex_allocated = 0;

static void hex_mem_alloc()
{
	if(hex_allocated) return;

	int allocation_check = 0;
	allocation_check += POSIX_MEMALIGN_WRAPPER((void **)&hex_w1,   HEX_ALIGN, 24*sizeof(su3_soa));
	allocation_check += POSIX_MEMALIGN_WRAPPER((void **)&hex_w2,   HEX_ALIGN, 24*sizeof(su3_soa));
	allocation_check += POSIX_MEMALIGN_WRAPPER((void **)&hex_sig2, HEX_ALIGN, 24*sizeof(su3_soa));
	allocation_check += POSIX_MEMALIGN_WRAPPER((void **)&hex_thin, HEX_ALIGN,  8*sizeof(su3_soa));
	allocation_check += POSIX_MEMALIGN_WRAPPER((void **)&hex_qa1,  HEX_ALIGN, 24*sizeof(tamat_soa));
	allocation_check += POSIX_MEMALIGN_WRAPPER((void **)&hex_qa2,  HEX_ALIGN, 24*sizeof(tamat_soa));
	allocation_check += POSIX_MEMALIGN_WRAPPER((void **)&hex_qa3,  HEX_ALIGN,  8*sizeof(tamat_soa));
	if(allocation_check != 0){
		printf("MPI%02d: Error in the allocation of the HEX smearing work space.\n",
					 devinfo.myrank);
		exit(1);
	}
	#pragma acc enter data create(hex_w1[0:24])
	#pragma acc enter data create(hex_w2[0:24])
	#pragma acc enter data create(hex_sig2[0:24])
	#pragma acc enter data create(hex_thin[0:8])
	#pragma acc enter data create(hex_qa1[0:24])
	#pragma acc enter data create(hex_qa2[0:24])
	#pragma acc enter data create(hex_qa3[0:8])

	hex_allocated = 1;
	if(verbosity_lv > 0)
		MPI_PRINTF1("HEX smearing work space allocated: %.2f MB per rank\n",
								(double)(80*sizeof(su3_soa) + 56*sizeof(tamat_soa))/(1024.0*1024.0));
}

void hex_mem_free()
{
	if(!hex_allocated) return;
	#pragma acc exit data delete(hex_w1)
	#pragma acc exit data delete(hex_w2)
	#pragma acc exit data delete(hex_sig2)
	#pragma acc exit data delete(hex_thin)
	#pragma acc exit data delete(hex_qa1)
	#pragma acc exit data delete(hex_qa2)
	#pragma acc exit data delete(hex_qa3)
	free_wrapper(hex_w1);
	free_wrapper(hex_w2);
	free_wrapper(hex_sig2);
	free_wrapper(hex_thin);
	free_wrapper(hex_qa1);
	free_wrapper(hex_qa2);
	free_wrapper(hex_qa3);
	hex_allocated = 0;
}


// ------------------------------------------------------------------------
// single site utilities
// ------------------------------------------------------------------------

// position of nu among the 3 directions different from mu
#pragma acc routine seq
static inline int hex_kidx(const int mu, const int nu){ return (nu < mu) ? nu : nu-1; }

// k-th direction different from mu (inverse of hex_kidx)
#pragma acc routine seq
static inline int hex_perp(const int mu, const int k){ return (k < mu) ? k : k+1; }

#pragma acc routine seq
static inline void hex_load_su3(__restrict const su3_soa * const f, const int idx,
																single_su3 * const m)
{
	single_su3_from_su3_soa(f,idx,m);
	rebuild3row(m);
}

#pragma acc routine seq
static inline d_complex hex_el(const single_su3 * const m, const int dag,
															 const int r, const int c)
{
	return dag ? conj(m->comp[c][r]) : m->comp[r][c];
}

// out = op(a) * op(b), op(x) = x or x^dag (full 3x3, a and b must have the 3rd row)
#pragma acc routine seq
static inline void hex_prod(single_su3 * const out,
														const single_su3 * const a, const int dag_a,
														const single_su3 * const b, const int dag_b)
{
	for(int r=0;r<3;r++)
		for(int c=0;c<3;c++){
			d_complex sum = 0.0;
			for(int d=0;d<3;d++) sum += hex_el(a,dag_a,r,d) * hex_el(b,dag_b,d,c);
			out->comp[r][c] = sum;
		}
}

// out += op(a) * op(b)
#pragma acc routine seq
static inline void hex_prod_addto(single_su3 * const out,
																	const single_su3 * const a, const int dag_a,
																	const single_su3 * const b, const int dag_b)
{
	for(int r=0;r<3;r++)
		for(int c=0;c<3;c++){
			d_complex sum = 0.0;
			for(int d=0;d<3;d++) sum += hex_el(a,dag_a,r,d) * hex_el(b,dag_b,d,c);
			out->comp[r][c] += sum;
		}
}

// S += A_s(x+mu) B_mu(x+s)^dag A_s(x)^dag + A_s(x+mu-s)^dag B_mu(x-s)^dag A_s(x-s)
// A: links in the staple sides (direction s), B: link in the middle (direction mu)
#pragma acc routine seq
static inline void hex_staples_addto(single_su3 * const S,
																		 __restrict const su3_soa * const A,
																		 __restrict const su3_soa * const B,
																		 const int mu, const int s, const int p,
																		 const int i_x, const int i_xpmu, const int i_xps,
																		 const int i_xms, const int i_xpmums)
{
	single_su3 a, b, c, t;
	const int np = (1-p);

	hex_load_su3(&A[2*s+np], i_xpmu, &a);
	hex_load_su3(&B[2*mu+np], i_xps, &b);
	hex_load_su3(&A[2*s+p], i_x, &c);
	hex_prod(&t, &a, 0, &b, 1);
	hex_prod_addto(S, &t, 0, &c, 1);

	hex_load_su3(&A[2*s+p], i_xpmums, &a);
	hex_load_su3(&B[2*mu+np], i_xms, &b);
	hex_load_su3(&A[2*s+np], i_xms, &c);
	hex_prod(&t, &a, 1, &b, 1);
	hex_prod_addto(S, &t, 0, &c, 0);
}

// W = exp(-QA) U, QA = rho * TA(U S); QA is stored for the force.
#pragma acc routine seq
static inline void hex_exp_link(__restrict const su3_soa * const U, const int idx,
																const single_su3 * const S, const double rho,
																__restrict tamat_soa * const QA,
																__restrict su3_soa * const W)
{
	single_su3 u, m, e, w;
	single_tamat qa;

	hex_load_su3(U,idx,&u);
	hex_prod(&m, &u, 0, S, 0);
	gl3_to_tamat(&m,&qa);
	qa.c01 *= rho; qa.c02 *= rho; qa.c12 *= rho;
	qa.ic00 *= rho; qa.ic11 *= rho;
	single_tamat_into_tamat_soa(QA,idx,&qa);

	CH_exponential_antihermitian_nissalike(&e,&qa); // exp(-QA) = exp(iQ)
	rebuild3row(&e);
	hex_prod(&w, &e, 0, &u, 0);
	single_su3_into_su3_soa(W,idx,&w);
}

// Chain rule for W = exp(-QA) U, given Lambda (from compute_lambda()):
//   thin += Sigma' exp(iQ) + i rho S Lambda
//   SigX <- X = -i rho U^dag Lambda    (in input SigX is Sigma' = dS/dW)
#pragma acc routine seq
static inline void hex_exp_link_backward(__restrict const su3_soa * const U, const int idx,
																				 const single_su3 * const S, const double rho,
																				 __restrict const tamat_soa * const QA,
																				 __restrict const thmat_soa * const L,
																				 __restrict su3_soa * const SigX,
																				 __restrict su3_soa * const thin)
{
	single_su3 u, sp, e, lam, t, acc;
	single_tamat qa;
	single_thmat lth;

	hex_load_su3(U,idx,&u);
	single_gl3_from_su3_soa(SigX,idx,&sp);
	single_tamat_from_tamat_soa(QA,idx,&qa);
	CH_exponential_antihermitian_nissalike(&e,&qa);
	rebuild3row(&e);
	hex_prod(&acc, &sp, 0, &e, 0);

	single_thmat_from_thmat_soa(L,idx,&lth);
	thmat_to_su3(&lam,&lth);
	hex_prod(&t, S, 0, &lam, 0);
	for(int r=0;r<3;r++)
		for(int c=0;c<3;c++)
			acc.comp[r][c] += (rho*I) * t.comp[r][c];
	single_gl3_addinto_su3_soa(thin,idx,&acc);

	hex_prod(&t, &u, 1, &lam, 0);
	for(int r=0;r<3;r++)
		for(int c=0;c<3;c++)
			t.comp[r][c] *= (-rho*I);
	single_gl3_into_su3_soa(SigX,idx,&t);
}

// Contribution to dS/dA_s(y) of the two staples (along +-s) of the link mu,
// where A_s(y) is a SIDE link. B are the middle links (direction mu), X are
// the X fields of the exponentiated links mu.
//   B_mu(y+s) A_s(y+mu)^dag X_mu(y)         + X_mu(y+s)^dag A_s(y+mu)^dag B_mu(y)^dag
// + B_mu(y-mu+s)^dag A_s(y-mu)^dag X_mu(y-mu)^dag + X_mu(y-mu+s) A_s(y-mu)^dag B_mu(y-mu)
#pragma acc routine seq
static inline void hex_side_addto(single_su3 * const OUT,
																	__restrict const su3_soa * const A,
																	__restrict const su3_soa * const B,
																	__restrict const su3_soa * const X,
																	const int mu, const int s, const int p,
																	const int i_y, const int i_yps, const int i_ypmu,
																	const int i_ymmu, const int i_ymmups)
{
	single_su3 a, b, x, t;
	const int np = (1-p);

	hex_load_su3(&A[2*s+np], i_ypmu, &a);
	hex_load_su3(&B[2*mu+np], i_yps, &b);
	single_gl3_from_su3_soa(&X[2*mu+p], i_y, &x);
	hex_prod(&t, &b, 0, &a, 1);
	hex_prod_addto(OUT, &t, 0, &x, 0);

	single_gl3_from_su3_soa(&X[2*mu+np], i_yps, &x);
	hex_load_su3(&B[2*mu+p], i_y, &b);
	hex_prod(&t, &x, 1, &a, 1);
	hex_prod_addto(OUT, &t, 0, &b, 1);

	hex_load_su3(&A[2*s+np], i_ymmu, &a);
	hex_load_su3(&B[2*mu+p], i_ymmups, &b);
	single_gl3_from_su3_soa(&X[2*mu+np], i_ymmu, &x);
	hex_prod(&t, &b, 1, &a, 1);
	hex_prod_addto(OUT, &t, 0, &x, 1);

	single_gl3_from_su3_soa(&X[2*mu+p], i_ymmups, &x);
	hex_load_su3(&B[2*mu+np], i_ymmu, &b);
	hex_prod(&t, &x, 0, &a, 1);
	hex_prod_addto(OUT, &t, 0, &b, 0);
}

// Contribution to dS/dB_mu(y) of the two staples (along +-s) in which
// B_mu(y) is the MIDDLE link. A are the side links (direction s), X are the
// X fields of the exponentiated links mu at y-s and y+s.
//   A_s(y-s+mu)^dag X_mu(y-s) A_s(y-s) + A_s(y+mu) X_mu(y+s) A_s(y)^dag
#pragma acc routine seq
static inline void hex_center_addto(single_su3 * const OUT,
																		__restrict const su3_soa * const A,
																		__restrict const su3_soa * const X,
																		const int mu, const int s, const int p,
																		const int i_y, const int i_ypmu, const int i_yps,
																		const int i_yms, const int i_ymspmu)
{
	single_su3 a, x, c, t;
	const int np = (1-p);

	hex_load_su3(&A[2*s+p], i_ymspmu, &a);
	single_gl3_from_su3_soa(&X[2*mu+np], i_yms, &x);
	hex_load_su3(&A[2*s+np], i_yms, &c);
	hex_prod(&t, &a, 1, &x, 0);
	hex_prod_addto(OUT, &t, 0, &c, 0);

	hex_load_su3(&A[2*s+np], i_ypmu, &a);
	single_gl3_from_su3_soa(&X[2*mu+np], i_yps, &x);
	hex_load_su3(&A[2*s+p], i_y, &c);
	hex_prod(&t, &a, 0, &x, 0);
	hex_prod_addto(OUT, &t, 0, &c, 1);
}


// ------------------------------------------------------------------------
// forward kernels
// ------------------------------------------------------------------------

// level 1: hex_w1 from the thin links
static void hex_level1_forward(__restrict const su3_soa * const U,
															 __restrict su3_soa * const W1,
															 __restrict tamat_soa * const QA1,
															 const double rho)
{
	#pragma acc kernels present(U) present(W1) present(QA1) present(nnp_openacc) present(nnm_openacc)
	#pragma acc loop independent gang(STAPGANG3)
	for(int d3=D3_HALO; d3<nd3-D3_HALO; d3++){
		#pragma acc loop independent tile(STAPTILE0,STAPTILE1,STAPTILE2)
		for(int d2=0; d2<nd2; d2++){
			for(int d1=0; d1<nd1; d1++){
				for(int d0=0; d0<nd0; d0++){
					const int idxh = snum_acc(d0,d1,d2,d3);
					const int p = (d0+d1+d2+d3) % 2;
					#pragma acc loop seq
					for(int mu=0; mu<4; mu++){
						const int i_xpmu = nnp_openacc[idxh][mu][p];
						#pragma acc loop seq
						for(int k=0; k<3; k++){
							const int s = hex_perp(mu,k);
							const int i_xps = nnp_openacc[idxh][s][p];
							const int i_xms = nnm_openacc[idxh][s][p];
							const int i_xpmums = nnm_openacc[i_xpmu][s][(1-p)];
							single_su3 S;
							set_to_zero_single_su3(&S);
							hex_staples_addto(&S, U, U, mu, s, p, idxh, i_xpmu, i_xps, i_xms, i_xpmums);
							hex_exp_link(&U[2*mu+p], idxh, &S, rho, &QA1[8*k+2*mu+p], &W1[8*k+2*mu+p]);
						}
					}
				}
			}
		}
	}
}

// level 2: hex_w2 from hex_w1
static void hex_level2_forward(__restrict const su3_soa * const U,
															 __restrict const su3_soa * const W1,
															 __restrict su3_soa * const W2,
															 __restrict tamat_soa * const QA2,
															 const double rho)
{
	#pragma acc kernels present(U) present(W1) present(W2) present(QA2) present(nnp_openacc) present(nnm_openacc)
	#pragma acc loop independent gang(STAPGANG3)
	for(int d3=D3_HALO; d3<nd3-D3_HALO; d3++){
		#pragma acc loop independent tile(STAPTILE0,STAPTILE1,STAPTILE2)
		for(int d2=0; d2<nd2; d2++){
			for(int d1=0; d1<nd1; d1++){
				for(int d0=0; d0<nd0; d0++){
					const int idxh = snum_acc(d0,d1,d2,d3);
					const int p = (d0+d1+d2+d3) % 2;
					#pragma acc loop seq
					for(int mu=0; mu<4; mu++){
						const int i_xpmu = nnp_openacc[idxh][mu][p];
						#pragma acc loop seq
						for(int k=0; k<3; k++){
							const int nu = hex_perp(mu,k);
							single_su3 S;
							set_to_zero_single_su3(&S);
							#pragma acc loop seq
							for(int s=0; s<4; s++){
								if(s == mu || s == nu) continue;
								const int eta = 6 - mu - nu - s;
								const int i_xps = nnp_openacc[idxh][s][p];
								const int i_xms = nnm_openacc[idxh][s][p];
								const int i_xpmums = nnm_openacc[i_xpmu][s][(1-p)];
								// Vbar_{s;mu nu}(x) Vbar_{mu;nu s}(x+s) Vbar_{s;mu nu}(x+mu)^dag
								hex_staples_addto(&S, &W1[8*hex_kidx(s,eta)], &W1[8*hex_kidx(mu,eta)],
																	mu, s, p, idxh, i_xpmu, i_xps, i_xms, i_xpmums);
							}
							hex_exp_link(&U[2*mu+p], idxh, &S, rho, &QA2[8*k+2*mu+p], &W2[8*k+2*mu+p]);
						}
					}
				}
			}
		}
	}
}

// level 3: final HEX links from hex_w2
static void hex_level3_forward(__restrict const su3_soa * const U,
															 __restrict const su3_soa * const W2,
															 __restrict su3_soa * const V,
															 __restrict tamat_soa * const QA3,
															 const double rho)
{
	#pragma acc kernels present(U) present(W2) present(V) present(QA3) present(nnp_openacc) present(nnm_openacc)
	#pragma acc loop independent gang(STAPGANG3)
	for(int d3=D3_HALO; d3<nd3-D3_HALO; d3++){
		#pragma acc loop independent tile(STAPTILE0,STAPTILE1,STAPTILE2)
		for(int d2=0; d2<nd2; d2++){
			for(int d1=0; d1<nd1; d1++){
				for(int d0=0; d0<nd0; d0++){
					const int idxh = snum_acc(d0,d1,d2,d3);
					const int p = (d0+d1+d2+d3) % 2;
					#pragma acc loop seq
					for(int mu=0; mu<4; mu++){
						const int i_xpmu = nnp_openacc[idxh][mu][p];
						single_su3 S;
						set_to_zero_single_su3(&S);
						#pragma acc loop seq
						for(int k=0; k<3; k++){
							const int nu = hex_perp(mu,k);
							const int i_xpnu = nnp_openacc[idxh][nu][p];
							const int i_xmnu = nnm_openacc[idxh][nu][p];
							const int i_xpmumnu = nnm_openacc[i_xpmu][nu][(1-p)];
							// Vtil_{nu;mu}(x) Vtil_{mu;nu}(x+nu) Vtil_{nu;mu}(x+mu)^dag
							hex_staples_addto(&S, &W2[8*hex_kidx(nu,mu)], &W2[8*k],
																mu, nu, p, idxh, i_xpmu, i_xpnu, i_xmnu, i_xpmumnu);
						}
						hex_exp_link(&U[2*mu+p], idxh, &S, rho, &QA3[2*mu+p], &V[2*mu+p]);
					}
				}
			}
		}
	}
}


// ------------------------------------------------------------------------
// backward kernels, part 1: contributions of each exponentiated link
// (decoration k for levels 1 and 2) to dS/dU, and X fields
// ------------------------------------------------------------------------

static void hex_level1_backward_links(const int k,
																			__restrict const su3_soa * const U,
																			__restrict const thmat_soa * const L, // [8]
																			__restrict su3_soa * const SigX1,     // [24]
																			__restrict const tamat_soa * const QA1, // [24]
																			__restrict su3_soa * const thin,      // [8]
																			const double rho)
{
	#pragma acc kernels present(U) present(L) present(SigX1) present(QA1) present(thin) present(nnp_openacc) present(nnm_openacc)
	#pragma acc loop independent gang(SIGMAGANG3)
	for(int d3=D3_HALO; d3<nd3-D3_HALO; d3++){
		#pragma acc loop independent tile(SIGMATILE0,SIGMATILE1,SIGMATILE2)
		for(int d2=0; d2<nd2; d2++){
			for(int d1=0; d1<nd1; d1++){
				for(int d0=0; d0<nd0; d0++){
					const int idxh = snum_acc(d0,d1,d2,d3);
					const int p = (d0+d1+d2+d3) % 2;
					#pragma acc loop seq
					for(int mu=0; mu<4; mu++){
						const int s = hex_perp(mu,k);
						const int i_xpmu = nnp_openacc[idxh][mu][p];
						const int i_xps = nnp_openacc[idxh][s][p];
						const int i_xms = nnm_openacc[idxh][s][p];
						const int i_xpmums = nnm_openacc[i_xpmu][s][(1-p)];
						single_su3 S;
						set_to_zero_single_su3(&S);
						hex_staples_addto(&S, U, U, mu, s, p, idxh, i_xpmu, i_xps, i_xms, i_xpmums);
						hex_exp_link_backward(&U[2*mu+p], idxh, &S, rho, &QA1[8*k+2*mu+p],
																	&L[2*mu+p], &SigX1[8*k+2*mu+p], &thin[2*mu+p]);
					}
				}
			}
		}
	}
}

static void hex_level2_backward_links(const int k,
																			__restrict const su3_soa * const U,
																			__restrict const su3_soa * const W1,    // [24]
																			__restrict const thmat_soa * const L,   // [8]
																			__restrict su3_soa * const SigX2,       // [24]
																			__restrict const tamat_soa * const QA2, // [24]
																			__restrict su3_soa * const thin,        // [8]
																			const double rho)
{
	#pragma acc kernels present(U) present(W1) present(L) present(SigX2) present(QA2) present(thin) present(nnp_openacc) present(nnm_openacc)
	#pragma acc loop independent gang(SIGMAGANG3)
	for(int d3=D3_HALO; d3<nd3-D3_HALO; d3++){
		#pragma acc loop independent tile(SIGMATILE0,SIGMATILE1,SIGMATILE2)
		for(int d2=0; d2<nd2; d2++){
			for(int d1=0; d1<nd1; d1++){
				for(int d0=0; d0<nd0; d0++){
					const int idxh = snum_acc(d0,d1,d2,d3);
					const int p = (d0+d1+d2+d3) % 2;
					#pragma acc loop seq
					for(int mu=0; mu<4; mu++){
						const int nu = hex_perp(mu,k);
						const int i_xpmu = nnp_openacc[idxh][mu][p];
						single_su3 S;
						set_to_zero_single_su3(&S);
						#pragma acc loop seq
						for(int s=0; s<4; s++){
							if(s == mu || s == nu) continue;
							const int eta = 6 - mu - nu - s;
							const int i_xps = nnp_openacc[idxh][s][p];
							const int i_xms = nnm_openacc[idxh][s][p];
							const int i_xpmums = nnm_openacc[i_xpmu][s][(1-p)];
							hex_staples_addto(&S, &W1[8*hex_kidx(s,eta)], &W1[8*hex_kidx(mu,eta)],
																mu, s, p, idxh, i_xpmu, i_xps, i_xms, i_xpmums);
						}
						hex_exp_link_backward(&U[2*mu+p], idxh, &S, rho, &QA2[8*k+2*mu+p],
																	&L[2*mu+p], &SigX2[8*k+2*mu+p], &thin[2*mu+p]);
					}
				}
			}
		}
	}
}

static void hex_level3_backward_links(__restrict const su3_soa * const U,
																			__restrict const su3_soa * const W2,    // [24]
																			__restrict const thmat_soa * const L,   // [8]
																			__restrict su3_soa * const SigX3,       // [8]
																			__restrict const tamat_soa * const QA3, // [8]
																			__restrict su3_soa * const thin,        // [8]
																			const double rho)
{
	#pragma acc kernels present(U) present(W2) present(L) present(SigX3) present(QA3) present(thin) present(nnp_openacc) present(nnm_openacc)
	#pragma acc loop independent gang(SIGMAGANG3)
	for(int d3=D3_HALO; d3<nd3-D3_HALO; d3++){
		#pragma acc loop independent tile(SIGMATILE0,SIGMATILE1,SIGMATILE2)
		for(int d2=0; d2<nd2; d2++){
			for(int d1=0; d1<nd1; d1++){
				for(int d0=0; d0<nd0; d0++){
					const int idxh = snum_acc(d0,d1,d2,d3);
					const int p = (d0+d1+d2+d3) % 2;
					#pragma acc loop seq
					for(int mu=0; mu<4; mu++){
						const int i_xpmu = nnp_openacc[idxh][mu][p];
						single_su3 S;
						set_to_zero_single_su3(&S);
						#pragma acc loop seq
						for(int k=0; k<3; k++){
							const int nu = hex_perp(mu,k);
							const int i_xpnu = nnp_openacc[idxh][nu][p];
							const int i_xmnu = nnm_openacc[idxh][nu][p];
							const int i_xpmumnu = nnm_openacc[i_xpmu][nu][(1-p)];
							hex_staples_addto(&S, &W2[8*hex_kidx(nu,mu)], &W2[8*k],
																mu, nu, p, idxh, i_xpmu, i_xpnu, i_xmnu, i_xpmumnu);
						}
						hex_exp_link_backward(&U[2*mu+p], idxh, &S, rho, &QA3[2*mu+p],
																	&L[2*mu+p], &SigX3[2*mu+p], &thin[2*mu+p]);
					}
				}
			}
		}
	}
}


// ------------------------------------------------------------------------
// backward kernels, part 2: dS/dlink for the links of the previous level,
// gathered from the X fields of the staples they belong to
// ------------------------------------------------------------------------

// dS/dVtil_{a;b}(y) <- X3, the staples of V_a (Vtil_{a;b} in the middle)
//                      and of V_b (Vtil_{a;b} on the sides)
static void hex_level3_gather(__restrict const su3_soa * const W2,  // [24]
															__restrict const su3_soa * const X3,  // [8]
															__restrict su3_soa * const Sig2)      // [24] output
{
	#pragma acc kernels present(W2) present(X3) present(Sig2) present(nnp_openacc) present(nnm_openacc)
	#pragma acc loop independent gang(SIGMAGANG3)
	for(int d3=D3_HALO; d3<nd3-D3_HALO; d3++){
		#pragma acc loop independent tile(SIGMATILE0,SIGMATILE1,SIGMATILE2)
		for(int d2=0; d2<nd2; d2++){
			for(int d1=0; d1<nd1; d1++){
				for(int d0=0; d0<nd0; d0++){
					const int idxh = snum_acc(d0,d1,d2,d3);
					const int p = (d0+d1+d2+d3) % 2;
					#pragma acc loop seq
					for(int al=0; al<4; al++){
						#pragma acc loop seq
						for(int k=0; k<3; k++){
							const int be = hex_perp(al,k);
							const int i_ypal = nnp_openacc[idxh][al][p];
							const int i_ypbe = nnp_openacc[idxh][be][p];
							const int i_ymbe = nnm_openacc[idxh][be][p];
							const int i_ymbepal = nnp_openacc[i_ymbe][al][(1-p)];
							single_su3 OUT;
							set_to_zero_single_su3(&OUT);
							// middle link of the staples of V_al along be
							hex_center_addto(&OUT, &W2[8*hex_kidx(be,al)], X3, al, be, p,
															 idxh, i_ypal, i_ypbe, i_ymbe, i_ymbepal);
							// side link of the staples of V_be along al
							hex_side_addto(&OUT, &W2[8*k], &W2[8*hex_kidx(be,al)], X3, be, al, p,
														 idxh, i_ypal, i_ypbe, i_ymbe, i_ymbepal);
							single_gl3_into_su3_soa(&Sig2[8*k+2*al+p], idxh, &OUT);
						}
					}
				}
			}
		}
	}
}

// dS/dVbar_{a;[e]}(y) (e = staple direction) <- X2, the staples of Vtil_{a;n}
// along s, {n,s} = complement of {a,e} (Vbar in the middle), and the staples
// of Vtil_{m;n} along a, {m,n} = complement of {a,e} (Vbar on the sides)
static void hex_level2_gather(__restrict const su3_soa * const W1,  // [24]
															__restrict const su3_soa * const X2,  // [24]
															__restrict su3_soa * const Sig1)      // [24] output
{
	#pragma acc kernels present(W1) present(X2) present(Sig1) present(nnp_openacc) present(nnm_openacc)
	#pragma acc loop independent gang(SIGMAGANG3)
	for(int d3=D3_HALO; d3<nd3-D3_HALO; d3++){
		#pragma acc loop independent tile(SIGMATILE0,SIGMATILE1,SIGMATILE2)
		for(int d2=0; d2<nd2; d2++){
			for(int d1=0; d1<nd1; d1++){
				for(int d0=0; d0<nd0; d0++){
					const int idxh = snum_acc(d0,d1,d2,d3);
					const int p = (d0+d1+d2+d3) % 2;
					#pragma acc loop seq
					for(int al=0; al<4; al++){
						const int i_ypal = nnp_openacc[idxh][al][p];
						#pragma acc loop seq
						for(int k=0; k<3; k++){
							const int et = hex_perp(al,k);
							single_su3 OUT;
							set_to_zero_single_su3(&OUT);
							#pragma acc loop seq
							for(int m=0; m<4; m++){
								if(m == al || m == et) continue;
								const int n = 6 - al - et - m;
								// m plays the role of the staple direction
								const int i_ypm = nnp_openacc[idxh][m][p];
								const int i_ymm = nnm_openacc[idxh][m][p];
								const int i_ymmpal = nnp_openacc[i_ymm][al][(1-p)];
								// middle link of the staples of Vtil_{al;n} along m
								hex_center_addto(&OUT, &W1[8*hex_kidx(m,et)], &X2[8*hex_kidx(al,n)], al, m, p,
																 idxh, i_ypal, i_ypm, i_ymm, i_ymmpal);
								// side link of the staples of Vtil_{m;n} along al
								hex_side_addto(&OUT, &W1[8*k], &W1[8*hex_kidx(m,et)], &X2[8*hex_kidx(m,n)], m, al, p,
															 idxh, i_ypal, i_ypm, i_ymm, i_ymmpal);
							}
							single_gl3_into_su3_soa(&Sig1[8*k+2*al+p], idxh, &OUT);
						}
					}
				}
			}
		}
	}
}

// dS/dU_a(y) += X1, the staples of Vbar_a along s != a (U_a in the middle)
//               and of Vbar_m along a, m != a (U_a on the sides)
static void hex_level1_gather(__restrict const su3_soa * const U,   // [8]
															__restrict const su3_soa * const X1,  // [24]
															__restrict su3_soa * const thin)      // [8] output, accumulated
{
	#pragma acc kernels present(U) present(X1) present(thin) present(nnp_openacc) present(nnm_openacc)
	#pragma acc loop independent gang(SIGMAGANG3)
	for(int d3=D3_HALO; d3<nd3-D3_HALO; d3++){
		#pragma acc loop independent tile(SIGMATILE0,SIGMATILE1,SIGMATILE2)
		for(int d2=0; d2<nd2; d2++){
			for(int d1=0; d1<nd1; d1++){
				for(int d0=0; d0<nd0; d0++){
					const int idxh = snum_acc(d0,d1,d2,d3);
					const int p = (d0+d1+d2+d3) % 2;
					#pragma acc loop seq
					for(int al=0; al<4; al++){
						const int i_ypal = nnp_openacc[idxh][al][p];
						single_su3 OUT;
						set_to_zero_single_su3(&OUT);
						#pragma acc loop seq
						for(int k=0; k<3; k++){
							const int m = hex_perp(al,k);
							const int i_ypm = nnp_openacc[idxh][m][p];
							const int i_ymm = nnm_openacc[idxh][m][p];
							const int i_ymmpal = nnp_openacc[i_ymm][al][(1-p)];
							// middle link of the staples of Vbar_al along m
							hex_center_addto(&OUT, U, &X1[8*hex_kidx(al,m)], al, m, p,
															 idxh, i_ypal, i_ypm, i_ymm, i_ymmpal);
							// side link of the staples of Vbar_m along al
							hex_side_addto(&OUT, U, U, &X1[8*hex_kidx(m,al)], m, al, p,
														 idxh, i_ypal, i_ypm, i_ymm, i_ymmpal);
						}
						single_gl3_addinto_su3_soa(&thin[2*al+p], idxh, &OUT);
					}
				}
			}
		}
	}
}

// out = in, all 3 rows, everywhere (halos included)
static void hex_copy_gl3(__restrict const su3_soa * const in,
												 __restrict su3_soa * const out)
{
	#pragma acc kernels present(in) present(out)
	#pragma acc loop independent gang(STAPGANG3)
	for(int d3=0; d3<nd3; d3++){
		#pragma acc loop independent tile(STAPTILE0,STAPTILE1,STAPTILE2)
		for(int d2=0; d2<nd2; d2++){
			for(int d1=0; d1<nd1; d1++){
				for(int d0=0; d0<nd0; d0++){
					const int idxh = snum_acc(d0,d1,d2,d3);
					const int p = (d0+d1+d2+d3) % 2;
					#pragma acc loop seq
					for(int mu=0; mu<4; mu++){
						single_su3 m;
						single_gl3_from_su3_soa(&in[2*mu+p], idxh, &m);
						single_gl3_into_su3_soa(&out[2*mu+p], idxh, &m);
					}
				}
			}
		}
	}
}


// ------------------------------------------------------------------------
// drivers
// ------------------------------------------------------------------------

#if NRANKS_D3 > 1
static void hex_communicate_su3_x3(su3_soa * const f){
	for(int k=0; k<3; k++) communicate_su3_borders(&f[8*k],1);
}
static void hex_communicate_gl3_x3(su3_soa * const f){
	for(int k=0; k<3; k++) communicate_gl3_borders(&f[8*k],1);
}
#endif

// levels 1 and 2 of a HEX step, borders included
static void hex_sublevels_12(__restrict const su3_soa * const u)
{
	hex_level1_forward(u, hex_w1, hex_qa1, act_params.hex_rho1);
#if NRANKS_D3 > 1
	hex_communicate_su3_x3(hex_w1);
#endif
	hex_level2_forward(u, hex_w1, hex_w2, hex_qa2, act_params.hex_rho2);
#if NRANKS_D3 > 1
	hex_communicate_su3_x3(hex_w2);
#endif
}

void hex_smear_step(__restrict const su3_soa * const u,
                    __restrict su3_soa * const uout)
{
	hex_mem_alloc();
	hex_sublevels_12(u);
	hex_level3_forward(u, hex_w2, uout, hex_qa3, act_params.hex_rho3);
}

void hex_wrapper(__restrict const su3_soa * const tconf_acc,
                 __restrict su3_soa * thex_conf_acc_arr)
{
	const int hexsteps = act_params.stout_steps;
	if(verbosity_lv > 1)
		MPI_PRINTF1(":HEX smearing gauge conf %d times (rho = %f, %f, %f).\n", hexsteps,
								act_params.hex_rho1, act_params.hex_rho2, act_params.hex_rho3);

	for(int hexlevel=0; hexlevel < hexsteps; hexlevel++){
		const su3_soa * const in = (hexlevel == 0) ? tconf_acc :
			&(thex_conf_acc_arr[8*(hexlevel-1)]);
		hex_smear_step(in, &(thex_conf_acc_arr[8*hexlevel]));
#if NRANKS_D3 > 1
		communicate_su3_borders(&(thex_conf_acc_arr[8*hexlevel]), GAUGE_HALO);
#endif
		if(verbosity_lv > 4){
			double max_unitarity_deviation,avg_unitarity_deviation;
			check_unitarity_device(&(thex_conf_acc_arr[8*hexlevel]),
														 &max_unitarity_deviation,&avg_unitarity_deviation);
			MPI_PRINTF1("(HEX wrapper,%d/%d) Avg_unitarity_deviation : %e\n", hexlevel+1, hexsteps, avg_unitarity_deviation);
			MPI_PRINTF1("(HEX wrapper,%d/%d) Max_unitarity_deviation : %e\n", hexlevel+1, hexsteps, max_unitarity_deviation);
		}
	}
}

void fermion_smearing_wrapper(__restrict const su3_soa * const tconf_acc,
                              __restrict su3_soa * tsmeared_conf_acc_arr)
{
	if(act_params.hex_smearing) hex_wrapper(tconf_acc, tsmeared_conf_acc_arr);
	else stout_wrapper(tconf_acc, tsmeared_conf_acc_arr, 0);
}

void hex_sigma_prime_to_sigma_step(__restrict const su3_soa * const u,
                                   __restrict su3_soa * const Sigma,
                                   __restrict su3_soa * const TMP)
{
	const double rho1 = act_params.hex_rho1;
	const double rho2 = act_params.hex_rho2;
	const double rho3 = act_params.hex_rho3;

	hex_mem_alloc();

	// recompute the sub-levels of this step, together with the Q's
	hex_sublevels_12(u);
	hex_level3_forward(u, hex_w2, TMP, hex_qa3, rho3); // only hex_qa3 is needed

	set_su3_soa_to_zero(hex_thin);

	// level 3: Sigma = dS/dV --> X3 (in place), dS/dU part, dS/dVtil
	compute_lambda(aux_th, Sigma, u, hex_qa3, TMP);
	hex_level3_backward_links(u, hex_w2, aux_th, Sigma, hex_qa3, hex_thin, rho3);
#if NRANKS_D3 > 1
	communicate_gl3_borders(Sigma,1);
#endif
	hex_level3_gather(hex_w2, Sigma, hex_sig2);

	// level 2: dS/dVtil --> X2 (in place), dS/dU part, dS/dVbar (stored in hex_w2,
	//          which is no longer needed)
	for(int k=0; k<3; k++){
		compute_lambda(aux_th, &hex_sig2[8*k], u, &hex_qa2[8*k], TMP);
		hex_level2_backward_links(k, u, hex_w1, aux_th, hex_sig2, hex_qa2, hex_thin, rho2);
	}
#if NRANKS_D3 > 1
	hex_communicate_gl3_x3(hex_sig2);
#endif
	su3_soa * const sig1 = hex_w2;
	hex_level2_gather(hex_w1, hex_sig2, sig1);

	// level 1: dS/dVbar --> X1 (in place), dS/dU
	for(int k=0; k<3; k++){
		compute_lambda(aux_th, &sig1[8*k], u, &hex_qa1[8*k], TMP);
		hex_level1_backward_links(k, u, aux_th, sig1, hex_qa1, hex_thin, rho1);
	}
#if NRANKS_D3 > 1
	hex_communicate_gl3_x3(sig1);
#endif
	hex_level1_gather(u, sig1, hex_thin);

	hex_copy_gl3(hex_thin, Sigma);
#if NRANKS_D3 > 1
	communicate_gl3_borders(Sigma,1);
#endif
}

void hex_sigma_prime_to_sigma(__restrict const su3_soa * const tconf_acc,
                              __restrict const su3_soa * const thex_conf_acc_arr,
                              __restrict su3_soa * const Sigma,
                              __restrict su3_soa * const TMP)
{
	for(int hexlevel = act_params.stout_steps-1; hexlevel >= 0; hexlevel--){
		if(verbosity_lv > 1)
			MPI_PRINTF1("\t\tHEX Sigma' to Sigma [lvl %d to lvl %d]\n", hexlevel+1, hexlevel);
		const su3_soa * const in = (hexlevel == 0) ? tconf_acc :
			&(thex_conf_acc_arr[8*(hexlevel-1)]);
		hex_sigma_prime_to_sigma_step(in, Sigma, TMP);
	}
}

#endif
