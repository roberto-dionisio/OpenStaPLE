#ifndef FERMION_FLOW_C
#define FERMION_FLOW_C

#ifdef __GNUC__
#define _POSIX_C_SOURCE 200809L // not to have warning on posix memalign
#endif

#include <stdio.h>
#include <stdlib.h>

#include "../Include/common_defines.h"
#include "./geometry.h"
#include "./struct_c_def.h"
#include "./matvecmul.h"
#include "./fermion_matrix.h"
#include "./fermionic_utilities.h"
#include "./gradient_flow.h"
#include "./fermion_flow.h"
#include "../Mpi/multidev.h"

#if NRANKS_D3 > 1
#include "../Mpi/communications.h"
#endif

#ifndef ALIGN
#define ALIGN 128
#endif

int fermflow_work_alloc(fermflow_work *w)
{
	if(!w) return 1;
	w->buf = NULL;
	if(posix_memalign((void **)&w->buf, ALIGN, 4*sizeof(vec3_soa))) return 1;
	w->a   = &w->buf[0];
	w->b   = &w->buf[1];
	w->c   = &w->buf[2];
	w->tmp = &w->buf[3];
	vec3_soa *buf = w->buf;
	(void) buf; // only used in the directive
	#pragma acc enter data create(buf[0:4])
	return 0;
}

void fermflow_work_free(fermflow_work *w)
{
	if(!w || !w->buf) return;
	vec3_soa *buf = w->buf;
	(void) buf; // only used in the directive
	#pragma acc exit data delete(buf[0:4])
	free(w->buf);
	w->buf = w->a = w->b = w->c = w->tmp = NULL;
}

void fermflow_vec_borders(vec3_soa *v)
{
#if NRANKS_D3 > 1
	communicate_fermion_borders(v);
#endif
}

void fermflow_gauge_borders(su3_soa *u)
{
#if NRANKS_D3 > 1
	communicate_su3_borders(u, GAUGE_HALO);
#endif
}

void fermflow_lincomb1(vec3_soa *out, double a, const vec3_soa *x)
{
	#pragma acc kernels present(out) present(x)
	#pragma acc loop independent
	for(int i = 0; i < sizeh; i++){
		out->c0[i] = a*x->c0[i];
		out->c1[i] = a*x->c1[i];
		out->c2[i] = a*x->c2[i];
	}
}

void fermflow_lincomb2(vec3_soa *out, double a, const vec3_soa *x,
                       double b, const vec3_soa *y)
{
	#pragma acc kernels present(out) present(x) present(y)
	#pragma acc loop independent
	for(int i = 0; i < sizeh; i++){
		out->c0[i] = a*x->c0[i] + b*y->c0[i];
		out->c1[i] = a*x->c1[i] + b*y->c1[i];
		out->c2[i] = a*x->c2[i] + b*y->c2[i];
	}
}

void fermflow_lincomb3(vec3_soa *out, double a, const vec3_soa *x,
                       double b, const vec3_soa *y,
                       double c, const vec3_soa *z)
{
	#pragma acc kernels present(out) present(x) present(y) present(z)
	#pragma acc loop independent
	for(int i = 0; i < sizeh; i++){
		out->c0[i] = a*x->c0[i] + b*y->c0[i] + c*z->c0[i];
		out->c1[i] = a*x->c1[i] + b*y->c1[i] + c*z->c1[i];
		out->c2[i] = a*x->c2[i] + b*y->c2[i] + c*z->c2[i];
	}
}

void fermflow_su3_soa_copy(su3_soa *dst, const su3_soa *src)
{
	#pragma acc kernels present(dst[0:8]) present(src[0:8])
	#pragma acc loop independent
	for(int dir = 0; dir < 8; dir++){
		#pragma acc loop independent
		for(int i = 0; i < sizeh; i++){
			dst[dir].r0.c0[i] = src[dir].r0.c0[i];
			dst[dir].r0.c1[i] = src[dir].r0.c1[i];
			dst[dir].r0.c2[i] = src[dir].r0.c2[i];
			dst[dir].r1.c0[i] = src[dir].r1.c0[i];
			dst[dir].r1.c1[i] = src[dir].r1.c1[i];
			dst[dir].r1.c2[i] = src[dir].r1.c2[i];
			dst[dir].r2.c0[i] = src[dir].r2.c0[i];
			dst[dir].r2.c1[i] = src[dir].r2.c1[i];
			dst[dir].r2.c2[i] = src[dir].r2.c2[i];
#ifdef PAR_TEMP
			dst[dir].K.d[i] = src[dir].K.d[i];
#endif
		}
	}
}

// Kernel of fermflow_hop_dir, without border exchanges. If accumulate != 0
// the hop is added to out instead of overwriting it.
// Site loop and link/phase indexing follow acc_Deo_unsafe/acc_Doe_unsafe
// (fermion_matrix.c): a site y of parity p uses u[2*dir+p] for its forward
// link, the backward link is the forward link of y-dir, of parity 1-p.
static void fermflow_hop_dir_unsafe(__restrict const su3_soa * const u,
                                    __restrict const double_soa * const phases,
                                    __restrict vec3_soa * const out,
                                    __restrict const vec3_soa * const in,
                                    const int dir, const int sign,
                                    const int out_parity, const int accumulate)
{
	int hd0, d1, d2, d3;
	#pragma acc kernels present(u) present(phases) present(out) present(in)
	#pragma acc loop independent gang(DEODOEGANG3)
	for(d3=D3_HALO; d3<D3_HALO+LOC_N3; d3++) {
		#pragma acc loop independent tile(DEODOETILE0,DEODOETILE1,DEODOETILE2)
		for(d2=0; d2<nd2; d2++) {
			for(d1=0; d1<nd1; d1++) {
				for(hd0=0; hd0 < nd0h; hd0++) {

					const int d0 = 2*hd0 + ((d1+d2+d3+out_parity) & 0x1);
					const int idxh = snum_acc(d0,d1,d2,d3);

					// neighbour y+sign*dir; periodic wrap in the non-split
					// directions, never wraps in d3 for bulk sites if NRANKS_D3>1
					int n0 = d0, n1 = d1, n2 = d2, n3 = d3;
					if(0 == dir)      n0 = (d0 + sign + nd0) % nd0;
					else if(1 == dir) n1 = (d1 + sign + nd1) % nd1;
					else if(2 == dir) n2 = (d2 + sign + nd2) % nd2;
					else              n3 = (d3 + sign + nd3) % nd3;
					const int idxn = snum_acc(n0,n1,n2,n3);

					vec3 aux;
					if(sign > 0){
						const int matdir = 2*dir + out_parity;
						aux = mat_vec_mul_arg(&u[matdir], idxh, in, idxn,
						                      &phases[matdir]);
					}else{
						const int matdir = 2*dir + 1 - out_parity;
						aux = conjmat_vec_mul_arg(&u[matdir], idxn, in, idxn,
						                          &phases[matdir]);
					}

					if(accumulate){
						out->c0[idxh] += aux.c0;
						out->c1[idxh] += aux.c1;
						out->c2[idxh] += aux.c2;
					}else{
						out->c0[idxh] = aux.c0;
						out->c1[idxh] = aux.c1;
						out->c2[idxh] = aux.c2;
					}
				}
			}
		}
	}
}

void fermflow_hop_dir(const su3_soa *u, const double_soa *phases,
                      vec3_soa *out, const vec3_soa *in,
                      int dir, int sign, int out_parity)
{
	fermflow_vec_borders((vec3_soa *) in);
	fermflow_hop_dir_unsafe(u, phases, out, in, dir, sign, out_parity, 0);
	fermflow_vec_borders(out);
}

void fermflow_laplacian2(const su3_soa *u, const double_soa *phases,
                         vec3_soa *out, const vec3_soa *in,
                         int parity, fermflow_work *w)
{
	vec3_soa *mid = w->tmp;

	fermflow_vec_borders((vec3_soa *) in);

	// the -2 in(x) of the four directions
	fermflow_lincomb1(out, -8.0, in);

	for(int dir = 0; dir < 4; dir++){
		for(int sign = -1; sign <= 1; sign += 2){
			// mid(y) = Utilde in(y +- dir), y of the opposite parity
			fermflow_hop_dir_unsafe(u, phases, mid, in, dir, sign, 1-parity, 0);
			fermflow_vec_borders(mid);
			// out(x) += Utilde mid(x +- dir)
			fermflow_hop_dir_unsafe(u, phases, out, mid, dir, sign, parity, 1);
		}
	}

	fermflow_lincomb1(out, 0.25, out);
	fermflow_vec_borders(out);
}

void fermflow_gauge_RKstep(su3_soa *V, gradflow_workspace *ws,
                           su3_soa *W0, double dt)
{
	fermflow_su3_soa_copy(W0, V);
	gradflow_wilson_RKstep(V, ws, dt);

	fermflow_gauge_borders(W0);
	fermflow_gauge_borders(ws->W1);
	fermflow_gauge_borders(ws->W2);
}

void fermflow_quark_RKstep(vec3_soa *chi,
                           const su3_soa *W0, const su3_soa *W1,
                           const su3_soa *W2,
                           const double_soa *phases, double dt,
                           int parity, fermflow_work *w)
{
	vec3_soa *L0chi = w->a;  // Delta_2[W0] chi, later phi2
	vec3_soa *phi1  = w->b;
	vec3_soa *Lphi  = w->c;  // Delta_2[W1] phi1, later Delta_2[W2] phi2

	// phi1 = chi + 1/4 dt L0 chi
	fermflow_laplacian2(W0, phases, L0chi, chi, parity, w);
	fermflow_lincomb2(phi1, 1.0, chi, 0.25*dt, L0chi);

	// phi2 = chi + 8/9 dt L1 phi1 - 2/9 dt L0 chi    (stored in L0chi)
	fermflow_laplacian2(W1, phases, Lphi, phi1, parity, w);
	fermflow_lincomb3(L0chi, 1.0, chi, (8.0/9.0)*dt, Lphi, (-2.0/9.0)*dt, L0chi);

	// chi_new = phi1 + 3/4 dt L2 phi2
	fermflow_laplacian2(W2, phases, Lphi, L0chi, parity, w);
	fermflow_lincomb2(chi, 1.0, phi1, 0.75*dt, Lphi);
}

void fermflow_contract(const su3_soa *Vt, const double_soa *phases,
                       const vec3_soa *kxi, const vec3_soa *kphi_same,
                       const vec3_soa *kphi_opp, int parity,
                       fermflow_work *w, d_complex *A, d_complex *B)
{
	vec3_soa *Dkphi = w->a;

	*A = scal_prod_global(kxi, kphi_same);

	fermflow_vec_borders((vec3_soa *) kphi_opp);
	if(0 == parity) acc_Deo(Vt, Dkphi, kphi_opp, phases);
	else            acc_Doe(Vt, Dkphi, kphi_opp, phases);

	*B = scal_prod_global(kxi, Dkphi);
}

#endif
