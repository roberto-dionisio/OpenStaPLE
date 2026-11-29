#ifndef FERMION_FLOW_H
#define FERMION_FLOW_H

// Gradient flow of staggered quark fields (Luescher, arXiv:1302.5246) with the
// two-link covariant Laplacian, plus the contractions used by
// tools/fermion_flow_meas.c. See doc/fermion_flow_meas.md.
//
// Conventions (all in lattice units):
//  - a vec3_soa holds ONE parity: "parity 0" are the sites with
//    (d0+d1+d2+d3)&1 == 0 in local+halo coordinates, i.e. the sites on which
//    acc_Deo writes and the CG kernel (m^2 - Deo Doe) acts.
//  - Utilde_mu(x) = exp(i phases[2mu+par(x)](x)) U_mu(x): the link times the
//    per-flavour U(1) phase (staggered eta, antiperiodic bc, chem. pot., e.m.
//    field), exactly as used by acc_Deo/acc_Doe.
//  - Every function that reads a vector at neighbouring sites first exchanges
//    its borders (when NRANKS_D3 > 1); every vector returned by a public
//    function has valid borders. Gauge fields passed in must have valid
//    borders (see fermflow_gauge_borders).
//  - Input and output vectors must not alias unless stated otherwise.

#include "./struct_c_def.h"
#include "./gradient_flow.h"

// Work vectors for the Laplacian and the quark RK step.
typedef struct fermflow_work_t {
    vec3_soa *buf;  // [4], on host and device
    vec3_soa *a;    // = &buf[0], same parity as the flowed vector
    vec3_soa *b;    // = &buf[1], same parity as the flowed vector
    vec3_soa *c;    // = &buf[2], same parity as the flowed vector
    vec3_soa *tmp;  // = &buf[3], opposite parity (middle site of two-link hop)
} fermflow_work;

int  fermflow_work_alloc(fermflow_work *w);
void fermflow_work_free(fermflow_work *w);

// Border exchange along d3 (no-op if NRANKS_D3 == 1).
void fermflow_vec_borders(vec3_soa *v);
void fermflow_gauge_borders(su3_soa *u);

// out = a*x (+ b*y) (+ c*z), pointwise on all sizeh entries (halos included).
// out may alias x, y or z.
void fermflow_lincomb1(vec3_soa *out, double a, const vec3_soa *x);
void fermflow_lincomb2(vec3_soa *out, double a, const vec3_soa *x,
                       double b, const vec3_soa *y);
void fermflow_lincomb3(vec3_soa *out, double a, const vec3_soa *x,
                       double b, const vec3_soa *y,
                       double c, const vec3_soa *z);

// Copy of a gauge field (8 su3_soa, halos included).
void fermflow_su3_soa_copy(su3_soa *dst, const su3_soa *src);

// One-link covariant hop in a single direction, for the sites of parity
// out_parity (in lives on the opposite parity):
//   sign = +1 : out(y) = Utilde_dir(y)          in(y+dir)
//   sign = -1 : out(y) = Utilde_dir(y-dir)^dag  in(y-dir)
// dir is the logical direction 0..3 (d0..d3), as in acc_Deo.
void fermflow_hop_dir(const su3_soa *u, const double_soa *phases,
                      vec3_soa *out, const vec3_soa *in,
                      int dir, int sign, int out_parity);

// Two-link covariant Laplacian on the sites of parity `parity`:
//   out(x) = 1/4 sum_mu [ Utilde_mu(x) Utilde_mu(x+mu) in(x+2mu)
//                       + Utilde_mu(x-mu)^dag Utilde_mu(x-2mu)^dag in(x-2mu)
//                       - 2 in(x) ]
// Each two-link term is computed as two one-link hops through the opposite
// parity (w->tmp), with a border exchange in between. Uses only w->tmp.
void fermflow_laplacian2(const su3_soa *u, const double_soa *phases,
                         vec3_soa *out, const vec3_soa *in,
                         int parity, fermflow_work *w);

// Gauge part of one flow step. Copies V(t) into W0, then calls
// gradflow_wilson_RKstep(V, ws, dt). On return:
//   W0 = V(t), ws->W1 = W1, ws->W2 = W2, V = V(t+dt),
// with the borders of W0, ws->W1 and ws->W2 exchanged.
void fermflow_gauge_RKstep(su3_soa *V, gradflow_workspace *ws,
                           su3_soa *W0, double dt);

// Quark part of one flow step, chi(t) -> chi(t+dt) in place (Luescher RK3,
// arXiv:1302.5246 app. D), with Delta_i = dt * Delta_2[W_i]:
//   phi1    = chi + 1/4 Delta_0 chi
//   phi2    = chi + 8/9 Delta_1 phi1 - 2/9 Delta_0 chi
//   chi_new = phi1 + 3/4 Delta_2 phi2
// W0, W1, W2 must be the fields of the same gauge step (fermflow_gauge_RKstep).
// Uses w->a, w->b, w->c, w->tmp.
void fermflow_quark_RKstep(vec3_soa *chi,
                           const su3_soa *W0, const su3_soa *W1,
                           const su3_soa *W2,
                           const double_soa *phases, double dt,
                           int parity, fermflow_work *w);

// Contractions at flow time t, for a source of parity `parity`:
//   A = kxi^dag kphi_same
//   B = kxi^dag D_{p,1-p}[Vt] kphi_opp
// with D_{0,1} = acc_Deo, D_{1,0} = acc_Doe (massless one-link staggered
// operator, factor 1/2 included) built on Vt with the same phases.
// kxi, kphi_same have parity `parity`, kphi_opp the opposite one.
// Vt must have valid borders. Uses w->a.
void fermflow_contract(const su3_soa *Vt, const double_soa *phases,
                       const vec3_soa *kxi, const vec3_soa *kphi_same,
                       const vec3_soa *kphi_opp, int parity,
                       fermflow_work *w, d_complex *A, d_complex *B);

#endif
