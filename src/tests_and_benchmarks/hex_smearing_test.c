// Tests for HEX smearing (OpenAcc/hex_smearing.c).
// Single rank only. No input file needed: ./hex_smearing_test [nsteps] [seed]
//
// 1. gauge covariance:   HEX(U^G) = G HEX(U) G^dag
// 2. stout limit:        HEX with rho = (0,0,rho) is a stout step with rho,
//                        for both the smeared links and the force chain rule
// 3. force chain rule:   for S(U) = sum_links ReTr[R V(U)], V = HEX^nsteps(U),
//                        R a fixed random gl(3) field, the derivative obtained
//                        by hex_sigma_prime_to_sigma() is compared with finite
//                        differences along U -> exp(-eps*A) U, A random in su(3).
//                        The same test is done on the stout chain as a reference.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "../Include/common_defines.h"
#include "../Include/memory_wrapper.h"
#include "../Mpi/multidev.h"
#include "../OpenAcc/action.h"
#include "../OpenAcc/alloc_vars.h"
#include "../OpenAcc/cayley_hamilton.h"
#include "../OpenAcc/fermion_force.h"
#include "../OpenAcc/geometry.h"
#include "../OpenAcc/hex_smearing.h"
#include "../OpenAcc/random_assignement.h"
#include "../OpenAcc/single_types.h"
#include "../OpenAcc/stouting.h"
#include "../OpenAcc/struct_c_def.h"
#include "../Rand/random.h"

int id_iter;
int verbosity_lv;

#if NRANKS_D3 > 1
int main(int argc, char* argv[])
{
	printf("hex_smearing_test works on a single rank only, compile with NRANKS_D3 1.\n");
	return 0;
}
#else

#define ALIGN 128
#define FOR_ALL_SITES(...) \
	for(int d3=0; d3<nd3; d3++) for(int d2=0; d2<nd2; d2++)						\
		for(int d1=0; d1<nd1; d1++) for(int d0=0; d0<nd0; d0++){				\
				const int idxh = snum_acc(d0,d1,d2,d3);											\
				const int p = (d0+d1+d2+d3) % 2;														\
				__VA_ARGS__ }

static void *alloc_or_die(size_t size, const char * name)
{
	void * ptr;
	if(posix_memalign_wrapper(&ptr, ALIGN, size, name)){
		printf("Allocation of %s failed\n", name);
		exit(1);
	}
	return ptr;
}

static void load_su3(const su3_soa * f, int idx, single_su3 * m)
{
	single_su3_from_su3_soa(f,idx,m);
	rebuild3row(m);
}

static void mat_mul(single_su3 * out, const single_su3 * a, int da, const single_su3 * b, int db)
{
	for(int r=0;r<3;r++) for(int c=0;c<3;c++){
			d_complex s = 0.0;
			for(int d=0;d<3;d++)
				s += (da ? conj(a->comp[d][r]) : a->comp[r][d]) * (db ? conj(b->comp[c][d]) : b->comp[d][c]);
			out->comp[r][c] = s;
		}
}

static void random_conf(su3_soa * u, double f)
{
	FOR_ALL_SITES(
		for(int mu=0; mu<4; mu++){
			single_su3 m;
			generate_random_su3(&m, f);
			single_su3_into_su3_soa(&u[2*mu+p], idxh, &m);
		})
}

static void random_gl3_field(su3_soa * r)
{
	FOR_ALL_SITES(
		for(int mu=0; mu<4; mu++){
			single_su3 m;
			for(int a=0;a<3;a++) for(int b=0;b<3;b++)
				m.comp[a][b] = (1.0-2.0*casuale()) + I*(1.0-2.0*casuale());
			single_gl3_into_su3_soa(&r[2*mu+p], idxh, &m);
		})
}

static void random_tamat_field(tamat_soa * a)
{
	FOR_ALL_SITES(
		for(int mu=0; mu<4; mu++){
			a[2*mu+p].c01[idxh]  = (1.0-2.0*casuale()) + I*(1.0-2.0*casuale());
			a[2*mu+p].c02[idxh]  = (1.0-2.0*casuale()) + I*(1.0-2.0*casuale());
			a[2*mu+p].c12[idxh]  = (1.0-2.0*casuale()) + I*(1.0-2.0*casuale());
			a[2*mu+p].ic00[idxh] = (1.0-2.0*casuale());
			a[2*mu+p].ic11[idxh] = (1.0-2.0*casuale());
		})
}

// out = exp(-eps*A) u
static void perturb_conf(const su3_soa * u, const tamat_soa * a, double eps, su3_soa * out)
{
	FOR_ALL_SITES(
		for(int mu=0; mu<4; mu++){
			single_tamat qa;
			single_su3 e, m, r;
			single_tamat_from_tamat_soa(&a[2*mu+p], idxh, &qa);
			qa.c01 *= eps; qa.c02 *= eps; qa.c12 *= eps; qa.ic00 *= eps; qa.ic11 *= eps;
			CH_exponential_antihermitian_nissalike(&e, &qa);
			rebuild3row(&e);
			load_su3(&u[2*mu+p], idxh, &m);
			mat_mul(&r, &e, 0, &m, 0);
			single_su3_into_su3_soa(&out[2*mu+p], idxh, &r);
		})
}

// sum ReTr[R V] (long double accumulation: on large lattices the roundoff
// of a double sum would dominate the finite differences)
static long double action_RV(const su3_soa * R, const su3_soa * V)
{
	long double sum = 0;
	FOR_ALL_SITES(
		for(int mu=0; mu<4; mu++){
			single_su3 r, v, t;
			single_gl3_from_su3_soa(&R[2*mu+p], idxh, &r);
			load_su3(&V[2*mu+p], idxh, &v);
			mat_mul(&t, &r, 0, &v, 0);
			sum += creal(t.comp[0][0] + t.comp[1][1] + t.comp[2][2]);
		})
	return sum;
}

// d/deps S(exp(-eps*A) U) at eps=0, i.e. -sum ReTr[A U Sigma]
static double analytic_derivative(const su3_soa * u, const su3_soa * Sigma, const tamat_soa * a)
{
	long double sum = 0;
	FOR_ALL_SITES(
		for(int mu=0; mu<4; mu++){
			single_tamat qa;
			single_su3 am, m, s, t, t2;
			single_tamat_from_tamat_soa(&a[2*mu+p], idxh, &qa);
			tamat_to_su3(&am, &qa);
			load_su3(&u[2*mu+p], idxh, &m);
			single_gl3_from_su3_soa(&Sigma[2*mu+p], idxh, &s);
			mat_mul(&t, &am, 0, &m, 0);
			mat_mul(&t2, &t, 0, &s, 0);
			sum -= creal(t2.comp[0][0] + t2.comp[1][1] + t2.comp[2][2]);
		})
	return sum;
}

static double max_diff_su3(const su3_soa * a, const su3_soa * b, int full3rows)
{
	double maxd = 0;
	FOR_ALL_SITES(
		for(int mu=0; mu<4; mu++){
			single_su3 x, y;
			if(full3rows){
				single_gl3_from_su3_soa(&a[2*mu+p], idxh, &x);
				single_gl3_from_su3_soa(&b[2*mu+p], idxh, &y);
			}else{
				load_su3(&a[2*mu+p], idxh, &x);
				load_su3(&b[2*mu+p], idxh, &y);
			}
			for(int r=0;r<3;r++) for(int c=0;c<3;c++){
					double d = cabs(x.comp[r][c]-y.comp[r][c]);
					if(d > maxd) maxd = d;
				}
		})
	return maxd;
}

// globals used by the stouting routines
static su3_soa * smeared;  // [8*nsteps]
static su3_soa * tmp;      // [8]

static void smear(const su3_soa * u, int nsteps)
{
	act_params.stout_steps = nsteps;
	#pragma acc update device(u[0:8])
	fermion_smearing_wrapper(u, smeared);
	#pragma acc update self(smeared[0:8*nsteps])
}

// same as in fermion_force_soloopenacc()
static void sigma_chain(const su3_soa * u, su3_soa * Sigma, int nsteps)
{
	act_params.stout_steps = nsteps;
	#pragma acc update device(Sigma[0:8])
	if(act_params.hex_smearing)
		hex_sigma_prime_to_sigma(u, smeared, Sigma, tmp);
	else{
		for(int lvl = nsteps; lvl > 1; lvl--)
			compute_sigma_from_sigma_prime_backinto_sigma_prime(Sigma, aux_th, aux_ta,
																													&smeared[8*(lvl-2)], tmp, 0);
		compute_sigma_from_sigma_prime_backinto_sigma_prime(Sigma, aux_th, aux_ta, u, tmp, 0);
	}
	#pragma acc update self(Sigma[0:8])
}

static void copy_gl3_host(const su3_soa * in, su3_soa * out)
{
	FOR_ALL_SITES(
		for(int mu=0; mu<4; mu++){
			single_su3 m;
			single_gl3_from_su3_soa(&in[2*mu+p], idxh, &m);
			single_gl3_into_su3_soa(&out[2*mu+p], idxh, &m);
		})
}

static void copy_su3_host(const su3_soa * in, su3_soa * out)
{
	FOR_ALL_SITES(
		for(int mu=0; mu<4; mu++){
			single_su3 m;
			load_su3(&in[2*mu+p], idxh, &m);
			single_su3_into_su3_soa(&out[2*mu+p], idxh, &m);
		})
}

static int force_test(const char * name, const su3_soa * u, const su3_soa * R,
											const tamat_soa * A, su3_soa * up, su3_soa * Sigma, int nsteps)
{
	smear(u, nsteps);
	copy_gl3_host(R, Sigma);
	sigma_chain(u, Sigma, nsteps);
	const double an = analytic_derivative(u, Sigma, A);

	double fd[2];
	const double epss[2] = {1e-4, 1e-5};
	for(int ie=0; ie<2; ie++){
		perturb_conf(u, A, epss[ie], up);
		smear(up, nsteps);
		const long double sp = action_RV(R, &smeared[8*(nsteps-1)]);
		perturb_conf(u, A, -epss[ie], up);
		smear(up, nsteps);
		const long double sm = action_RV(R, &smeared[8*(nsteps-1)]);
		fd[ie] = (sp-sm)/(2*epss[ie]);
	}
	// the FD error is c*eps^2 + O(eps^4): remove the eps^2 term
	const double fd_extr = (100.0*fd[1]-fd[0])/99.0;
	const double rel = fabs(fd_extr-an)/fabs(an);
	printf("%-36s analytic %.12e  FD rel.diff: eps=1e-4 %.2e, eps=1e-5 %.2e, extrapolated %.2e\n",
				 name, an, fabs(fd[0]-an)/fabs(an), fabs(fd[1]-an)/fabs(an), rel);
	return rel < 1e-8 ? 0 : 1;
}

int main(int argc, char* argv[])
{
	const int nsteps = (argc > 1) ? atoi(argv[1]) : 2;
	const unsigned long seed = (argc > 2) ? atol(argv[2]) : 12345;
	int failures = 0;

	verbosity_lv = 0;
	devinfo.myrank = 0;
	devinfo.nranks = 1;
	initrand(seed);

	compute_nnp_and_nnm_openacc();
	#pragma acc enter data copyin(nnp_openacc)
	#pragma acc enter data copyin(nnm_openacc)

	su3_soa * u     = alloc_or_die(8*sizeof(su3_soa), "u");
	su3_soa * ug    = alloc_or_die(8*sizeof(su3_soa), "ug");
	su3_soa * up    = alloc_or_die(8*sizeof(su3_soa), "up");
	su3_soa * R     = alloc_or_die(8*sizeof(su3_soa), "R");
	su3_soa * Sigma = alloc_or_die(8*sizeof(su3_soa), "Sigma");
	su3_soa * ref   = alloc_or_die(8*sizeof(su3_soa), "ref");
	su3_soa * gtr   = alloc_or_die(2*sizeof(su3_soa), "gtr");  // gauge transformation, [parity]
	tamat_soa * A   = alloc_or_die(8*sizeof(tamat_soa), "A");
	smeared         = alloc_or_die(8*nsteps*sizeof(su3_soa), "smeared");
	tmp             = alloc_or_die(8*sizeof(su3_soa), "tmp");
	auxbis_conf_acc = alloc_or_die(8*sizeof(su3_soa), "auxbis_conf_acc");
	glocal_staples  = alloc_or_die(8*sizeof(su3_soa), "glocal_staples");
	gipdot          = alloc_or_die(8*sizeof(tamat_soa), "gipdot");
	aux_ta          = alloc_or_die(8*sizeof(tamat_soa), "aux_ta");
	aux_th          = alloc_or_die(8*sizeof(thmat_soa), "aux_th");
	#pragma acc enter data create(u[0:8]) create(ug[0:8]) create(up[0:8]) create(Sigma[0:8])
	#pragma acc enter data create(smeared[0:8*nsteps]) create(tmp[0:8])
	#pragma acc enter data create(auxbis_conf_acc[0:8]) create(glocal_staples[0:8])
	#pragma acc enter data create(gipdot[0:8]) create(aux_ta[0:8]) create(aux_th[0:8])

	act_params.topo_action = 0;
	act_params.topo_stout_steps = 0;

	random_conf(u, 0.6);
	random_gl3_field(R);
	random_tamat_field(A);

	printf("HEX smearing test, lattice %dx%dx%dx%d, %d smearing steps, seed %lu\n",
				 nd0, nd1, nd2, nd3, nsteps, seed);

	// 1. gauge covariance, with the 4HEX parameters (standard HEX, hep-lat/0607006)
	act_params.hex_smearing = 1;
	act_params.hex_rho1 = 0.15; act_params.hex_rho2 = 0.15; act_params.hex_rho3 = 0.125;
	{
		FOR_ALL_SITES(
			single_su3 g;
			generate_random_su3(&g, 1.0);
			single_su3_into_su3_soa(&gtr[p], idxh, &g); )
		FOR_ALL_SITES(
			for(int mu=0; mu<4; mu++){
				single_su3 g, gp, m, t, r;
				const int ipmu = nnp_openacc[idxh][mu][p];
				load_su3(&gtr[p], idxh, &g);
				load_su3(&gtr[(1-p)], ipmu, &gp);
				load_su3(&u[2*mu+p], idxh, &m);
				mat_mul(&t, &g, 0, &m, 0);
				mat_mul(&r, &t, 0, &gp, 1);
				single_su3_into_su3_soa(&ug[2*mu+p], idxh, &r);
			})
		smear(u, nsteps);
		FOR_ALL_SITES(
			for(int mu=0; mu<4; mu++){
				single_su3 g, gp, m, t, r;
				const int ipmu = nnp_openacc[idxh][mu][p];
				load_su3(&gtr[p], idxh, &g);
				load_su3(&gtr[(1-p)], ipmu, &gp);
				load_su3(&smeared[8*(nsteps-1)+2*mu+p], idxh, &m);
				mat_mul(&t, &g, 0, &m, 0);
				mat_mul(&r, &t, 0, &gp, 1);
				single_su3_into_su3_soa(&ref[2*mu+p], idxh, &r);
			})
		smear(ug, nsteps);
		const double d = max_diff_su3(&smeared[8*(nsteps-1)], ref, 0);
		const double dsm = max_diff_su3(&smeared[8*(nsteps-1)], ug, 0);
		printf("%-36s max |HEX(U^G) - G HEX(U) G^dag| = %.3e   (|HEX(U)-U| ~ %.3e)\n",
					 "gauge covariance", d, dsm);
		if(d > 1e-12) failures++;
	}

	// 2. stout limit
	{
		const double rho = 0.13;
		act_params.hex_smearing = 0;
		act_params.stout_rho = rho;
		gl_stout_rho = rho;
		#pragma acc enter data copyin(gl_stout_rho)
		#pragma acc update device(gl_stout_rho)
		smear(u, nsteps);
		copy_su3_host(&smeared[8*(nsteps-1)], ref);
		copy_gl3_host(R, Sigma);
		sigma_chain(u, Sigma, nsteps);
		copy_gl3_host(Sigma, up); // stout Sigma

		act_params.hex_smearing = 1;
		act_params.hex_rho1 = 0.0; act_params.hex_rho2 = 0.0; act_params.hex_rho3 = rho;
		smear(u, nsteps);
		const double dl = max_diff_su3(&smeared[8*(nsteps-1)], ref, 0);
		copy_gl3_host(R, Sigma);
		sigma_chain(u, Sigma, nsteps);
		const double ds = max_diff_su3(Sigma, up, 1);
		printf("%-36s max |links diff| = %.3e  max |Sigma diff| = %.3e\n",
					 "HEX(0,0,rho) vs stout(rho)", dl, ds);
		if(dl > 1e-12 || ds > 1e-10) failures++;
	}

	// 3. force chain rule against finite differences
	act_params.hex_smearing = 0;
	failures += force_test("stout (reference), rho=0.13", u, R, A, up, Sigma, nsteps);

	act_params.hex_smearing = 1;
	act_params.hex_rho1 = 0.15; act_params.hex_rho2 = 0.15; act_params.hex_rho3 = 0.125;
	failures += force_test("HEX, rho=(0.15,0.15,0.125) (4HEX)", u, R, A, up, Sigma, nsteps);

	// (inner levels matter only if the outer ones are switched on)
	act_params.hex_rho1 = 0.0; act_params.hex_rho2 = 0.25; act_params.hex_rho3 = 0.2;
	failures += force_test("HEX, rho=(0,0.25,0.2) (levels 2,3)", u, R, A, up, Sigma, nsteps);

	act_params.hex_rho1 = 0.45; act_params.hex_rho2 = 0.4; act_params.hex_rho3 = 0.3;
	failures += force_test("HEX, rho=(0.45,0.4,0.3) (strong)", u, R, A, up, Sigma, nsteps);

	hex_mem_free();
	printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
	return failures ? 1 : 0;
}

#endif // NRANKS_D3 > 1
