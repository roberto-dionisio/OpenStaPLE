// Reference-data dumper for the QUDA port (validator tool, tests/reference/README.md).
// Linked against the objects of an old-stack OpenStaPLE build (tests/reference/build_dump.sh); does not
// modify src/. Uses OpenStaPLE's own kernels for everything it dumps.
//
// usage: dump_reference <input_file> <conf_file> <outdir> [--seed N] [--res R] [--gauge-only]
//   input_file : a normal OpenStaPLE input (flavours, stout, geometry, maps, NRanks)
//   conf_file  : gauge conf (ILDG or not, as in the input DebugSettings/UseILDG)
//   outdir     : created by rank 0; one .osp file per quantity, plus summary.json
//   --seed     : seed of all seeded fields (default 20261128)
//   --res      : relative-residual target of all multishift solves (default 1e-12)
//   --gauge-only: only conf, smeared conf and gauge force (used for the DBW2 build)

#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>

#include "../../src/Include/common_defines.h"
#include "../../src/Include/debug.h"
#include "../../src/Include/fermion_parameters.h"
#include "../../src/Include/inverter_tricks.h"
#include "../../src/Include/montecarlo_parameters.h"
#include "../../src/Include/setting_file_parser.h"
#include "../../src/OpenAcc/action.h"
#include "../../src/OpenAcc/alloc_settings.h"
#include "../../src/OpenAcc/alloc_vars.h"
#include "../../src/OpenAcc/backfield_parameters.h"
#include "../../src/OpenAcc/deviceinit.h"
#include "../../src/OpenAcc/fermion_force.h"
#include "../../src/OpenAcc/fermion_force_utilities.h"
#include "../../src/OpenAcc/fermion_matrix.h"
#include "../../src/OpenAcc/fermionic_utilities.h"
#include "../../src/OpenAcc/find_min_max.h"
#include "../../src/OpenAcc/geometry.h"
#include "../../src/OpenAcc/hex_smearing.h"
#include "../../src/OpenAcc/inverter_multishift_full.h"
#include "../../src/OpenAcc/inverter_package.h"
#include "../../src/OpenAcc/inverter_wrappers.h"
#include "../../src/OpenAcc/io.h"
#include "../../src/OpenAcc/ipdot_gauge.h"
#include "../../src/OpenAcc/md_parameters.h"
#include "../../src/OpenAcc/rectangles.h"
#include "../../src/OpenAcc/sp_alloc_vars.h"
#include "../../src/OpenAcc/stouting.h"
#include "../../src/OpenAcc/su3_measurements.h"
#include "../../src/OpenAcc/su3_utilities.h"
#include "../../src/Mpi/multidev.h"
#include "../../src/RationalApprox/rationalapprox.h"
#ifndef __GNUC__
#include "openacc.h"
#endif
#ifdef MULTIDEVICE
#include <mpi.h>
#endif
#include "osp_ref_format.h"

int conf_id_iter;
int verbosity_lv;

#define ALIGN 128
#define STR(x) #x
#define XSTR(x) STR(x)
#if defined(GAUGE_ACT_DBW2)
#define ACTION_NAME "DBW2"
#elif defined(GAUGE_ACT_TLSM)
#define ACTION_NAME "TLSM"
#else
#define ACTION_NAME "WILSON"
#endif

static char outdir[1024];
static int32_t pdims[4];         // physical nx ny nz nt
static int64_t gvol;
static uint64_t gseed = 20261128ULL;
static char summary[1 << 20];    // JSON summary accumulated by rank 0
static size_t summary_len = 0;

static void die(const char *msg)
{
	fprintf(stderr, "MPI%02d dump_reference: %s\n", devinfo.myrank, msg);
#ifdef MULTIDEVICE
	MPI_Abort(MPI_COMM_WORLD, 1);
#endif
	exit(1);
}

static void sum_append(const char *fmt, ...)
{
	if(devinfo.myrank) return;
	va_list ap;
	va_start(ap, fmt);
	summary_len += vsnprintf(summary + summary_len, sizeof(summary) - summary_len, fmt, ap);
	va_end(ap);
}

// ---------------------------------------------------------------- geometry helpers
// local LNH coordinates d[0..3] -> global physical coordinates p[0..3] = (x,y,z,t); 'owned' = not a halo site
static void lnh_to_phys(const int d[4], int p[4], int *owned)
{
	int g[4] = {d[0], d[1], d[2], d[3] - D3_HALO + devinfo.myrank * LOC_N3};
	*owned = (d[3] >= D3_HALO && d[3] < D3_HALO + LOC_N3);
	g[3] = ((g[3] % GL_N3) + GL_N3) % GL_N3;   // halo sites wrap periodically
	for(int k = 0; k < 4; k++) p[geom_par.d0123map[k]] = g[k];
}
#define FOR_LNH_SITES for(int d3 = 0; d3 < nd3; d3++) for(int d2 = 0; d2 < nd2; d2++) \
	for(int d1 = 0; d1 < nd1; d1++) for(int d0 = 0; d0 < nd0; d0++)

// ---------------------------------------------------------------- gather + write
static double *gbuf = NULL;   // global field buffer (one field)
static double *gout = NULL;   // rank-0 accumulation of nfields fields
static void reduce_to_rank0(double *buf, int64_t n)
{
#ifdef MULTIDEVICE
	const int64_t chunk = 1 << 26;
	for(int64_t o = 0; o < n; o += chunk){
		int c = (int) (n - o < chunk ? n - o : chunk);
		if(devinfo.myrank == 0) MPI_Reduce(MPI_IN_PLACE, buf + o, c, MPI_DOUBLE, MPI_SUM, 0, devinfo.mpi_comm);
		else MPI_Reduce(buf + o, NULL, c, MPI_DOUBLE, MPI_SUM, 0, devinfo.mpi_comm);
	}
#endif
}

static int64_t nsites_of(int parity) { return parity == OSPREF_PAR_ALL ? gvol : gvol / 2; }

static void write_fields(const char *name, int kind, int parity, int nfields, double *all, const char *meta)
{
	if(devinfo.myrank) return;
	char path[1300], m[16384];
	snprintf(path, sizeof(path), "%s/%s.osp", outdir, name);
	snprintf(m, sizeof(m), "{\"name\": \"%s\", \"conf\": %s, %s}", name, "\"see summary.json\"", meta);
	if(ospref_write(path, kind, pdims, parity, nfields, m, all)) die("write failed");
	printf("wrote %s (%d field(s))\n", path, nfields);
}

// ---- link fields: su3_soa[8] (conf[2*mu_logical + parity]) on the host -> record [mu_phys][r][c]
// reconstruct_r2: rebuild row 2 as conj(r0 x r1) (SU(3) links: only rows 0,1 are meaningful in OSP)
static void pack_link(const su3_soa *u, int reconstruct_r2, double *buf)
{
	memset(buf, 0, nsites_of(OSPREF_PAR_ALL) * 72 * sizeof(double));
	FOR_LNH_SITES {
		int d[4] = {d0, d1, d2, d3}, p[4], owned;
		lnh_to_phys(d, p, &owned);
		if(!owned) continue;
		const int par = (d0 + d1 + d2 + d3) & 1, idxh = snum_acc(d0, d1, d2, d3);
		const int64_t lex = ospref_lex(pdims, p[0], p[1], p[2], p[3]);
		for(int ml = 0; ml < 4; ml++){
			const su3_soa *m = &u[2 * ml + par];
			d_complex a[3][3];
			a[0][0] = m->r0.c0[idxh]; a[0][1] = m->r0.c1[idxh]; a[0][2] = m->r0.c2[idxh];
			a[1][0] = m->r1.c0[idxh]; a[1][1] = m->r1.c1[idxh]; a[1][2] = m->r1.c2[idxh];
			if(reconstruct_r2){
				a[2][0] = conj(a[0][1] * a[1][2] - a[0][2] * a[1][1]);
				a[2][1] = conj(a[0][2] * a[1][0] - a[0][0] * a[1][2]);
				a[2][2] = conj(a[0][0] * a[1][1] - a[0][1] * a[1][0]);
			}else{
				a[2][0] = m->r2.c0[idxh]; a[2][1] = m->r2.c1[idxh]; a[2][2] = m->r2.c2[idxh];
			}
			double *o = buf + lex * 72 + geom_par.d0123map[ml] * 18;
			for(int r = 0; r < 3; r++) for(int c = 0; c < 3; c++){ o[6*r+2*c] = creal(a[r][c]); o[6*r+2*c+1] = cimag(a[r][c]); }
		}
	}
	reduce_to_rank0(buf, nsites_of(OSPREF_PAR_ALL) * 72);
}

// tamat (traceless anti-Hermitian, c01 c02 c12 ic00 ic11) -> full 3x3
static void pack_tamat(const tamat_soa *f, double *buf)
{
	memset(buf, 0, nsites_of(OSPREF_PAR_ALL) * 72 * sizeof(double));
	FOR_LNH_SITES {
		int d[4] = {d0, d1, d2, d3}, p[4], owned;
		lnh_to_phys(d, p, &owned);
		if(!owned) continue;
		const int par = (d0 + d1 + d2 + d3) & 1, idxh = snum_acc(d0, d1, d2, d3);
		const int64_t lex = ospref_lex(pdims, p[0], p[1], p[2], p[3]);
		for(int ml = 0; ml < 4; ml++){
			const tamat_soa *m = &f[2 * ml + par];
			d_complex a[3][3];
			a[0][0] = I * m->ic00[idxh]; a[1][1] = I * m->ic11[idxh]; a[2][2] = -I * (m->ic00[idxh] + m->ic11[idxh]);
			a[0][1] = m->c01[idxh]; a[0][2] = m->c02[idxh]; a[1][2] = m->c12[idxh];
			a[1][0] = -conj(a[0][1]); a[2][0] = -conj(a[0][2]); a[2][1] = -conj(a[1][2]);
			double *o = buf + lex * 72 + geom_par.d0123map[ml] * 18;
			for(int r = 0; r < 3; r++) for(int c = 0; c < 3; c++){ o[6*r+2*c] = creal(a[r][c]); o[6*r+2*c+1] = cimag(a[r][c]); }
		}
	}
	reduce_to_rank0(buf, nsites_of(OSPREF_PAR_ALL) * 72);
}

// phase angles of one flavour: double_soa[8] -> record [mu_phys]
static void pack_phases(const double_soa *ph, double *buf)
{
	memset(buf, 0, nsites_of(OSPREF_PAR_ALL) * 4 * sizeof(double));
	FOR_LNH_SITES {
		int d[4] = {d0, d1, d2, d3}, p[4], owned;
		lnh_to_phys(d, p, &owned);
		if(!owned) continue;
		const int par = (d0 + d1 + d2 + d3) & 1, idxh = snum_acc(d0, d1, d2, d3);
		const int64_t lex = ospref_lex(pdims, p[0], p[1], p[2], p[3]);
		for(int ml = 0; ml < 4; ml++) buf[lex * 4 + geom_par.d0123map[ml]] = ph[2 * ml + par].d[idxh];
	}
	reduce_to_rank0(buf, nsites_of(OSPREF_PAR_ALL) * 4);
}

// colour vector of parity 'parity' (sites of that parity of the vec3_soa) -> record
static void pack_vec(const vec3_soa *v, int parity, double *buf)
{
	memset(buf, 0, nsites_of(parity) * 6 * sizeof(double));
	FOR_LNH_SITES {
		if(((d0 + d1 + d2 + d3) & 1) != parity) continue;
		int d[4] = {d0, d1, d2, d3}, p[4], owned;
		lnh_to_phys(d, p, &owned);
		if(!owned) continue;
		const int idxh = snum_acc(d0, d1, d2, d3);
		double *o = buf + (ospref_lex(pdims, p[0], p[1], p[2], p[3]) / 2) * 6;
		o[0] = creal(v->c0[idxh]); o[1] = cimag(v->c0[idxh]);
		o[2] = creal(v->c1[idxh]); o[3] = cimag(v->c1[idxh]);
		o[4] = creal(v->c2[idxh]); o[5] = cimag(v->c2[idxh]);
	}
	reduce_to_rank0(buf, nsites_of(parity) * 6);
}

// seeded Gaussian field on the sites of 'parity', halos included (periodic wrap), zero on the other parity
static void fill_seeded(vec3_soa *v, int parity, uint64_t stream)
{
	FOR_LNH_SITES {
		const int idxh = snum_acc(d0, d1, d2, d3);
		if(((d0 + d1 + d2 + d3) & 1) != parity) continue;
		int d[4] = {d0, d1, d2, d3}, p[4], owned;
		lnh_to_phys(d, p, &owned);
		const int64_t lex = ospref_lex(pdims, p[0], p[1], p[2], p[3]);
		double re, im;
		ospref_gauss(gseed, stream, lex, 0, &re, &im); v->c0[idxh] = re + I * im;
		ospref_gauss(gseed, stream, lex, 1, &re, &im); v->c1[idxh] = re + I * im;
		ospref_gauss(gseed, stream, lex, 2, &re, &im); v->c2[idxh] = re + I * im;
	}
}

static vec3_soa *new_vec(int n)
{
	vec3_soa *v;
	if(posix_memalign((void **) &v, ALIGN, n * sizeof(vec3_soa))) die("alloc");
	memset(v, 0, n * sizeof(vec3_soa));
	#pragma acc enter data copyin(v[0:n])
	return v;
}

static void dump_vecs(const char *name, vec3_soa *v, int n, int parity, const char *meta)
{
	#pragma acc update host(v[0:n])
	const int64_t rec = nsites_of(parity) * 6;
	if(devinfo.myrank == 0 && !(gout = (double *) realloc(gout, n * rec * sizeof(double)))) die("alloc");
	for(int i = 0; i < n; i++){
		pack_vec(&v[i], parity, gbuf);
		if(devinfo.myrank == 0) memcpy(gout + i * rec, gbuf, rec * sizeof(double));
	}
	write_fields(name, OSPREF_KIND_VEC, parity, n, gout, meta);
}

static void dump_link(const char *name, su3_soa *u, int reconstruct, const char *meta)
{
	pack_link(u, reconstruct, gbuf);
	write_fields(name, OSPREF_KIND_LINK, OSPREF_PAR_ALL, 1, gbuf, meta);
}

static void dump_tamat(const char *name, tamat_soa *f, const char *meta)
{
	pack_tamat(f, gbuf);
	write_fields(name, OSPREF_KIND_LINK, OSPREF_PAR_ALL, 1, gbuf, meta);
}

static double max_abs_diff_tamat(const tamat_soa *a, const tamat_soa *b)
{
	double m = 0;
	for(int k = 0; k < 8; k++) for(int i = 0; i < sizeh; i++){
		double d = cabs(a[k].c01[i] - b[k].c01[i]);
		d = fmax(d, cabs(a[k].c02[i] - b[k].c02[i]));
		d = fmax(d, cabs(a[k].c12[i] - b[k].c12[i]));
		d = fmax(d, fabs(a[k].ic00[i] - b[k].ic00[i]));
		d = fmax(d, fabs(a[k].ic11[i] - b[k].ic11[i]));
		m = fmax(m, d);
	}
#ifdef MULTIDEVICE
	MPI_Allreduce(MPI_IN_PLACE, &m, 1, MPI_DOUBLE, MPI_MAX, devinfo.mpi_comm);
#endif
	return m;
}

static char *approx_json(const RationalApprox *a, char *s, size_t n)
{
	size_t l = snprintf(s, n, "{\"exponent\": \"%d/%d\", \"order\": %d, \"a0\": %.17g, \"a\": [", a->exponent_num,
	                    a->exponent_den, a->approx_order, a->RA_a0);
	for(int i = 0; i < a->approx_order; i++) l += snprintf(s + l, n - l, "%s%.17g", i ? ", " : "", a->RA_a[i]);
	l += snprintf(s + l, n - l, "], \"b\": [");
	for(int i = 0; i < a->approx_order; i++) l += snprintf(s + l, n - l, "%s%.17g", i ? ", " : "", a->RA_b[i]);
	snprintf(s + l, n - l, "], \"lambda_min\": %.17g, \"lambda_max\": %.17g, \"error\": %.6g}", a->lambda_min,
	         a->lambda_max, a->error);
	return s;
}

int main(int argc, char **argv)
{
#ifdef MULTIDEVICE
	pre_init_multidev1D(&devinfo);
#else
	devinfo.myrank = 0; devinfo.nranks = 1; devinfo.myrank_world = 0; devinfo.replica_idx = 0;
#endif
	if(argc < 4) die("usage: dump_reference <input> <conf> <outdir> [--seed N] [--res R] [--gauge-only]");
	double res = 1e-12;
	int gauge_only = 0;
	for(int i = 4; i < argc; i++){
		if(!strcmp(argv[i], "--seed") && i + 1 < argc) gseed = strtoull(argv[++i], NULL, 10);
		else if(!strcmp(argv[i], "--res") && i + 1 < argc) res = atof(argv[++i]);
		else if(!strcmp(argv[i], "--gauge-only")) gauge_only = 1;
		else die("unknown option");
	}
	snprintf(outdir, sizeof(outdir), "%s", argv[3]);

	if(set_global_vars_and_fermions_from_input_file(argv[1])) die("input file reading failed");
#ifdef MULTIDEVICE
	init_multidev1D(&devinfo);
#endif
	verbosity_lv = 1;
	debug_settings.save_diagnostics = 0;        // no md_diagnostics side effects
	debug_settings.md_dbg_print_max_count = 0;
	pdims[0] = geom_par.gnx; pdims[1] = geom_par.gny; pdims[2] = geom_par.gnz; pdims[3] = geom_par.gnt;
	gvol = (int64_t) pdims[0] * pdims[1] * pdims[2] * pdims[3];
	if(gvol != (int64_t) GL_N0 * GL_N1 * GL_N2 * GL_N3) die("input geometry does not match the build");
	if(devinfo.myrank == 0) mkdir(outdir, 0775);

#ifndef __GNUC__
#ifdef MULTIDEVICE
	select_init_acc_device(acc_device_nvidia, (devinfo.single_dev_choice + devinfo.myrank_world) % devinfo.proc_per_node);
#else
	select_init_acc_device(acc_device_nvidia, devinfo.single_dev_choice);
#endif
#endif
	if(init_ferm_params(fermions_parameters)) die("init_ferm_params failed (rational approximation files?)");
	#pragma acc enter data copyin(fermions_parameters[0:alloc_info.NDiffFlavs])
	mem_alloc_core();
	mem_alloc_extended();
	if(inverter_tricks.useMixedPrecision || md_parameters.singlePrecMD) mem_alloc_core_f();
	if(md_parameters.singlePrecMD) mem_alloc_extended_f();
	gl_stout_rho = act_params.stout_rho;
	gl_topo_rho = act_params.topo_rho;
	#pragma acc enter data copyin(gl_stout_rho)
	#pragma acc enter data copyin(gl_topo_rho)
	compute_nnp_and_nnm_openacc();
	#pragma acc enter data copyin(nnp_openacc)
	#pragma acc enter data copyin(nnm_openacc)
	init_all_u1_phases(backfield_parameters, fermions_parameters);
	#pragma acc update device(u1_back_phases[0:8*alloc_info.NDiffFlavs])
	#pragma acc update device(mag_obs_re[0:8*alloc_info.NDiffFlavs])
	#pragma acc update device(mag_obs_im[0:8*alloc_info.NDiffFlavs])
	if(inverter_tricks.useMixedPrecision || md_parameters.singlePrecMD){
		#pragma acc update device(u1_back_phases_f[0:8*alloc_info.NDiffFlavs])
	}
	initialize_md_global_variables(md_parameters);

	if(read_conf_wrapper(conf_acc, argv[2], &conf_id_iter, debug_settings.use_ildg)) die("cannot read the conf");
	#pragma acc update device(conf_acc[0:8])

	const int nflav = alloc_info.NDiffFlavs;
	const int max_cg = md_parameters.max_cg_iterations;
	if(devinfo.myrank == 0 && !(gbuf = (double *) malloc(gvol * 72 * sizeof(double)))) die("alloc");
	if(devinfo.myrank != 0 && !(gbuf = (double *) malloc(gvol * 72 * sizeof(double)))) die("alloc");
	char meta[16384], tmp[8192];

	const double plaq = calc_plaquette_soloopenacc(conf_acc, aux_conf_acc, local_sums);
	const double rect = calc_rettangolo_soloopenacc(conf_acc, aux_conf_acc, local_sums);
	sum_append("{\n\"tool\": \"tests/reference/dump_reference.c\", \"format\": \"OSPREF1\",\n"
	           "\"commit_of_build\": \"%s\", \"action_type\": \"%s\", \"nranks\": %d, \"loc_dims_logical\": [%d,%d,%d,%d],\n"
	           "\"dims_xyzt\": [%d,%d,%d,%d], \"maps_xyzt_to_logical\": [%d,%d,%d,%d],\n"
	           "\"conf_file\": \"%s\", \"conf_id\": %d, \"beta\": %.17g, \"c0\": %.17g, \"c1\": %.17g,\n"
	           "\"sum_ReTr_plaq\": %.17g, \"plaquette_ReTr_over_3_avg\": %.17g, \"sum_ReTr_rect\": %.17g,\n"
	           "\"stout_steps\": %d, \"stout_rho\": %.17g, \"seed\": %llu, \"res\": %.3g,\n",
	           XSTR(COMMIT_HASH), ACTION_NAME, devinfo.nranks, LOC_N0, LOC_N1, LOC_N2, LOC_N3,
	           pdims[0], pdims[1], pdims[2], pdims[3], geom_par.xmap, geom_par.ymap, geom_par.zmap, geom_par.tmap,
	           argv[2], conf_id_iter, act_params.beta, (double) C_ZERO, (double) C_ONE,
	           plaq, plaq / gvol / 18.0, rect, act_params.stout_steps, act_params.stout_rho,
	           (unsigned long long) gseed, res);
	if(devinfo.myrank == 0) printf("conf %s: plaquette %.17g  rect %.17g\n", argv[2], plaq / gvol / 18.0, rect);

	// ---- 1. thin and smeared links, phases
	#pragma acc update host(conf_acc[0:8])
	dump_link("conf_thin", conf_acc, 1, "\"what\": \"thin links U as read (row 2 rebuilt as conj(r0 x r1))\"");
	su3_soa *V = conf_acc;
#ifdef STOUT_FERMIONS
	if(act_params.stout_steps > 0){
		fermion_smearing_wrapper(conf_acc, gstout_conf_acc_arr);
		V = &gstout_conf_acc_arr[8 * (act_params.stout_steps - 1)];
	}
#endif
	#pragma acc update host(V[0:8])
	snprintf(meta, sizeof(meta), "\"what\": \"links V seen by the fermion matrix: %d %s steps rho %.6g of U, no phases (row 2 rebuilt)\"",
	         act_params.stout_steps, act_params.hex_smearing ? "HEX" : "stout", act_params.stout_rho);
	dump_link("conf_smeared", V, 1, meta);
	gconf_as_fermionmatrix = V;

	// ---- gauge force on the thin links
	{
		tamat_soa *fg;
		if(posix_memalign((void **) &fg, ALIGN, 8 * sizeof(tamat_soa))) die("alloc");
		#pragma acc enter data create(fg[0:8])
		set_tamat_soa_to_zero(fg);
		calc_ipdot_gauge_soloopenacc(conf_acc, glocal_staples, fg);
		#pragma acc update host(fg[0:8])
		snprintf(meta, sizeof(meta), "\"what\": \"gauge force F_G = TA(U*S), S = c0*plaquette + c1*rectangle staples (ipdot_gauge.c); beta/3 NOT included; "
		         "MD kick H <- H + i*h*lambda_k*(beta/3)*F_G\", \"action_type\": \"%s\", \"c0\": %.17g, \"c1\": %.17g",
		         ACTION_NAME, (double) C_ZERO, (double) C_ONE);
		dump_tamat("gauge_force", fg, meta);
	}
	sum_append("\"flavours\": [");
	for(int f = 0; f < nflav; f++){
		ferm_param *fp = &fermions_parameters[f];
		sum_append("%s{\"name\": \"%s\", \"mass\": %.17g, \"degeneracy\": %d, \"pseudofermions\": %d, \"charge\": %.17g, "
		           "\"mu_over_pi_T\": %.17g, \"first_ps\": %d}", f ? ", " : "", fp->name, fp->ferm_mass, fp->degeneracy,
		           fp->number_of_ps, fp->ferm_charge, fp->ferm_im_chem_pot, fp->index_of_the_first_ps);
		pack_phases(fp->phases, gbuf);
		snprintf(meta, sizeof(meta), "\"what\": \"phase angle theta_mu(x) [rad] of flavour %s: effective link = exp(i theta) V; "
		         "staggered eta, antiperiodic t BC, imaginary mu, background U(1) (backfield.c)\", \"flavour\": \"%s\", "
		         "\"charge\": %.17g, \"mu_over_pi_T\": %.17g", fp->name, fp->name, fp->ferm_charge, fp->ferm_im_chem_pot);
		char nm[64]; snprintf(nm, sizeof(nm), "phases_%s", fp->name);
		write_fields(nm, OSPREF_KIND_LREAL, OSPREF_PAR_ALL, 1, gbuf, meta);
	}
	sum_append("],\n\"background\": {\"ex\": %g, \"ey\": %g, \"ez\": %g, \"bx\": %g, \"by\": %g, \"bz\": %g},\n",
	           backfield_parameters.ex, backfield_parameters.ey, backfield_parameters.ez,
	           backfield_parameters.bx, backfield_parameters.by, backfield_parameters.bz);
	if(gauge_only){
		sum_append("\"gauge_only\": 1\n}\n");
		goto finish;
	}

	{
		// ---- 2. D_oe chi, D_eo psi
		vec3_soa *chi = new_vec(1), *psi = new_vec(1), *out = new_vec(1), *tmp1 = new_vec(1), *X = new_vec(MAX_APPROX_ORDER);
		fill_seeded(chi, 0, 1); fill_seeded(psi, 1, 2);
		#pragma acc update device(chi[0:1], psi[0:1])
		dump_vecs("src_chi_even", chi, 1, OSPREF_PAR_EVEN, "\"what\": \"seeded Gaussian source chi on even sites (stream 1)\", \"stream\": 1");
		dump_vecs("src_psi_odd", psi, 1, OSPREF_PAR_ODD, "\"what\": \"seeded Gaussian psi on odd sites (stream 2)\", \"stream\": 2");
		for(int f = 0; f < nflav; f++){
			ferm_param *fp = &fermions_parameters[f];
			char nm[64];
			acc_Doe(V, out, chi, fp->phases);
			snprintf(nm, sizeof(nm), "Doe_chi_%s", fp->name);
			snprintf(meta, sizeof(meta), "\"what\": \"D_oe chi (odd sites), OSP acc_Doe: (D psi)(x) = 1/2 sum_mu [e^{i th_mu(x)} V_mu(x) psi(x+mu) - e^{-i th_mu(x-mu)} V_mu(x-mu)^dag psi(x-mu)]\", \"flavour\": \"%s\"", fp->name);
			dump_vecs(nm, out, 1, OSPREF_PAR_ODD, meta);
			acc_Deo(V, out, psi, fp->phases);
			snprintf(nm, sizeof(nm), "Deo_psi_%s", fp->name);
			snprintf(meta, sizeof(meta), "\"what\": \"D_eo psi (even sites), same normalisation as Doe\", \"flavour\": \"%s\"", fp->name);
			dump_vecs(nm, out, 1, OSPREF_PAR_EVEN, meta);
			fermion_matrix_multiplication(V, out, chi, tmp1, fp);
			snprintf(nm, sizeof(nm), "M_chi_%s", fp->name);
			snprintf(meta, sizeof(meta), "\"what\": \"M chi = m^2 chi - D_eo D_oe chi (even sites), fermion_matrix_multiplication\", \"flavour\": \"%s\", \"mass\": %.17g", fp->name, fp->ferm_mass);
			dump_vecs(nm, out, 1, OSPREF_PAR_EVEN, meta);
		}

		// ---- 3. multishift solves for the MD and the Metropolis (last inversion) approximations
		sum_append("\"multishift\": [");
		int first = 1;
		for(int f = 0; f < nflav; f++){
			ferm_param *fp = &fermions_parameters[f];
			// power method from a seeded start vector (stream 3), then max rounded UP to 4 significant digits
			// so that 1-rank and N-rank runs use identical shifts
			fill_seeded(kloc_p, 0, 3); fill_seeded(kloc_s, 0, 4);
			#pragma acc update device(kloc_p[0:1], kloc_s[0:1])
			double mm[2];
			find_min_max_eigenvalue_soloopenacc(V, fp, kloc_r, kloc_h, kloc_p, kloc_s, mm);
			const double lmax_pm = mm[1];
			const double sc = pow(10.0, floor(log10(mm[1])) - 3);
			mm[1] = ceil(mm[1] / sc) * sc;
			for(int which = 0; which < 2; which++){
				RationalApprox *mother = which ? &fp->approx_li_mother : &fp->approx_md_mother;
				RationalApprox *ra = which ? &fp->approx_li : &fp->approx_md;
				rescale_rational_approximation(mother, ra, mm);
				#pragma acc update device(ra[0:1])
				const int n = ra->approx_order;
				int cg = 0;
				for(int i = 0; i < n; i++) set_vec3_soa_to_zero(&X[i]);
				int st = multishift_invert(V, fp, ra, X, chi, res, kloc_r, kloc_h, kloc_s, kloc_p, k_p_shiftferm, max_cg, &cg);
				// true residuals |chi - (M + b_i) X_i| / |chi|
				const double n2 = l2norm2_global(chi);
				char rs[4096]; size_t rl = 0; double worst = 0;
				for(int i = 0; i < n; i++){
					fermion_matrix_multiplication_shifted(V, out, &X[i], tmp1, fp, ra->RA_b[i]);
					combine_in1_minus_in2(chi, out, tmp1);
					const double r = sqrt(l2norm2_global(tmp1) / n2);
					worst = fmax(worst, r);
					rl += snprintf(rs + rl, sizeof(rs) - rl, "%s%.3e", i ? ", " : "", r);
				}
				char nm[64];
				snprintf(nm, sizeof(nm), "multishift_%s_%s", fp->name, which ? "metro" : "md");
				snprintf(meta, sizeof(meta), "\"what\": \"X_i = (M + b_i)^-1 chi, i = 0..order-1 (field i = shift i), CG-M multishift_invert, M = m^2 - D_eo D_oe\", "
				         "\"flavour\": \"%s\", \"approx\": \"%s\", \"rational_approx\": %s, \"lambda_max_power_method\": %.17g, \"minmax_used\": [%.17g, %.17g], "
				         "\"cg_iterations\": %d, \"status\": %d, \"target_rel_residual\": %.3g, \"true_rel_residuals\": [%s]",
				         fp->name, which ? "approx_li (Metropolis)" : "approx_md", approx_json(ra, tmp, sizeof(tmp)),
				         lmax_pm, mm[0], mm[1], cg, st, res, rs);
				dump_vecs(nm, X, n, OSPREF_PAR_EVEN, meta);
				recombine_shifted_vec3_to_vec3(X, chi, out, ra);
				snprintf(nm, sizeof(nm), "ratapprox_%s_%s", fp->name, which ? "metro" : "md");
				snprintf(meta, sizeof(meta), "\"what\": \"r(M) chi = a0 chi + sum_i a_i X_i (recombine_shifted_vec3_to_vec3)\", \"flavour\": \"%s\", \"approx\": \"%s\"",
				         fp->name, which ? "approx_li" : "approx_md");
				dump_vecs(nm, out, 1, OSPREF_PAR_EVEN, meta);
				sum_append("%s{\"flavour\": \"%s\", \"approx\": \"%s\", \"order\": %d, \"cg\": %d, \"max_true_rel_residual\": %.3e}",
				           first ? "" : ", ", fp->name, which ? "metro" : "md", n, cg, worst);
				first = 0;
				if(devinfo.myrank == 0) printf("flavour %s %s: order %d, CG %d, max true rel residual %.3e\n", fp->name, which ? "metro" : "md", n, cg, worst);
			}
		}
		sum_append("],\n");

		// ---- 4. fermion force for seeded pseudofermions (streams 10 + ps), MD approximation, res
		for(int ps = 0; ps < alloc_info.NPS_tot; ps++) fill_seeded(&ferm_chi_acc[ps], 0, 10 + ps);
		#pragma acc update device(ferm_chi_acc[0:alloc_info.NPS_tot])
		dump_vecs("force_pseudofermions", ferm_chi_acc, alloc_info.NPS_tot, OSPREF_PAR_EVEN,
		          "\"what\": \"pseudofermion fields chi_k used for the force (field k = stream 10+k), flavour f uses fields first_ps..first_ps+pseudofermions-1\"");
		inverter_package ip;
		setup_inverter_package_sp(&ip, conf_acc_f, k_p_shiftferm_f, alloc_info.maxApproxOrder, kloc_r_f, kloc_h_f, kloc_s_f, kloc_p_f, aux1_f);
		setup_inverter_package_dp(&ip, V, k_p_shiftferm, alloc_info.maxApproxOrder, kloc_r, kloc_h, kloc_s, kloc_p);
		// same sequence as fermion_force_soloopenacc (OpenAcc/fermion_force.c:167-307), with dumps in between
		su3_soa *gl3 = auxbis_conf_acc, *taux = aux_conf_acc;
		set_su3_soa_to_zero(gl3);
		for(int f = 0; f < nflav; f++){
			ferm_param *fp = &fermions_parameters[f];
			set_su3_soa_to_zero(taux);
			for(int k = 0; k < fp->number_of_ps; k++){
				inverter_multishift_wrapper(ip, fp, &fp->approx_md, ferm_shiftmulti_acc, &ferm_chi_acc[fp->index_of_the_first_ps + k],
				                            res, max_cg, CONVERGENCE_NONCRITICAL);
				ker_openacc_compute_fermion_force(V, taux, ferm_shiftmulti_acc, ip.loc_s, ip.loc_h, fp);
			}
			multiply_backfield_times_force(fp, taux, gl3);
		}
		#pragma acc update host(gl3[0:8])
		dump_link("sigma_prime", gl3, 0, "\"what\": \"Sigma' = dS_f/dV: sum over flavours of exp(i theta) * O (outer products of the MD-approximation solutions, "
		          "fermion_force_utilities.c), GL(3), all 9 entries, before the stout chain rule\"");
#ifdef STOUT_FERMIONS
		if(act_params.hex_smearing){
			if(act_params.stout_steps > 0) hex_sigma_prime_to_sigma(conf_acc, gstout_conf_acc_arr, gl3, taux);
		}else{
			for(int lvl = act_params.stout_steps; lvl > 1; lvl--)
				compute_sigma_from_sigma_prime_backinto_sigma_prime(gl3, aux_th, aux_ta, &gstout_conf_acc_arr[8 * (lvl - 2)], taux, 0);
			if(act_params.stout_steps > 0)
				compute_sigma_from_sigma_prime_backinto_sigma_prime(gl3, aux_th, aux_ta, conf_acc, taux, 0);
		}
#endif
		#pragma acc update host(gl3[0:8])
		dump_link("sigma", gl3, 0, "\"what\": \"Sigma = dS_f/dU after the stout chain rule (fermion_force.c:275-299), GL(3), all 9 entries\"");
		tamat_soa *ff, *ff2;
		if(posix_memalign((void **) &ff, ALIGN, 8 * sizeof(tamat_soa)) || posix_memalign((void **) &ff2, ALIGN, 8 * sizeof(tamat_soa))) die("alloc");
		#pragma acc enter data create(ff[0:8], ff2[0:8])
		set_tamat_soa_to_zero(ff);
		multiply_conf_times_force_and_take_ta_nophase(conf_acc, gl3, ff);
		#pragma acc update host(ff[0:8])
		// the real thing, for comparison
		fermion_force_soloopenacc(conf_acc,
#ifdef STOUT_FERMIONS
		                          gstout_conf_acc_arr,
#endif
		                          auxbis_conf_acc, ff2, fermions_parameters, nflav, ferm_chi_acc, res, aux_conf_acc,
		                          ferm_shiftmulti_acc, ip, max_cg);
		#pragma acc update host(ff2[0:8])
		const double dff = max_abs_diff_tamat(ff, ff2);
		snprintf(meta, sizeof(meta), "\"what\": \"fermion force F_F = -TA(U*Sigma) (multiply_conf_times_force_and_take_ta_nophase), MD approximation, "
		         "pseudofermions force_pseudofermions; MD kick H <- H + i*eps*lambda_k*F_F\", \"max_abs_diff_vs_fermion_force_soloopenacc\": %.3e", dff);
		dump_tamat("fermion_force", ff, meta);
		sum_append("\"fermion_force_check_vs_fermion_force_soloopenacc\": %.3e,\n", dff);
		if(devinfo.myrank == 0) printf("fermion force: replica vs fermion_force_soloopenacc max |diff| %.3e\n", dff);
		sum_append("\"gauge_only\": 0\n}\n");
	}

finish:
	if(devinfo.myrank == 0){
		char path[1300];
		snprintf(path, sizeof(path), "%s/summary.json", outdir);
		FILE *fp = fopen(path, "w");
		if(fp){ fputs(summary, fp); fclose(fp); }
		printf("dump_reference: done, %s\n", outdir);
	}
#ifdef MULTIDEVICE
	MPI_Barrier(devinfo.mpi_comm);
	MPI_Finalize();
#endif
	return 0;
}
