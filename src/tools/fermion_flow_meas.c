// Offline measurement of flowed staggered quark bilinears.
// For each configuration, flavour, source and flow time it writes
//   A(t) = (K xi)^dag (K phi_p)                 phi = M^-1 xi
//   B(t) = (K xi)^dag D_{p,1-p}[V_t] (K phi_{1-p})
// where xi lives on the sites of parity p only. See doc/fermion_flow_meas.md.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <dirent.h>
#include <unistd.h>
#include <sys/stat.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>

#include "../Include/common_defines.h"
#include "../Include/debug.h"
#include "../Include/fermion_parameters.h"
#include "../Include/inverter_tricks.h"
#include "../Include/montecarlo_parameters.h"
#include "../Include/setting_file_parser.h"
#include "../Meas/ferm_meas.h"
#include "../OpenAcc/action.h"
#include "../OpenAcc/alloc_settings.h"
#include "../OpenAcc/alloc_vars.h"
#include "../OpenAcc/backfield_parameters.h"
#include "../OpenAcc/deviceinit.h"
#include "../OpenAcc/fermion_flow.h"
#include "../OpenAcc/fermionic_utilities.h"
#include "../OpenAcc/float_double_conv.h"
#include "../OpenAcc/geometry.h"
#include "../OpenAcc/gradient_flow.h"
#include "../OpenAcc/inverter_package.h"
#include "../OpenAcc/io.h"
#include "../OpenAcc/md_parameters.h"
#include "../OpenAcc/random_assignement.h"
#include "../OpenAcc/sp_alloc_vars.h"
#include "../OpenAcc/stouting.h"
#include "../OpenAcc/hex_smearing.h"
#include "../OpenAcc/su3_measurements.h"
#include "../Rand/random.h"
#include "../Mpi/multidev.h"

#ifndef __GNUC__
#include "openacc.h"
#endif

#ifdef MULTIDEVICE
#include <mpi.h>
#endif

#define ALIGN 128

int conf_id_iter;
int verbosity_lv;

static void ffm_exit(int code)
{
#ifdef MULTIDEVICE
	if(code) MPI_Abort(MPI_COMM_WORLD, code);
	MPI_Finalize();
#endif
	exit(code);
}

static double walltime_now_s(void)
{
	struct timeval tv;
	gettimeofday(&tv, NULL);
	return (double)tv.tv_sec + 1.0e-6 * (double)tv.tv_usec;
}

/* Configuration list, as in tools/gradflow_test.c */
typedef struct conf_entry_t { long long id; char *name; } conf_entry;

static long long parse_conf_id_from_name(const char *fname)
{
	const char *dot = strrchr(fname, '.');
	if(!dot || !dot[1]) return -1;
	char *endp = NULL;
	errno = 0;
	long long v = strtoll(dot + 1, &endp, 10);
	if(errno != 0 || endp == dot + 1 || (endp && *endp != '\0')) return -1;
	return v;
}

static int starts_with(const char *s, const char *prefix)
{
	if(!prefix || !*prefix) return 1;
	return strncmp(s, prefix, strlen(prefix)) == 0;
}

static char *path_join2(const char *dir, const char *name)
{
	if(!dir || !*dir || strcmp(dir, ".") == 0) return strdup(name);
	const size_t dl = strlen(dir);
	const size_t nl = strlen(name);
	const int need_slash = (dl > 0 && dir[dl - 1] != '/');
	const size_t out_len = dl + (need_slash ? 1 : 0) + nl + 1;
	char *out = (char *)malloc(out_len);
	if(!out) return NULL;
	if(need_slash) snprintf(out, out_len, "%s/%s", dir, name);
	else           snprintf(out, out_len, "%s%s",  dir, name);
	return out;
}

static int path_is_regular_file(const char *path)
{
	struct stat st;
	if(stat(path, &st) != 0) return 0;
	return S_ISREG(st.st_mode);
}

static int path_is_dir(const char *path)
{
	struct stat st;
	if(stat(path, &st) != 0) return 0;
	return S_ISDIR(st.st_mode);
}

static int cmp_conf_entry_by_id(const void *a, const void *b)
{
	const conf_entry *A = (const conf_entry *)a;
	const conf_entry *B = (const conf_entry *)b;
	if(A->id < B->id) return -1;
	if(A->id > B->id) return  1;
	return strcmp(A->name, B->name);
}

static void free_conf_list(conf_entry *list, int n)
{
	if(!list) return;
	for(int i = 0; i < n; i++) free(list[i].name);
	free(list);
}

static int list_confs_in_dir(const char *dirpath, const char *prefix,
                             conf_entry **out_list, int *out_n)
{
	*out_list = NULL; *out_n = 0;
	DIR *dir = opendir(dirpath);
	if(!dir) return 1;
	int cap = 128, n = 0;
	conf_entry *list = (conf_entry *)calloc((size_t)cap, sizeof(*list));
	if(!list) { closedir(dir); return 1; }
	struct dirent *de = NULL;
	while((de = readdir(dir)) != NULL) {
		const char *name = de->d_name;
		if(name[0] == '.') continue;
		if(!starts_with(name, prefix)) continue;
		if(de->d_type != DT_REG && de->d_type != DT_LNK && de->d_type != DT_UNKNOWN) continue; // links: checked by stat below
		char *fullpath = path_join2(dirpath, name);
		if(!fullpath) { free_conf_list(list, n); closedir(dir); return 1; }
		if(!path_is_regular_file(fullpath)) { free(fullpath); continue; }
		long long id = parse_conf_id_from_name(name);
		if(id < 0) { free(fullpath); continue; }
		if(n == cap) {
			cap *= 2;
			conf_entry *tmp = (conf_entry *)realloc(list, (size_t)cap * sizeof(*list));
			if(!tmp) { free(fullpath); free_conf_list(list, n); closedir(dir); return 1; }
			list = tmp;
		}
		list[n].id = id; list[n].name = fullpath; n++;
	}
	closedir(dir);
	if(n == 0) { free(list); list = NULL; }
	else qsort(list, (size_t)n, sizeof(*list), cmp_conf_entry_by_id);
	*out_list = list; *out_n = n;
	return 0;
}

// file, directory, or [dir/]prefix
static int build_conf_list(const char *what, conf_entry **list, int *nlist)
{
	*list = NULL; *nlist = 0;
	if(path_is_regular_file(what)) {
		*list = (conf_entry *)calloc(1, sizeof(conf_entry));
		if(!*list) return 1;
		(*list)[0].name = strdup(what);
		(*list)[0].id = parse_conf_id_from_name(what);
		*nlist = 1;
		return 0;
	}
	if(path_is_dir(what)) return list_confs_in_dir(what, "", list, nlist);

	const char *slash = strrchr(what, '/');
	if(!slash) return list_confs_in_dir(".", what, list, nlist);
	const size_t dir_len = (size_t)(slash - what);
	char *dir_buf = (char *)malloc(dir_len + 1);
	if(!dir_buf) return 1;
	memcpy(dir_buf, what, dir_len);
	dir_buf[dir_len] = '\0';
	int ret = list_confs_in_dir(dir_len == 0 ? "/" : dir_buf, slash + 1, list, nlist);
	free(dir_buf);
	return ret;
}

/* Run options */
typedef enum { CONF_NONE = -1, CONF_FILES, CONF_COLD, CONF_RANDOM } conf_mode_t;
typedef enum { NOISE_Z2, NOISE_GAUSS } noise_t;
enum { PAR_EVEN = 1, PAR_ODD = 2, PAR_BOTH = 3 };

typedef struct ffm_opts_t {
	const char *setfile;
	double dt;
	int nsteps;
	int meas_every;

	conf_mode_t conf_mode;
	const char *conf_what;
	double random_eps;
	int use_ildg;
	int conf_stride;

	int nsrc;
	int batch;
	int parities;
	noise_t noise;
	int point;          // 1 if point source
	int point_xyzt[4];  // physical x y z t
	int point_color;
	long seed;
	double res;
	int max_cg;
	const char *out_file;
	int verbosity;
	int flow_from_stout; // 1: gauge flow, quark flow and D_t start from the stouted links of the action
	int ps_corr;         // > 0: Goldstone pseudoscalar correlator mode (no flow), number of wall sources per conf
	int ps_tastes;       // with ps_corr: also the non-Goldstone pions (local and 1-link operators)
	long gauge_transform;// > 0: random gauge transformation of every conf (test), seed
} ffm_opts;

// one source = (index, parity)
typedef struct ffm_source_t { int index; int parity; } ffm_source;

static void print_usage(const char *prog)
{
	fprintf(stderr,
		"USAGE:\n"
		"  %s <input.set> <dt> <nsteps> <meas_every> (--conf <file|dir|prefix> | --cold | --random-conf <eps>) [options]\n"
		"\n"
		"  Fixed-step RK3 flow of gauge and quark fields: nsteps steps of size dt.\n"
		"  Measures at step 0, every meas_every steps, and at the last step.\n"
		"  Masses, phases, stout smearing and solver settings come from <input.set>.\n"
		"\n"
		"Gauge field:\n"
		"  --conf <what>        conf file, directory, or [dir/]prefix (files named prefix.<id>)\n"
		"  --cold               unit gauge field (conf_id 0)\n"
		"  --random-conf <eps>  random gauge field generate_Conf_cold(eps) (conf_id 0)\n"
		"  --ildg <0|1>         file format (default: UseILDG of input file)\n"
		"  --conf-stride <N>    use every N-th conf of the sorted list (default 1)\n"
		"Sources:\n"
		"  --nsrc <N>           noise sources per parity (default 1)\n"
		"  --parity <even|odd|both>  sublattice of the sources (default even)\n"
		"  --noise <z2|gauss>   noise type (default z2)\n"
		"  --point <x> <y> <z> <t> <c>  single point source at physical site (x,y,z,t), colour c;\n"
		"                       the parity is that of the site; --nsrc/--parity/--noise ignored\n"
		"  --seed <S>           RNG seed (rank r uses S+r; default Seed of input file)\n"
		"  --batch <N>          sources flowed together (default all); conf restored between batches\n"
		"Solver:\n"
		"  --res <r>            CG residue (default residue_metro of input file)\n"
		"  --maxcg <N>          max CG iterations (default MaxCGIterations of input file)\n"
		"Flow:\n"
		"  --flow-from-stout    start the flow from the stouted links of the action (StoutSteps, StoutRho)\n"
		"                       instead of the thin links; D_t then acts on the flowed stouted links\n"
		"Pseudoscalar correlator mode (no flow; dt/nsteps/meas_every are ignored; single rank):\n"
		"  --ps-corr <N>        Goldstone (gamma5 x xi5) correlator C(dt) from N Z2 wall sources per conf\n"
		"                       (one-end trick, both parities of slice t0); with --point, from that point source\n"
		"  --ps-tastes          with --ps-corr, also the non-Goldstone pions, one extra CG each:\n"
		"                       g4g5 x xi4xi5 (local, class A), g5 x xikxi5 (1-link, class A), g4g5 x xixj (1-link, class T)\n"
		"  --gauge-transform <S> random gauge transformation of each conf with seed S (test; identity on the --point site)\n"
		"Other:\n"
		"  --out <file>         output file (default fermion_flow_meas.dat)\n"
		"  -v <lvl>             verbosity (default VerbosityLv of input file)\n",
		prog);
}

static int parse_options(int argc, char **argv, ffm_opts *o)
{
	memset(o, 0, sizeof(*o));
	o->conf_mode = CONF_NONE;
	o->use_ildg = -1;
	o->conf_stride = 1;
	o->nsrc = 1;
	o->batch = 0;
	o->parities = PAR_EVEN;
	o->noise = NOISE_Z2;
	o->seed = -1;
	o->res = -1.0;
	o->max_cg = -1;
	o->out_file = "fermion_flow_meas.dat";
	o->verbosity = -1;

	if(argc < 5) return 1;
	o->setfile    = argv[1];
	o->dt         = atof(argv[2]);
	o->nsteps     = atoi(argv[3]);
	o->meas_every = atoi(argv[4]);

	for(int i = 5; i < argc; i++){
#define NEED(n) if(i + (n) >= argc){ fprintf(stderr, "Missing argument for %s\n", argv[i]); return 1; }
		if(!strcmp(argv[i], "--conf"))            { NEED(1); o->conf_mode = CONF_FILES; o->conf_what = argv[++i]; }
		else if(!strcmp(argv[i], "--cold"))       { o->conf_mode = CONF_COLD; }
		else if(!strcmp(argv[i], "--random-conf")){ NEED(1); o->conf_mode = CONF_RANDOM; o->random_eps = atof(argv[++i]); }
		else if(!strcmp(argv[i], "--ildg"))       { NEED(1); o->use_ildg = atoi(argv[++i]); }
		else if(!strcmp(argv[i], "--conf-stride")){ NEED(1); o->conf_stride = atoi(argv[++i]); }
		else if(!strcmp(argv[i], "--nsrc"))       { NEED(1); o->nsrc = atoi(argv[++i]); }
		else if(!strcmp(argv[i], "--batch"))      { NEED(1); o->batch = atoi(argv[++i]); }
		else if(!strcmp(argv[i], "--parity"))     { NEED(1); i++;
			if(!strcmp(argv[i], "even"))      o->parities = PAR_EVEN;
			else if(!strcmp(argv[i], "odd"))  o->parities = PAR_ODD;
			else if(!strcmp(argv[i], "both")) o->parities = PAR_BOTH;
			else { fprintf(stderr, "Unknown parity %s\n", argv[i]); return 1; } }
		else if(!strcmp(argv[i], "--noise"))      { NEED(1); i++;
			if(!strcmp(argv[i], "z2"))         o->noise = NOISE_Z2;
			else if(!strcmp(argv[i], "gauss")) o->noise = NOISE_GAUSS;
			else { fprintf(stderr, "Unknown noise %s\n", argv[i]); return 1; } }
		else if(!strcmp(argv[i], "--point"))      { NEED(5); o->point = 1;
			for(int k = 0; k < 4; k++) o->point_xyzt[k] = atoi(argv[++i]);
			o->point_color = atoi(argv[++i]); }
		else if(!strcmp(argv[i], "--seed"))       { NEED(1); o->seed = atol(argv[++i]); }
		else if(!strcmp(argv[i], "--res"))        { NEED(1); o->res = atof(argv[++i]); }
		else if(!strcmp(argv[i], "--maxcg"))      { NEED(1); o->max_cg = atoi(argv[++i]); }
		else if(!strcmp(argv[i], "--out"))        { NEED(1); o->out_file = argv[++i]; }
		else if(!strcmp(argv[i], "-v"))           { NEED(1); o->verbosity = atoi(argv[++i]); }
		else if(!strcmp(argv[i], "--flow-from-stout")) { o->flow_from_stout = 1; }
		else if(!strcmp(argv[i], "--ps-corr"))    { NEED(1); o->ps_corr = atoi(argv[++i]); }
		else if(!strcmp(argv[i], "--ps-tastes"))  { o->ps_tastes = 1; }
		else if(!strcmp(argv[i], "--gauge-transform")) { NEED(1); o->gauge_transform = atol(argv[++i]); }
		else { fprintf(stderr, "Unknown option: %s\n", argv[i]); return 1; }
#undef NEED
	}

	if(o->dt <= 0.0 || o->nsteps < 0 || o->meas_every <= 0){
		fprintf(stderr, "ERROR: need dt > 0, nsteps >= 0, meas_every > 0.\n");
		return 1;
	}
	if(o->conf_mode == CONF_NONE){
		fprintf(stderr, "ERROR: one of --conf, --cold, --random-conf is required.\n");
		return 1;
	}
	if(o->nsrc <= 0 || o->batch < 0 || o->conf_stride <= 0){
		fprintf(stderr, "ERROR: need nsrc > 0, batch >= 0, conf-stride > 0.\n");
		return 1;
	}
	if(o->ps_tastes && !o->ps_corr){
		fprintf(stderr, "ERROR: --ps-tastes needs --ps-corr.\n");
		return 1;
	}
	if(o->point && (o->point_color < 0 || o->point_color > 2)){
		fprintf(stderr, "ERROR: point source colour must be 0, 1 or 2.\n");
		return 1;
	}
	return 0;
}

/* Point source: physical (x,y,z,t) -> owner rank, local+halo index, parity */
typedef struct ffm_site_t { int owner; int idxh; int parity; } ffm_site;

static int locate_site(const int xyzt[4], ffm_site *s)
{
	const int gn[4] = {geom_par.gnx, geom_par.gny, geom_par.gnz, geom_par.gnt};
	const int map[4] = {geom_par.xmap, geom_par.ymap, geom_par.zmap, geom_par.tmap};
	int g[4]; // global logical coordinates d0..d3
	for(int k = 0; k < 4; k++){
		if(xyzt[k] < 0 || xyzt[k] >= gn[k]) return 1;
		g[map[k]] = xyzt[k];
	}
	s->owner = g[3] / LOC_N3;
	const int l3 = g[3] - s->owner * LOC_N3 + D3_HALO;
	s->idxh = snum_acc(g[0], g[1], g[2], l3);
	s->parity = (g[0] + g[1] + g[2] + l3) & 0x1;
	return 0;
}

/* Draws the source of one entry on the host and copies it to the device */
static void make_source(vec3_soa *xi, const ffm_opts *o, const ffm_site *site)
{
	memset(xi, 0, sizeof(vec3_soa));
	if(o->point){
		if(devinfo.myrank == site->owner){
			if(0 == o->point_color) xi->c0[site->idxh] = 1.0;
			if(1 == o->point_color) xi->c1[site->idxh] = 1.0;
			if(2 == o->point_color) xi->c2[site->idxh] = 1.0;
		}
	}else if(NOISE_Z2 == o->noise) generate_vec3_soa_z2noise(xi);
	else generate_vec3_soa_gauss(xi);
	#pragma acc update device(xi[0:1])
	fermflow_vec_borders(xi);
}

static void write_header(FILE *fp, const ffm_opts *o, int nlist,
                         const ffm_site *site, long seed, double res, int max_cg)
{
	fprintf(fp, "# fermion_flow_meas  (OpenStaPLE)\n");
	fprintf(fp, "# lattice (x y z t) = %d %d %d %d   map (x y z t -> d) = %d %d %d %d   NRANKS_D3 = %d\n",
	        geom_par.gnx, geom_par.gny, geom_par.gnz, geom_par.gnt,
	        geom_par.xmap, geom_par.ymap, geom_par.zmap, geom_par.tmap, NRANKS_D3);
	fprintf(fp, "# gauge action %s, gauge flow: fixed-step RK3 gradflow_wilson_RKstep\n",
	        (ACTION_TYPE == TLSM) ? "TLSM" : "WILSON");
	fprintf(fp, "# dt = %.10g  nsteps = %d  meas_every = %d  t_max = %.10g\n",
	        o->dt, o->nsteps, o->meas_every, o->dt * o->nsteps);
	fprintf(fp, "# inversion: stout_steps = %d  stout_rho = %.10g  res = %.3e  max_cg = %d  mixed_precision = %d\n",
	        act_params.stout_steps, act_params.stout_rho, res, max_cg,
	        inverter_tricks.useMixedPrecision);
	if(o->conf_mode == CONF_FILES)
		fprintf(fp, "# gauge field: %s (%d files, stride %d, ildg %d)\n",
		        o->conf_what, nlist, o->conf_stride, o->use_ildg);
	else if(o->conf_mode == CONF_COLD) fprintf(fp, "# gauge field: cold (unit links)\n");
	else fprintf(fp, "# gauge field: random, generate_Conf_cold eps = %g\n", o->random_eps);
	if(o->point)
		fprintf(fp, "# source: point at (x y z t) = %d %d %d %d colour %d (parity %d)\n",
		        o->point_xyzt[0], o->point_xyzt[1], o->point_xyzt[2], o->point_xyzt[3],
		        o->point_color, site->parity);
	else
		fprintf(fp, "# source: %s noise, nsrc = %d per parity, parities = %s, seed = %ld (+rank)\n",
		        (o->noise == NOISE_Z2) ? "z2" : "gauss", o->nsrc,
		        (o->parities == PAR_EVEN) ? "even" : (o->parities == PAR_ODD) ? "odd" : "both", seed);
	for(int f = 0; f < alloc_info.NDiffFlavs; f++)
		fprintf(fp, "# flavour %d: name %s mass %.10g degeneracy %d charge %g MuOverPiT %g\n",
		        f, fermions_parameters[f].name, fermions_parameters[f].ferm_mass,
		        fermions_parameters[f].degeneracy, fermions_parameters[f].ferm_charge,
		        fermions_parameters[f].ferm_im_chem_pot);
	fprintf(fp, "# p = parity of the source sublattice: 0 = sites where (m^2 - Deo Doe) acts (acc_Deo output), 1 = the others\n");
	fprintf(fp, "# phi = M^-1 xi with M = D + m (operator of the action, stouted links, t = 0);\n");
	if(o->flow_from_stout){
		fprintf(fp, "# flow start: stouted links of the action (stout_steps = %d, stout_rho = %.10g), not the thin links\n",
		        act_params.stout_steps, act_params.stout_rho);
		fprintf(fp, "# K = quark flow with the two-link Laplacian; D_t = acc_Deo (p=0) or acc_Doe (p=1) on the flowed stouted links.\n");
	}else
		fprintf(fp, "# K = quark flow with the two-link Laplacian; D_t = acc_Deo (p=0) or acc_Doe (p=1) on the unsmeared flowed links.\n");
	if(o->ps_corr){
		fprintf(fp, "# MODE --ps-corr: Goldstone pseudoscalar (gamma5 x xi5) correlator, no flow. phi = M^-1 eta;\n");
		fprintf(fp, "# eta = %s; C(dt) = sum_{x: t(x) = t0+dt mod T} sum_c |phi_c(x)|^2 (zero momentum, one-end trick).\n",
		        o->point ? "the point source" : "real Z2 (+-1) per colour on every site of slice t0, both parities");
		if(o->ps_tastes){
			fprintf(fp, "# --ps-tastes: C_O(dt) = sum_{x: t(x) = t0+dt} phi(x) eps(x) Re[psi2(x)^dag (S psi1)(x)], psi1 = M^-1 eta,\n");
			fprintf(fp, "#   psi2 = M^-1 [eps S (phi eta)], phi(x) = 1/4 tr[Gamma_x^dag gamma_S Gamma_{x+Delta} gamma_T^dag] (made real),\n");
			fprintf(fp, "#   S = 1 (local) or the symmetric 1-link shift (S v)(x) = [U_k(x) v(x+k) + U_k(x-k)^dag v(x-k)]/2 on the links of the operator.\n");
			fprintf(fp, "#   Noise average: zero-momentum correlator of the operator O = gamma_S x xi_T (and of its oscillating partner).\n");
			fprintf(fp, "#   C_A0 = g4g5 x xi4xi5 (local); C_A1 = g5 x xikxi5, C_T1 = g4g5 x xixj (1-link along k), averaged over k = x,y,z.\n");
			fprintf(fp, "#   With phi = eps (Goldstone) this definition gives exactly C.\n");
			fprintf(fp, "#conf_id flav mass src t0 dt C C_A0 C_A1 C_T1\n");
		}else
			fprintf(fp, "#conf_id flav mass src t0 dt C\n");
	}else{
		fprintf(fp, "# A = (K xi)^dag (K phi_p)      B = (K xi)^dag D_t (K phi_{1-p})      sums over the whole lattice, no normalization.\n");
		fprintf(fp, "# plaq = plaquette of the flowed field, normalized as plaq/(GL_SIZE*6*3).\n");
		fprintf(fp, "#conf_id flav mass src p step t ReA ImA ReB ImB plaq\n");
	}
	fflush(fp);
}

/* --ps-corr: Goldstone pseudoscalar correlator with the one-end trick, single rank (NRANKS_D3 = 1).
   For each source: eta on the sites of slice t0 (real Z2 per colour, both parities) or the --point source;
   (phi_e, phi_o) = M^-1 (eta_e, eta_o) with the operator of the action (one CG on the even kernel, eo_inversion);
   C(dt) = sum over the sites of slice t0 + dt and over colours of |phi|^2. Its noise average is
   sum_{x in slice t0+dt, y in slice t0} |M^-1(x,y)|^2, the zero-momentum gamma5 x xi5 correlator.
   The wall noise uses its own xorshift generator, seeded by (seed, conf_id, source): reproducible, and independent of
   the noise of the flow measurements. t0 is spread over the lattice by conf_id and the source index. */
static unsigned long long ps_rng;
static double ps_z2(void)
{
	ps_rng ^= ps_rng << 13; ps_rng ^= ps_rng >> 7; ps_rng ^= ps_rng << 17;
	return (ps_rng >> 63) ? 1.0 : -1.0;
}

/* --gauge-transform (test, single rank): U_c(x) -> G(x) U_c(x) G(x+c)^dag with random G, on the host conf.
   G = 1 on the point-source site, so that point-source correlators are unchanged configuration by configuration. */
static void random_gauge_transform(su3_soa *u, long gseed, const ffm_site *point_site)
{
	static const int ldim[4] = {LOC_N0, LOC_N1, LOC_N2, LOC_N3};
	su3_soa *g = NULL;
	if(posix_memalign((void **)&g, ALIGN, 2*sizeof(su3_soa))){ fprintf(stderr, "ERROR: allocation\n"); exit(1); }
	initrand((unsigned long) gseed);
	for(int d3 = 0; d3 < LOC_N3; d3++) for(int d2 = 0; d2 < LOC_N2; d2++)
	for(int d1 = 0; d1 < LOC_N1; d1++) for(int d0 = 0; d0 < LOC_N0; d0++){
		const int p = (d0 + d1 + d2 + d3) & 1, i = snum_acc(d0, d1, d2, d3);
		single_su3 m;
		generate_random_su3(&m, 1.0);
		if(point_site && point_site->idxh == i && point_site->parity == p){
			memset(&m, 0, sizeof(m));
			m.comp[0][0] = m.comp[1][1] = m.comp[2][2] = 1.0;
		}
		single_su3_into_su3_soa(&g[p], i, &m);
	}
	for(int d3 = 0; d3 < LOC_N3; d3++) for(int d2 = 0; d2 < LOC_N2; d2++)
	for(int d1 = 0; d1 < LOC_N1; d1++) for(int d0 = 0; d0 < LOC_N0; d0++){
		const int d[4] = {d0, d1, d2, d3};
		const int p = (d0 + d1 + d2 + d3) & 1, i = snum_acc(d0, d1, d2, d3);
		for(int c = 0; c < 4; c++){
			int dn[4] = {d0, d1, d2, d3};
			dn[c] = (d[c] + 1) % ldim[c];
			const int in = snum_acc(dn[0], dn[1], dn[2], dn[3]);
			single_su3 gx, gy, uu, t, r;
			single_su3_from_su3_soa(&g[p], i, &gx);   rebuild3row(&gx);
			single_su3_from_su3_soa(&g[(1-p)], in, &gy); rebuild3row(&gy);
			single_su3_from_su3_soa(&u[2*c+p], i, &uu); rebuild3row(&uu);
			for(int a = 0; a < 3; a++) for(int b = 0; b < 3; b++){
				t.comp[a][b] = 0.0;
				for(int e = 0; e < 3; e++) t.comp[a][b] += gx.comp[a][e] * uu.comp[e][b];
			}
			for(int a = 0; a < 3; a++) for(int b = 0; b < 3; b++){
				r.comp[a][b] = 0.0;
				for(int e = 0; e < 3; e++) r.comp[a][b] += t.comp[a][e] * conj(gy.comp[b][e]);
			}
			single_su3_into_su3_soa(&u[2*c+p], i, &r);
		}
	}
	free(g);
}

/* --ps-tastes: non-Goldstone pion operators on time slices (single rank).
   Spin-taste phases from the trace formula
     phi_{S,T}(x) = 1/4 tr[Gamma_x^dag gamma_S Gamma_{x+Delta} gamma_T^dag],
     Gamma_x = g1^x g2^y g3^z g4^t, gamma_S = g1^S1 g2^S2 g3^S3 g4^S4, Delta = S + T mod 2,
   with 1,2,3,4 = x,y,z,t. With this ordering phi_{e_mu,0} = eta_mu, the staggered phases of the action
   (checked at start-up). For the operator O(t) = sum_{x in t} phi(x) chibar(x) (S chi)(x), S = 1 or the
   symmetric 1-link shift, Wick's theorem and G(y,x) = eps(x) eps(y) G(x,y)^dag give
     <O(t) O(t0)> = - sum_x phi(x) eps(x) E[ psi2(x)^dag (S psi1)(x) ],
     psi1 = M^-1 eta, psi2 = M^-1 [eps S (phi eta)], E = noise average.
   The overall sign is dropped, so that phi = eps (Goldstone) gives C. */
typedef struct { d_complex m[4][4]; } ps_g4;

static void ps_g4_mul(ps_g4 *out, const ps_g4 *a, const ps_g4 *b)
{
	ps_g4 r;
	for(int i = 0; i < 4; i++) for(int j = 0; j < 4; j++){
		r.m[i][j] = 0.0;
		for(int k = 0; k < 4; k++) r.m[i][j] += a->m[i][k] * b->m[k][j];
	}
	*out = r;
}

// g1^e1 g2^e2 g3^e3 g4^e4 (e mod 2), hermitian Euclidean gammas in the chiral representation
static void ps_gprod(ps_g4 *out, const int e[4])
{
	static ps_g4 g[4];
	static int init = 0;
	if(!init){
		const d_complex sig[3][2][2] = {{{0,1},{1,0}}, {{0,-I},{I,0}}, {{1,0},{0,-1}}};
		memset(g, 0, sizeof(g));
		for(int k = 0; k < 3; k++) for(int a = 0; a < 2; a++) for(int b = 0; b < 2; b++){
			g[k].m[a][2+b] = -I * sig[k][a][b];
			g[k].m[2+a][b] =  I * sig[k][a][b];
		}
		for(int a = 0; a < 2; a++){ g[3].m[a][2+a] = 1.0; g[3].m[2+a][a] = 1.0; }
		init = 1;
	}
	memset(out, 0, sizeof(*out));
	for(int i = 0; i < 4; i++) out->m[i][i] = 1.0;
	for(int mu = 0; mu < 4; mu++) if(e[mu] & 1) ps_g4_mul(out, out, &g[mu]);
}

// phi_{S,T}(x) for the 16 corners x of a hypercube, x = (x,y,z,t) mod 2, corner index x + 2y + 4z + 8t
static void ps_phase_table(const int S[4], const int T[4], d_complex phi[16])
{
	ps_g4 gs, gt, gx, gxd, a, b;
	ps_gprod(&gs, S);
	ps_gprod(&gt, T);
	for(int c = 0; c < 16; c++){
		int x[4], xd[4];
		for(int mu = 0; mu < 4; mu++){ x[mu] = (c >> mu) & 1; xd[mu] = (x[mu] + S[mu] + T[mu]) & 1; }
		ps_gprod(&gx, x);
		ps_gprod(&gxd, xd);
		// a = Gamma_x^dag gamma_S, b = Gamma_{x+Delta} gamma_T^dag
		ps_g4 gxdag, gtdag;
		for(int i = 0; i < 4; i++) for(int j = 0; j < 4; j++){
			gxdag.m[i][j] = conj(gx.m[j][i]);
			gtdag.m[i][j] = conj(gt.m[j][i]);
		}
		ps_g4_mul(&a, &gxdag, &gs);
		ps_g4_mul(&b, &gxd, &gtdag);
		d_complex tr = 0.0;
		for(int i = 0; i < 4; i++) for(int k = 0; k < 4; k++) tr += a.m[i][k] * b.m[k][i];
		phi[c] = 0.25 * tr;
	}
}

// real +-1 version of the table (the overall phase of an operator is irrelevant)
static void ps_real_phases(const int S[4], const int T[4], double phr[16])
{
	d_complex phi[16];
	ps_phase_table(S, T, phi);
	const d_complex norm = conj(phi[0]) / cabs(phi[0]);
	for(int c = 0; c < 16; c++){
		const d_complex v = phi[c] * norm;
		if(fabs(cabs(v) - 1.0) > 1e-12 || fabs(cimag(v)) > 1e-12){
			fprintf(stderr, "ERROR: spin-taste phase not +-1 (S=%d%d%d%d T=%d%d%d%d)\n",
			        S[0], S[1], S[2], S[3], T[0], T[1], T[2], T[3]);
			exit(1);
		}
		phr[c] = creal(v);
	}
}

// eta_mu of the action from the trace formula (S = e_mu, T = 0), up to a sign per mu
static int ps_check_eta(void)
{
	int bad = 0;
	for(int mu = 0; mu < 4; mu++){
		int S[4] = {0, 0, 0, 0}, T[4] = {0, 0, 0, 0};
		S[mu] = 1;
		double phr[16];
		ps_real_phases(S, T, phr);
		for(int c = 0; c < 16; c++){
			int sum = 0;
			for(int nu = 0; nu < mu; nu++) sum += (c >> nu) & 1;
			const double eta = (sum & 1) ? -1.0 : 1.0; // KSphase: eta_x=1, eta_y=(-1)^x, eta_z=(-1)^(x+y), eta_t=(-1)^(x+y+z)
			if(phr[c] != eta) bad = 1;
		}
	}
	return bad;
}

typedef struct { const char *name; int S[4]; int T[4]; int k; } ps_op; // k: -1 local, else 1-link along physical k

/* host-side helpers, single rank: local coordinates d[] = global ones, D3_HALO = 0 */
static inline int ps_par(const int d[4]) { return (d[0] + d[1] + d[2] + d[3]) & 1; }
static inline int ps_idx(const int d[4]) { return snum_acc(d[0], d[1], d[2], d[3]); }
static inline void ps_vget(const vec3_soa *ve, const vec3_soa *vo, const int d[4], d_complex v[3])
{
	const vec3_soa *p = ps_par(d) ? vo : ve;
	const int i = ps_idx(d);
	v[0] = p->c0[i]; v[1] = p->c1[i]; v[2] = p->c2[i];
}
static inline void ps_vset(vec3_soa *ve, vec3_soa *vo, const int d[4], const d_complex v[3])
{
	vec3_soa *p = ps_par(d) ? vo : ve;
	const int i = ps_idx(d);
	p->c0[i] = v[0]; p->c1[i] = v[1]; p->c2[i] = v[2];
}
// physical site coordinates (x,y,z,t) of the code site d
static inline void ps_phys(const int d[4], int x[4])
{
	x[0] = d[geom_par.xmap]; x[1] = d[geom_par.ymap]; x[2] = d[geom_par.zmap]; x[3] = d[geom_par.tmap];
}
static inline int ps_corner(const int d[4])
{
	int x[4];
	ps_phys(d, x);
	return (x[0] & 1) + 2*(x[1] & 1) + 4*(x[2] & 1) + 8*(x[3] & 1);
}
static const int ps_ldim[4] = {LOC_N0, LOC_N1, LOC_N2, LOC_N3};

// out(x) = [U_c(x) in(x+c) + U_c(x-c)^dag in(x-c)]/2, c = code direction of the physical direction k
static void ps_shift(const su3_soa *u, int k, const vec3_soa *ie, const vec3_soa *io, vec3_soa *oe, vec3_soa *oo)
{
	const int cmap[3] = {geom_par.xmap, geom_par.ymap, geom_par.zmap};
	const int c = cmap[k];
	for(int d3 = 0; d3 < LOC_N3; d3++) for(int d2 = 0; d2 < LOC_N2; d2++)
	for(int d1 = 0; d1 < LOC_N1; d1++) for(int d0 = 0; d0 < LOC_N0; d0++){
		const int d[4] = {d0, d1, d2, d3};
		int dp[4] = {d0, d1, d2, d3}, dm[4] = {d0, d1, d2, d3};
		dp[c] = (d[c] + 1) % ps_ldim[c];
		dm[c] = (d[c] - 1 + ps_ldim[c]) % ps_ldim[c];
		single_su3 U, Um;
		single_su3_from_su3_soa(&u[2*c + ps_par(d)], ps_idx(d), &U);   rebuild3row(&U);
		single_su3_from_su3_soa(&u[2*c + ps_par(dm)], ps_idx(dm), &Um); rebuild3row(&Um);
		d_complex vp[3], vm[3], r[3];
		ps_vget(ie, io, dp, vp);
		ps_vget(ie, io, dm, vm);
		for(int a = 0; a < 3; a++){
			r[a] = 0.0;
			for(int b = 0; b < 3; b++) r[a] += U.comp[a][b] * vp[b] + conj(Um.comp[b][a]) * vm[b];
			r[a] *= 0.5;
		}
		ps_vset(oe, oo, d, r);
	}
}

// C(dt) += w * sum_{x in t0+dt} phi eps Re[psi2^dag (S psi1)] for one operator; zeta = eps S(phi eta) is built in z
static void ps_taste_corr(const ps_op *op, const su3_soa *u_host, inverter_package ip, ferm_param *fp_flav,
                          double res, int max_cg, int t0, double w,
                          const vec3_soa *eta_e, const vec3_soa *eta_o,
                          const vec3_soa *psi1_e, const vec3_soa *psi1_o,
                          vec3_soa *z_e, vec3_soa *z_o, vec3_soa *w_e, vec3_soa *w_o,
                          vec3_soa *phi_e, vec3_soa *phi_o, vec3_soa *park_e, vec3_soa *park_o, double *C)
{
	const int T = geom_par.gnt;
	double phr[16];
	ps_real_phases(op->S, op->T, phr);
	// w = phi eta, z = eps S w
	for(int d3 = 0; d3 < LOC_N3; d3++) for(int d2 = 0; d2 < LOC_N2; d2++)
	for(int d1 = 0; d1 < LOC_N1; d1++) for(int d0 = 0; d0 < LOC_N0; d0++){
		const int d[4] = {d0, d1, d2, d3};
		d_complex v[3];
		ps_vget(eta_e, eta_o, d, v);
		const double ph = phr[ps_corner(d)];
		for(int a = 0; a < 3; a++) v[a] *= ph;
		ps_vset(w_e, w_o, d, v);
	}
	if(op->k >= 0) ps_shift(u_host, op->k, w_e, w_o, z_e, z_o);
	else{ memcpy(z_e, w_e, sizeof(vec3_soa)); memcpy(z_o, w_o, sizeof(vec3_soa)); }
	// eps = -1 on the odd sites (single rank: kernel parity = global parity)
	for(int i = 0; i < sizeh; i++){ z_o->c0[i] = -z_o->c0[i]; z_o->c1[i] = -z_o->c1[i]; z_o->c2[i] = -z_o->c2[i]; }
	#pragma acc update device(z_e[0:1])
	#pragma acc update device(z_o[0:1])
	eo_inversion(ip, fp_flav, res, max_cg, z_e, z_o, phi_e, phi_o, park_e, park_o);
	#pragma acc update self(phi_e[0:1])
	#pragma acc update self(phi_o[0:1])
	// S psi1 -> w (reused)
	const vec3_soa *sp_e = psi1_e, *sp_o = psi1_o;
	if(op->k >= 0){ ps_shift(u_host, op->k, psi1_e, psi1_o, w_e, w_o); sp_e = w_e; sp_o = w_o; }
	for(int d3 = 0; d3 < LOC_N3; d3++) for(int d2 = 0; d2 < LOC_N2; d2++)
	for(int d1 = 0; d1 < LOC_N1; d1++) for(int d0 = 0; d0 < LOC_N0; d0++){
		const int d[4] = {d0, d1, d2, d3};
		d_complex a2[3], a1[3];
		ps_vget(phi_e, phi_o, d, a2);
		ps_vget(sp_e, sp_o, d, a1);
		const double pe = phr[ps_corner(d)] * (ps_par(d) ? -1.0 : 1.0);
		double v = 0.0;
		for(int a = 0; a < 3; a++) v += creal(conj(a2[a]) * a1[a]);
		C[(d[geom_par.tmap] - t0 + T) % T] += w * pe * v;
	}
}

static void ps_correlators(const ffm_opts *o, const ffm_site *site, inverter_package ip, long long conf_id,
                           long seed, int nflav, double res, int max_cg, vec3_soa *eta_e, vec3_soa *eta_o,
                           vec3_soa *phi_e, vec3_soa *phi_o, vec3_soa *park_e, vec3_soa *park_o,
                           const su3_soa *u_host, FILE *fp)
{
	const int T = geom_par.gnt;
	const int nsrc = o->point ? 1 : o->ps_corr;
	double *C = (double *) malloc(T * sizeof(double));
	// --ps-tastes: operators and work space (z_e/z_o also on the device)
	static const ps_op ops[7] = {
		{"A0 g4g5 x xi4xi5", {1,1,1,0}, {1,1,1,0}, -1},
		{"A1 g5 x xixi5",    {1,1,1,1}, {0,1,1,1},  0},
		{"A1 g5 x xiyxi5",   {1,1,1,1}, {1,0,1,1},  1},
		{"A1 g5 x xizxi5",   {1,1,1,1}, {1,1,0,1},  2},
		{"T1 g4g5 x xyxz",   {1,1,1,0}, {0,1,1,0},  0},
		{"T1 g4g5 x xixxz",  {1,1,1,0}, {1,0,1,0},  1},
		{"T1 g4g5 x xixxy",  {1,1,1,0}, {1,1,0,0},  2}};
	static const int op_col[7] = {0, 1, 1, 1, 2, 2, 2};
	static const double op_w[7] = {1.0, 1.0/3, 1.0/3, 1.0/3, 1.0/3, 1.0/3, 1.0/3};
	double *Ct = NULL;
	vec3_soa *psi1_e = NULL, *psi1_o = NULL, *z_e = NULL, *z_o = NULL, *w_e = NULL, *w_o = NULL;
	if(o->ps_tastes){
		Ct = (double *) malloc(3 * T * sizeof(double));
		if(posix_memalign((void **)&psi1_e, ALIGN, sizeof(vec3_soa)) || posix_memalign((void **)&psi1_o, ALIGN, sizeof(vec3_soa)) ||
		   posix_memalign((void **)&z_e, ALIGN, sizeof(vec3_soa)) || posix_memalign((void **)&z_o, ALIGN, sizeof(vec3_soa)) ||
		   posix_memalign((void **)&w_e, ALIGN, sizeof(vec3_soa)) || posix_memalign((void **)&w_o, ALIGN, sizeof(vec3_soa))){
			fprintf(stderr, "ERROR: allocation of the --ps-tastes work space failed\n");
			exit(1);
		}
		memset(w_e, 0, sizeof(vec3_soa)); memset(w_o, 0, sizeof(vec3_soa));
		#pragma acc enter data create(z_e[0:1]) create(z_o[0:1])
	}
	for(int s = 0; s < nsrc; s++){
		int t0;
		memset(eta_e, 0, sizeof(vec3_soa)); memset(eta_o, 0, sizeof(vec3_soa));
		if(o->point){
			t0 = o->point_xyzt[3];
			vec3_soa *e = site->parity ? eta_o : eta_e;
			if(0 == o->point_color) e->c0[site->idxh] = 1.0;
			if(1 == o->point_color) e->c1[site->idxh] = 1.0;
			if(2 == o->point_color) e->c2[site->idxh] = 1.0;
		}else{
			ps_rng = ((unsigned long long) seed * 1000003ULL) ^ ((unsigned long long) conf_id * 7919ULL)
			         ^ ((unsigned long long) (s + 1) * 104729ULL) ^ 0x9E3779B97F4A7C15ULL;
			for(int k = 0; k < 8; k++) ps_z2();
			t0 = (int) (((conf_id % T) * 7 + (long long) s * T / nsrc) % T);
			for(int d3 = 0; d3 < LOC_N3; d3++) for(int d2 = 0; d2 < LOC_N2; d2++)
			for(int d1 = 0; d1 < LOC_N1; d1++) for(int d0 = 0; d0 < LOC_N0; d0++){
				const int d[4] = {d0, d1, d2, d3};
				if(d[geom_par.tmap] != t0) continue;
				const int l3 = d3 + D3_HALO;
				const int idxh = snum_acc(d0, d1, d2, l3);
				vec3_soa *e = ((d0 + d1 + d2 + l3) & 0x1) ? eta_o : eta_e;
				e->c0[idxh] = ps_z2(); e->c1[idxh] = ps_z2(); e->c2[idxh] = ps_z2();
			}
		}
		#pragma acc update device(eta_e[0:1])
		#pragma acc update device(eta_o[0:1])
		for(int f = 0; f < nflav; f++){
			eo_inversion(ip, &fermions_parameters[f], res, max_cg, eta_e, eta_o, phi_e, phi_o, park_e, park_o);
			#pragma acc update self(phi_e[0:1])
			#pragma acc update self(phi_o[0:1])
			for(int t = 0; t < T; t++) C[t] = 0.0;
			for(int d3 = 0; d3 < LOC_N3; d3++) for(int d2 = 0; d2 < LOC_N2; d2++)
			for(int d1 = 0; d1 < LOC_N1; d1++) for(int d0 = 0; d0 < LOC_N0; d0++){
				const int d[4] = {d0, d1, d2, d3};
				const int l3 = d3 + D3_HALO;
				const int idxh = snum_acc(d0, d1, d2, l3);
				const vec3_soa *p = ((d0 + d1 + d2 + l3) & 0x1) ? phi_o : phi_e;
				const double v = creal(p->c0[idxh] * conj(p->c0[idxh])) + creal(p->c1[idxh] * conj(p->c1[idxh]))
				               + creal(p->c2[idxh] * conj(p->c2[idxh]));
				C[(d[geom_par.tmap] - t0 + T) % T] += v;
			}
			if(o->ps_tastes){
				memcpy(psi1_e, phi_e, sizeof(vec3_soa));
				memcpy(psi1_o, phi_o, sizeof(vec3_soa));
				for(int i = 0; i < 3*T; i++) Ct[i] = 0.0;
				for(int iop = 0; iop < 7; iop++)
					ps_taste_corr(&ops[iop], u_host, ip, &fermions_parameters[f], res, max_cg, t0, op_w[iop],
					              eta_e, eta_o, psi1_e, psi1_o, z_e, z_o, w_e, w_o,
					              phi_e, phi_o, park_e, park_o, &Ct[op_col[iop]*T]);
			}
			if(0 == devinfo.myrank){
				for(int dt = 0; dt < T; dt++){
					fprintf(fp, "%lld %d %.10g %d %d %d %.16e", conf_id, f, fermions_parameters[f].ferm_mass,
					        s, t0, dt, C[dt]);
					if(o->ps_tastes) fprintf(fp, " %.16e %.16e %.16e", Ct[dt], Ct[T+dt], Ct[2*T+dt]);
					fprintf(fp, "\n");
				}
				fflush(fp);
			}
		}
	}
	free(C);
	if(o->ps_tastes){
		#pragma acc exit data delete(z_e) delete(z_o)
		free(Ct); free(psi1_e); free(psi1_o); free(z_e); free(z_o); free(w_e); free(w_o);
	}
}

int main(int argc, char **argv)
{
	ffm_opts o;

#ifdef MULTIDEVICE
	pre_init_multidev1D(&devinfo);
#else
	devinfo.myrank = 0;
	devinfo.nranks = 1;
	devinfo.myrank_world = 0;
	devinfo.replica_idx = 0;
#endif

	if(parse_options(argc, argv, &o)){
		if(0 == devinfo.myrank_world) print_usage(argv[0]);
		ffm_exit(1);
	}

	if(set_global_vars_and_fermions_from_input_file(o.setfile)){
		if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: failed reading %s\n", o.setfile);
		ffm_exit(1);
	}
#ifdef MULTIDEVICE
	init_multidev1D(&devinfo);
#endif
	verbosity_lv = (o.verbosity >= 0) ? o.verbosity : debug_settings.input_vbl;

	if(geom_par.gnx == 0 || geom_par.gny == 0 || geom_par.gnz == 0 || geom_par.gnt == 0){
		if(0 == devinfo.myrank_world)
			fprintf(stderr, "WARNING: geometry not in input file, using compile-time sizes and default mapping.\n");
		geom_par.gnx = GL_N0; geom_par.gny = GL_N1;
		geom_par.gnz = GL_N2; geom_par.gnt = GL_N3;
		geom_par.xmap = 0; geom_par.ymap = 1;
		geom_par.zmap = 2; geom_par.tmap = 3;
	}

	if(o.use_ildg < 0) o.use_ildg = debug_settings.use_ildg;
	const long seed = (o.seed >= 0) ? o.seed : (long) mc_params.seed;
	const double res = (o.res > 0.0) ? o.res : md_parameters.residue_metro;
	const int max_cg = (o.max_cg > 0) ? o.max_cg : md_parameters.max_cg_iterations;
	const int nflav = alloc_info.NDiffFlavs;
	if(nflav <= 0){
		if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: no flavours in input file.\n");
		ffm_exit(1);
	}
	for(int f = 0; f < nflav; f++) if(fermions_parameters[f].ferm_mass <= 0.0){
		if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: flavour %d has mass <= 0.\n", f);
		ffm_exit(1);
	}
#ifdef STOUT_FERMIONS
	if(o.flow_from_stout && act_params.stout_steps <= 0){
#else
	if(o.flow_from_stout){
#endif
		if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: --flow-from-stout needs stouted fermions (StoutSteps > 0).\n");
		ffm_exit(1);
	}
	if(o.ps_corr && NRANKS_D3 != 1){
		if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: --ps-corr is implemented for single-rank builds only.\n");
		ffm_exit(1);
	}
	if(o.gauge_transform > 0 && NRANKS_D3 != 1){
		if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: --gauge-transform is implemented for single-rank builds only.\n");
		ffm_exit(1);
	}
	if(o.ps_tastes){
		if(ps_check_eta()){
			fprintf(stderr, "ERROR: the trace formula does not reproduce the staggered phases eta_mu.\n");
			ffm_exit(1);
		}
		printf("--ps-tastes: spin-taste phases checked against eta_mu: OK\n");
	}

#ifndef __GNUC__
	acc_device_t my_device_type = acc_device_nvidia;
#ifdef MULTIDEVICE
	select_init_acc_device(my_device_type,
	                       (devinfo.single_dev_choice + devinfo.myrank_world) % devinfo.proc_per_node);
#else
	select_init_acc_device(my_device_type, devinfo.single_dev_choice);
#endif
#endif

	set_geom_glv(&geom_par);

	// Fermion sector, as in main.c, without the rational approximations
	// (init_ferm_params): no pseudofermion or multishift buffers are needed.
	#pragma acc enter data copyin(fermions_parameters[0:alloc_info.NDiffFlavs])
	mem_alloc_core();
	mem_alloc_extended();
	mem_alloc_core_f();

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
	if(inverter_tricks.useMixedPrecision){
		#pragma acc update device(u1_back_phases_f[0:8*alloc_info.NDiffFlavs])
	}

	initrand((unsigned long) (seed + devinfo.myrank_world));

	// sources
	ffm_site site = {0, 0, 0};
	int nsrc_tot;
	ffm_source *sources;
	if(o.point){
		if(locate_site(o.point_xyzt, &site)){
			if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: point source outside the lattice.\n");
			ffm_exit(1);
		}
		nsrc_tot = 1;
		sources = (ffm_source *) malloc(sizeof(ffm_source));
		sources[0].index = 0;
		sources[0].parity = site.parity;
	}else{
		const int npar = (o.parities == PAR_BOTH) ? 2 : 1;
		nsrc_tot = o.nsrc * npar;
		sources = (ffm_source *) malloc(nsrc_tot * sizeof(ffm_source));
		int k = 0;
		for(int i = 0; i < o.nsrc; i++){
			if(o.parities & PAR_EVEN){ sources[k].index = i; sources[k].parity = 0; k++; }
			if(o.parities & PAR_ODD) { sources[k].index = i; sources[k].parity = 1; k++; }
		}
	}
	const int batch = (o.batch > 0 && o.batch < nsrc_tot) ? o.batch : nsrc_tot;

	// conf list
	conf_entry *list = NULL;
	int nlist = 1;
	if(o.conf_mode == CONF_FILES){
		if(build_conf_list(o.conf_what, &list, &nlist) || nlist == 0){
			if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: no conf files found for %s\n", o.conf_what);
			ffm_exit(2);
		}
	}

	// gauge flow buffers
	gradflow_workspace ws;
	if(gradflow_ws_alloc(&ws)){
		if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: gradient flow workspace allocation failed.\n");
		ffm_exit(2);
	}
	su3_soa *W0 = NULL, *conf_unflowed = NULL;
	if(posix_memalign((void **)&W0, ALIGN, 8*sizeof(su3_soa)) ||
	   posix_memalign((void **)&conf_unflowed, ALIGN, 8*sizeof(su3_soa))){
		if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: gauge buffer allocation failed.\n");
		ffm_exit(2);
	}
	#pragma acc enter data create(W0[0:8]) create(conf_unflowed[0:8])

	// quark vectors: per batch entry s and flavour f, kvec[3*(f*batch+s)+{0,1,2}]
	// = K xi, K phi_p, K phi_{1-p}; xi[s] the source; inv[0..2] = zero, parking e/o
	fermflow_work fw;
	vec3_soa *xi = NULL, *kvec = NULL, *inv = NULL;
	const int nkvec = 3 * nflav * batch;
	if(fermflow_work_alloc(&fw) ||
	   posix_memalign((void **)&xi, ALIGN, batch*sizeof(vec3_soa)) ||
	   posix_memalign((void **)&kvec, ALIGN, nkvec*sizeof(vec3_soa)) ||
	   posix_memalign((void **)&inv, ALIGN, 3*sizeof(vec3_soa))){
		if(0 == devinfo.myrank_world) fprintf(stderr, "ERROR: quark vector allocation failed.\n");
		ffm_exit(2);
	}
	#pragma acc enter data create(xi[0:batch]) create(kvec[0:nkvec]) create(inv[0:3])
	for(int i = 0; i < nkvec; i++) set_vec3_soa_to_zero(&kvec[i]);
	for(int i = 0; i < 4; i++) set_vec3_soa_to_zero(&fw.buf[i]);
	for(int i = 0; i < 3; i++) set_vec3_soa_to_zero(&inv[i]);
	vec3_soa *zero = &inv[0];

	FILE *fp = NULL;
	if(0 == devinfo.myrank){
		printf("fermion_flow_meas: %d flavours, %d sources, batch %d, %d vec3_soa flowed per batch (%.1f MB per rank)\n",
		       nflav, nsrc_tot, batch, nkvec,
		       (nkvec + batch + 7) * (double)sizeof(vec3_soa) / 1048576.0);
		fp = fopen(o.out_file, "w");
		if(!fp){
			fprintf(stderr, "ERROR: cannot open %s: %s\n", o.out_file, strerror(errno));
			ffm_exit(2);
		}
		write_header(fp, &o, nlist, &site, seed, res, max_cg);
	}

	int processed = 0;
	for(int ic = 0; ic < nlist; ic += o.conf_stride){
		const double t_conf_start = walltime_now_s();
		long long conf_id = 0;

		if(o.conf_mode == CONF_FILES){
			int file_conf_id = 0;
			if(0 == devinfo.myrank) printf("\n=== Processing conf: %s ===\n", list[ic].name);
			if(read_conf_wrapper(conf_acc, list[ic].name, &file_conf_id, o.use_ildg)){
				if(0 == devinfo.myrank) fprintf(stderr, "ERROR: failed to read %s, skipping\n", list[ic].name);
				continue;
			}
			conf_id = (file_conf_id != 0) ? (long long)file_conf_id : list[ic].id;
		}else{
			generate_Conf_cold(conf_acc, (o.conf_mode == CONF_COLD) ? 0.0 : o.random_eps);
		}
		if(o.gauge_transform > 0) random_gauge_transform(conf_acc, o.gauge_transform, o.point ? &site : NULL);
		#pragma acc update device(conf_acc[0:8])
		fermflow_gauge_borders(conf_acc);
		fermflow_su3_soa_copy(conf_unflowed, conf_acc);

		if(o.ps_corr){
			// pseudoscalar correlator mode: inversions with the operator of the action, no flow
			su3_soa *conf_ps = conf_acc;
#ifdef STOUT_FERMIONS
			if(act_params.stout_steps > 0){
				fermion_smearing_wrapper(conf_acc,gstout_conf_acc_arr);
				conf_ps = &gstout_conf_acc_arr[8*(act_params.stout_steps-1)];
			}
#endif
			inverter_package ipp;
			setup_inverter_package_dp(&ipp, conf_ps, ferm_shiftmulti_acc, 1, kloc_r, kloc_h, kloc_s, kloc_p);
			if(inverter_tricks.useMixedPrecision){
				convert_double_to_float_su3_soa(conf_ps, conf_acc_f);
				setup_inverter_package_sp(&ipp, conf_acc_f, ferm_shiftmulti_acc_f, 1,
				                          kloc_r_f, kloc_h_f, kloc_s_f, kloc_p_f, aux1_f);
			}
			if(o.ps_tastes){
				#pragma acc update self(conf_ps[0:8])
			}
			ps_correlators(&o, &site, ipp, conf_id, seed, nflav, res, max_cg,
			               &xi[0], &kvec[0], &kvec[1], &kvec[2], &inv[1], &inv[2], conf_ps, fp);
			processed++;
			if(0 == devinfo.myrank)
				printf("conf_id %lld (ps-corr) done in %.2f s\n", conf_id, walltime_now_s() - t_conf_start);
			continue;
		}

		for(int b0 = 0; b0 < nsrc_tot; b0 += batch){
			const int nb = (b0 + batch <= nsrc_tot) ? batch : nsrc_tot - b0;
			if(b0 > 0) fermflow_su3_soa_copy(conf_acc, conf_unflowed);

			// inversions on the unflowed field, with the operator of the action
			su3_soa *conf_to_use = conf_acc;
#ifdef STOUT_FERMIONS
			if(act_params.stout_steps > 0){
				fermion_smearing_wrapper(conf_acc,gstout_conf_acc_arr);
				conf_to_use = &gstout_conf_acc_arr[8*(act_params.stout_steps-1)];
			}
#endif
			inverter_package ip;
			setup_inverter_package_dp(&ip, conf_to_use, ferm_shiftmulti_acc, 1,
			                          kloc_r, kloc_h, kloc_s, kloc_p);
			if(inverter_tricks.useMixedPrecision){
				convert_double_to_float_su3_soa(conf_to_use, conf_acc_f);
				setup_inverter_package_sp(&ip, conf_acc_f, ferm_shiftmulti_acc_f, 1,
				                          kloc_r_f, kloc_h_f, kloc_s_f, kloc_p_f, aux1_f);
			}

			for(int s = 0; s < nb; s++){
				const int p = sources[b0+s].parity;
				make_source(&xi[s], &o, &site);
				for(int f = 0; f < nflav; f++){
					vec3_soa *kxi   = &kvec[3*(f*batch+s)+0];
					vec3_soa *ksame = &kvec[3*(f*batch+s)+1];
					vec3_soa *kopp  = &kvec[3*(f*batch+s)+2];
					set_vec3_soa_to_zero(zero);
					// (out_e, out_o) = M^-1 (in_e, in_o), source on parity p only
					if(0 == p) eo_inversion(ip, &fermions_parameters[f], res, max_cg,
					                        &xi[s], zero, ksame, kopp, &inv[1], &inv[2]);
					else       eo_inversion(ip, &fermions_parameters[f], res, max_cg,
					                        zero, &xi[s], kopp, ksame, &inv[1], &inv[2]);
					fermflow_lincomb1(kxi, 1.0, &xi[s]);
					fermflow_vec_borders(ksame);
					fermflow_vec_borders(kopp);
				}
			}

			// --flow-from-stout: the flow starts from the links the propagator was computed on
			// (conf_unflowed keeps the thin links for the next batch)
			if(o.flow_from_stout){
				fermflow_su3_soa_copy(conf_acc, conf_to_use);
				fermflow_gauge_borders(conf_acc);
			}

			// flow, carrying all vectors of the batch along
			for(int step = 0; step <= o.nsteps; step++){
				if(step > 0){
					fermflow_gauge_RKstep(conf_acc, &ws, W0, o.dt);
					for(int f = 0; f < nflav; f++){
						const double_soa *ph = fermions_parameters[f].phases;
						for(int s = 0; s < nb; s++){
							const int p = sources[b0+s].parity;
							fermflow_quark_RKstep(&kvec[3*(f*batch+s)+0], W0, ws.W1, ws.W2, ph, o.dt, p, &fw);
							fermflow_quark_RKstep(&kvec[3*(f*batch+s)+1], W0, ws.W1, ws.W2, ph, o.dt, p, &fw);
							fermflow_quark_RKstep(&kvec[3*(f*batch+s)+2], W0, ws.W1, ws.W2, ph, o.dt, 1-p, &fw);
						}
					}
				}
				if(step % o.meas_every != 0 && step != o.nsteps) continue;

				fermflow_gauge_borders(conf_acc);
				const double plaq = calc_plaquette_soloopenacc(conf_acc, aux_conf_acc, local_sums)
					/ GL_SIZE / 6.0 / 3.0;
				const double t = step * o.dt;
				for(int f = 0; f < nflav; f++){
					for(int s = 0; s < nb; s++){
						const int p = sources[b0+s].parity;
						d_complex A, B;
						fermflow_contract(conf_acc, fermions_parameters[f].phases,
						                  &kvec[3*(f*batch+s)+0], &kvec[3*(f*batch+s)+1],
						                  &kvec[3*(f*batch+s)+2], p, &fw, &A, &B);
						if(0 == devinfo.myrank)
							fprintf(fp, "%lld %d %.10g %d %d %d %.10g %.16e %.16e %.16e %.16e %.16e\n",
							        conf_id, f, fermions_parameters[f].ferm_mass,
							        sources[b0+s].index, p, step, t,
							        creal(A), cimag(A), creal(B), cimag(B), plaq);
					}
				}
				if(0 == devinfo.myrank){
					fflush(fp);
					if(verbosity_lv > 1) printf("  step %d  t = %.6f  plaq = %.16f\n", step, t, plaq);
				}
			}
		}

		processed++;
		if(0 == devinfo.myrank)
			printf("conf_id %lld done in %.2f s\n", conf_id, walltime_now_s() - t_conf_start);
	}

	if(0 == devinfo.myrank){
		fclose(fp);
		printf("\nDone: processed %d configurations, output in %s\n", processed, o.out_file);
	}

	#pragma acc exit data delete(xi[0:batch]) delete(kvec[0:nkvec]) delete(inv[0:3])
	#pragma acc exit data delete(W0[0:8]) delete(conf_unflowed[0:8])
	free(xi); free(kvec); free(inv); free(W0); free(conf_unflowed); free(sources);
	fermflow_work_free(&fw);
	gradflow_ws_free(&ws);
	free_conf_list(list, nlist);

#ifdef MULTIDEVICE
	MPI_Finalize();
#endif
	return 0;
}
