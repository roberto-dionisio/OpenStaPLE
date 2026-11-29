// QUDA-only check of the OpenStaPLE -> QUDA mapping against the toolchain-independent reference data
// of tests/reference/ (format OSPREF1, README there). No OpenStaPLE kernel and no OpenACC is involved:
// the phased links e^{i theta} V are built on the host from conf_smeared + phases_<flav>, loaded with
// loadGaugeQuda (the production parameter set of src/Quda/quda_params.c), and QUDA's dslash, M and
// multishift CG are compared with OSP's results produced by the old (correct) nvhpc 20.9 stack.
//
// usage: [srun -n N] quda_ref_check <dataset dir, e.g. reference_data/L8_b3.750_charged/1r>
//                    [--sloppy 0|1|2] [--rdelta x] [--nrep n] [--verbosity 0..3] [--physical]
//   Lattice dimensions, physical->logical map and flavours come from summary.json. By default QUDA's
//   dimension order is OSP's logical order (as in production, src/Quda/quda_interface.c) and the
//   N ranks split logical d3 (comms grid 1x1x1xN); --physical uses x,y,z,t instead.
//
// Normalisations checked (docs/QUDA_SOLVER.md §4): dslashQuda = 2 D_OSP, MatQuda = 4 M_OSP,
// X_i(OSP) = 4 x_i(QUDA) with offset_i = 4 (m^2 + b_i).

#include <quda.h>
#include <mpi.h>
#include <complex.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>

#include "../Quda/quda_params.h"
#include "../Quda/quda_shim.h"
#include "../../tests/reference/osp_ref_format.h"

static int rank = 0, nranks = 1;
static MPI_Comm comm;
static int Xg[4];          // global dims, QUDA (logical) order
static int X[4];           // local dims
static int lmap[4];        // QUDA dim k <-> physical direction lmap[k] (0..3 = x,y,z,t)
static long volh;          // local sites per parity
static int nchecks = 0, nfail = 0;

static double wtime(void){ struct timeval t; gettimeofday(&t, NULL); return t.tv_sec + 1e-6 * t.tv_usec; }

static void die(const char * msg, const char * arg)
{
	fprintf(stderr, "rank %d: %s %s\n", rank, msg, arg ? arg : "");
	MPI_Abort(MPI_COMM_WORLD, 1);
}

static void report(const char * name, double value, double threshold)
{
	const int ok = (value <= threshold);
	nchecks++;
	if(!ok) nfail++;
	if(0 == rank) printf("  %-66s %12.4e (threshold %8.1e) %s\n", name, value, threshold, ok ? "PASS" : "FAIL");
}

// ---- minimal JSON helpers (the files are written by tests/reference/dump_reference.c) ----
static const char * json_find(const char * s, const char * key)
{
	char pat[128];
	snprintf(pat, sizeof(pat), "\"%s\":", key);
	const char * p = strstr(s, pat);
	return p ? p + strlen(pat) : NULL;
}
static int json_array(const char * s, const char * key, double * out, int maxn)
{
	const char * p = json_find(s, key);
	if(!p) return -1;
	while(*p && *p != '[') p++;
	if(!*p) return -1;
	p++;
	int n = 0;
	while(n < maxn){
		char * end;
		const double v = strtod(p, &end);
		if(end == p) break;
		out[n++] = v;
		p = end;
		while(*p == ' ' || *p == ',') p++;
		if(*p == ']') break;
	}
	return n;
}
static double json_number(const char * s, const char * key)
{
	const char * p = json_find(s, key);
	if(!p) return NAN;
	return strtod(p, NULL);
}

static char * read_text(const char * path)
{
	FILE * f = fopen(path, "r");
	if(!f) return NULL;
	fseek(f, 0, SEEK_END);
	long n = ftell(f);
	fseek(f, 0, SEEK_SET);
	char * s = (char *) malloc(n + 1);
	if(fread(s, 1, n, f) != (size_t) n){ fclose(f); free(s); return NULL; }
	s[n] = 0;
	fclose(f);
	return s;
}

typedef struct { ospref_header h; double * d; char * meta; } reffile;

static void ref_read(reffile * r, const char * dir, const char * name)
{
	char path[1024];
	snprintf(path, sizeof(path), "%s/%s.osp", dir, name);
	if(ospref_read(path, &r->h, &r->d, &r->meta)) die("cannot read", path);
}
static void ref_free(reffile * r){ free(r->d); free(r->meta); }

// physical coordinates of local QUDA site (l0..l3)
static void phys_coords(const int l[4], int p[4])
{
	int g[4] = {l[0], l[1], l[2], l[3] + rank * X[3]};
	for(int k = 0; k < 4; k++) p[lmap[k]] = g[k];
}

#define FOR_LOCAL_SITES for(int l3 = 0; l3 < X[3]; l3++) for(int l2 = 0; l2 < X[2]; l2++) \
		for(int l1 = 0; l1 < X[1]; l1++) for(int l0 = 0; l0 < X[0]; l0++)

static long xcb_of(const int l[4]){ return (l[0] + (long) X[0] * (l[1] + (long) X[1] * (l[2] + (long) X[2] * l[3]))) / 2; }

// QDP buffer of the phased links: gauge[k][(par*volh + x_cb)*18 + 2(3r+c) + reim]
static void build_gauge(double * g, const reffile * V, const reffile * th)
{
	FOR_LOCAL_SITES {
		const int l[4] = {l0, l1, l2, l3};
		int p[4];
		phys_coords(l, p);
		const int par = (l0 + l1 + l2 + l3) & 1;
		const long xcb = xcb_of(l);
		const double * v = V->d + ospref_offset(&V->h, 0, p[0], p[1], p[2], p[3]);
		const double * a = th->d + ospref_offset(&th->h, 0, p[0], p[1], p[2], p[3]);
		for(int k = 0; k < 4; k++){
			const int mu = lmap[k];
			const double complex ph = cos(a[mu]) + I * sin(a[mu]);
			double * dst = g + (size_t) k * 2 * volh * 18 + ((size_t) par * volh + xcb) * 18;
			for(int e = 0; e < 9; e++){
				const double complex u = ph * (v[mu*18 + 2*e] + I * v[mu*18 + 2*e + 1]);
				dst[2*e] = creal(u); dst[2*e+1] = cimag(u);
			}
		}
	}
}

// local single-parity spinor (QUDA_DIRAC_ORDER) from field f of a VEC file
static void build_vec(double complex * out, const reffile * r, int f, double scale)
{
	FOR_LOCAL_SITES {
		const int l[4] = {l0, l1, l2, l3};
		if(((l0 + l1 + l2 + l3) & 1) != r->h.parity) continue;
		int p[4];
		phys_coords(l, p);
		const double * s = r->d + ospref_offset(&r->h, f, p[0], p[1], p[2], p[3]);
		const long xcb = xcb_of(l);
		for(int c = 0; c < 3; c++) out[3*xcb + c] = scale * (s[2*c] + I * s[2*c+1]);
	}
}

static double norm2(const double complex * a)
{
	double s = 0;
	for(long i = 0; i < 3 * volh; i++) s += creal(a[i] * conj(a[i]));
	double t;
	MPI_Allreduce(&s, &t, 1, MPI_DOUBLE, MPI_SUM, comm);
	return t;
}
static double reldiff(const double complex * a, const double complex * b) // |a - b| / |b|
{
	double s = 0;
	for(long i = 0; i < 3 * volh; i++){ const double complex d = a[i] - b[i]; s += creal(d * conj(d)); }
	double t;
	MPI_Allreduce(&s, &t, 1, MPI_DOUBLE, MPI_SUM, comm);
	return sqrt(t / norm2(b));
}

// exported by libquda: quda::qudaDeviceSynchronize_ (include/quda_api.h:200), for timings
extern void _ZN4quda22qudaDeviceSynchronize_EPKcS1_S1_(const char *, const char *, const char *);
static void dev_sync(void){ _ZN4quda22qudaDeviceSynchronize_EPKcS1_S1_("ref_check", __FILE__, "0"); }

// QDP buffer of thin links (no phases), all 3 rows as stored in the file
static void build_thin_gauge(double * g, const reffile * U)
{
	FOR_LOCAL_SITES {
		const int l[4] = {l0, l1, l2, l3};
		int p[4];
		phys_coords(l, p);
		const int par = (l0 + l1 + l2 + l3) & 1;
		const long xcb = xcb_of(l);
		const double * v = U->d + ospref_offset(&U->h, 0, p[0], p[1], p[2], p[3]);
		for(int k = 0; k < 4; k++){
			const int mu = lmap[k];
			double * dst = g + (size_t) k * 2 * volh * 18 + ((size_t) par * volh + xcb) * 18;
			for(int e = 0; e < 18; e++) dst[e] = v[mu*18 + e];
		}
	}
}

// QUDA gauge force (plaquette + rectangle paths, c0/c1 of summary.json) vs gauge_force.osp, and timings
// of computeGaugeForceQuda / updateGaugeFieldQuda with resident fields, recon 18 and 12.
static void check_gauge_force(const char * dir, const char * summary, int nrep)
{
	const double c0 = json_number(summary, "c0"), c1 = json_number(summary, "c1");
	if(0 == rank) printf("\n==== gauge force: c0 = %.16g, c1 = %.16g ====\n", c0, c1);
	reffile U, F;
	ref_read(&U, dir, "conf_thin");
	ref_read(&F, dir, "gauge_force");
	double * gauge = malloc((size_t) 4 * 2 * volh * 18 * sizeof(double));
	double * mom = malloc((size_t) 4 * 2 * volh * 10 * sizeof(double));
	void * gptr[4], * mptr[4];
	for(int k = 0; k < 4; k++){
		gptr[k] = (void *) (gauge + (size_t) k * 2 * volh * 18);
		mptr[k] = (void *) (mom + (size_t) k * 2 * volh * 10);
	}
	build_thin_gauge(gauge, &U);
	int *** paths; int * lengths; double * coeffs;
	const int np = ospq_gauge_paths(c0, c1, &paths, &lengths, &coeffs);

	const QudaReconstructType recons[2] = {QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_12};
	for(int ir = 0; ir < 2; ir++){
		QudaGaugeParam gp;
		ospq_thin_gauge_param(&gp, X, recons[ir]);
		loadGaugeQuda((void *) gptr, &gp);
		// F = TA(U * sum c_p W_p): overwrite_mom, dt = -1, host output
		memset(mom, 0, (size_t) 4 * 2 * volh * 10 * sizeof(double));
		gp.use_resident_gauge = 1;
		gp.overwrite_mom = 1;
		gp.return_result_mom = 1;
		computeGaugeForceQuda((void *) mptr, NULL, paths, lengths, coeffs, np, 5, -1.0, &gp);
		double maxd = 0, maxf = 0;
		FOR_LOCAL_SITES {
			const int l[4] = {l0, l1, l2, l3};
			int p[4];
			phys_coords(l, p);
			const int par = (l0 + l1 + l2 + l3) & 1;
			const long xcb = xcb_of(l);
			const double * f = F.d + ospref_offset(&F.h, 0, p[0], p[1], p[2], p[3]);
			for(int k = 0; k < 4; k++){
				const double * m = mom + (size_t) k * 2 * volh * 10 + ((size_t) par * volh + xcb) * 10;
				// recon-10 unpack (include/gauge_field_order.h:1278-1290)
				double complex q[9];
				q[0] = I * m[6]; q[1] = m[0] + I * m[1]; q[2] = m[2] + I * m[3];
				q[3] = -m[0] + I * m[1]; q[4] = I * m[7]; q[5] = m[4] + I * m[5];
				q[6] = -m[2] + I * m[3]; q[7] = -m[4] + I * m[5]; q[8] = I * m[8];
				const double * r = f + lmap[k] * 18;
				for(int e = 0; e < 9; e++){
					const double d = cabs(q[e] - (r[2*e] + I * r[2*e+1]));
					if(d > maxd) maxd = d;
					if(cabs(q[e]) > maxf) maxf = cabs(q[e]);
				}
			}
		}
		double gmaxd, gmaxf;
		MPI_Allreduce(&maxd, &gmaxd, 1, MPI_DOUBLE, MPI_MAX, comm);
		MPI_Allreduce(&maxf, &gmaxf, 1, MPI_DOUBLE, MPI_MAX, comm);
		char lbl[160];
		snprintf(lbl, sizeof(lbl), "gauge force recon %d: max |F_quda - F_ref| (max |F| = %.3g)", (int) recons[ir], gmaxf);
		report(lbl, gmaxd, 1e-12);

		// timings with resident gauge and momentum
		memset(mom, 0, (size_t) 4 * 2 * volh * 10 * sizeof(double));
		QudaGaugeParam mp = gp;
		mp.use_resident_gauge = 0; mp.overwrite_mom = 0; mp.return_result_mom = 0; mp.make_resident_mom = 1;
		momResidentQuda((void *) mptr, &mp);
		gp.overwrite_mom = 0; gp.return_result_mom = 0; gp.use_resident_mom = 1; gp.make_resident_mom = 1;
		computeGaugeForceQuda(NULL, NULL, paths, lengths, coeffs, np, 5, 1e-3, &gp); // tuning
		dev_sync();
		double t0 = wtime();
		for(int r = 0; r < nrep; r++) computeGaugeForceQuda(NULL, NULL, paths, lengths, coeffs, np, 5, 1e-3, &gp);
		dev_sync();
		const double tf = (wtime() - t0) / nrep;
		QudaGaugeParam up = gp;
		up.use_resident_gauge = 1; up.use_resident_mom = 1; up.make_resident_gauge = 1; up.make_resident_mom = 1;
		up.return_result_gauge = 0;
		updateGaugeFieldQuda(NULL, NULL, 1e-3, 0, 1, &up); // tuning
		dev_sync();
		t0 = wtime();
		for(int r = 0; r < nrep; r++) updateGaugeFieldQuda(NULL, NULL, 1e-3, 0, 1, &up);
		dev_sync();
		const double tu = (wtime() - t0) / nrep;
		QudaGaugeParam ap = gp;
		ap.use_resident_mom = 1; ap.make_resident_mom = 1;
		t0 = wtime();
		double act = 0;
		for(int r = 0; r < nrep; r++) act = momActionQuda(NULL, &ap);
		const double ta = (wtime() - t0) / nrep;
		t0 = wtime();
		for(int r = 0; r < nrep; r++) loadGaugeQuda((void *) gptr, &gp);
		dev_sync();
		const double tl = (wtime() - t0) / nrep;
		if(0 == rank)
			printf("  timing recon %2d: computeGaugeForceQuda %.3f ms, updateGaugeFieldQuda %.3f ms, momActionQuda %.3f ms (S = %.6g), "
						 "loadGaugeQuda from host %.3f ms\n", (int) recons[ir], 1e3 * tf, 1e3 * tu, 1e3 * ta, act, 1e3 * tl);
		mp.make_resident_mom = 0; mp.return_result_mom = 1;
		momResidentQuda((void *) mptr, &mp); // free the resident momentum
	}
	ospq_free_gauge_paths(paths, lengths, coeffs, np);
	free(gauge); free(mom);
	ref_free(&U); ref_free(&F);
}

int main(int argc, char ** argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	MPI_Init(&argc, &argv);
	comm = MPI_COMM_WORLD;
	MPI_Comm_rank(comm, &rank);
	MPI_Comm_size(comm, &nranks);
	if(argc < 2){ if(0 == rank) printf("usage: %s <refdir> [--sloppy 0|1|2] [--rdelta x] [--nrep n] [--verbosity v] [--physical]\n", argv[0]); MPI_Finalize(); return 1; }
	const char * dir = argv[1];
	int sloppy_code = 0, nrep = 1, verb = 1, physical = 0, gauge_only = 0, no_gauge = 0, do_sigma = 0;
	double rdelta = 0.1;
	for(int i = 2; i < argc; i++){
		if(!strcmp(argv[i], "--sloppy") && i + 1 < argc) sloppy_code = atoi(argv[++i]);
		else if(!strcmp(argv[i], "--rdelta") && i + 1 < argc) rdelta = atof(argv[++i]);
		else if(!strcmp(argv[i], "--nrep") && i + 1 < argc) nrep = atoi(argv[++i]);
		else if(!strcmp(argv[i], "--verbosity") && i + 1 < argc) verb = atoi(argv[++i]);
		else if(!strcmp(argv[i], "--physical")) physical = 1;
		else if(!strcmp(argv[i], "--gauge-only")) gauge_only = 1;
		else if(!strcmp(argv[i], "--no-gauge")) no_gauge = 1;
		else if(!strcmp(argv[i], "--sigma")) do_sigma = 1;
		else die("unknown option", argv[i]);
	}
	const QudaPrecision sloppy = sloppy_code == 1 ? QUDA_SINGLE_PRECISION : sloppy_code == 2 ? QUDA_HALF_PRECISION : QUDA_DOUBLE_PRECISION;
	const QudaVerbosity qverb = verb <= 0 ? QUDA_SILENT : verb == 1 ? QUDA_SUMMARIZE : verb == 2 ? QUDA_VERBOSE : QUDA_DEBUG_VERBOSE;

	// ---- geometry from summary.json ----
	char path[1024];
	snprintf(path, sizeof(path), "%s/summary.json", dir);
	char * summary = read_text(path);
	if(!summary) die("cannot read", path);
	double dims[4], maps[4];
	if(json_array(summary, "dims_xyzt", dims, 4) != 4 || json_array(summary, "maps_xyzt_to_logical", maps, 4) != 4)
		die("summary.json: dims_xyzt / maps_xyzt_to_logical not found", path);
	for(int p = 0; p < 4; p++) lmap[physical ? p : (int) maps[p]] = p;
	for(int k = 0; k < 4; k++) Xg[k] = (int) dims[lmap[k]];
	if(Xg[3] % nranks) die("global extent of the split dimension not divisible by the number of ranks", NULL);
	for(int k = 0; k < 4; k++) X[k] = Xg[k];
	X[3] = Xg[3] / nranks;
	for(int k = 0; k < 4; k++) if(X[k] % 2) die("local dimensions must be even", NULL);
	volh = (long) X[0] * X[1] * X[2] * X[3] / 2;

	// ---- QUDA ----
	int dev = rank % 4;
	if(getenv("SLURM_LOCALID")) dev = atoi(getenv("SLURM_LOCALID")) % 4;
	setVerbosityQuda(qverb, "QUDA: ", stdout);
	setMPICommHandleQuda((void *) &comm);
	const int grid[4] = {1, 1, 1, nranks};
	initCommsGridQuda(4, grid, NULL, NULL);
	initQuda(dev);
	if(0 == rank){
		printf("quda_ref_check %s: global %dx%dx%dx%d in QUDA order (physical dirs %d %d %d %d), %d ranks split dim 3, sloppy %d\n",
					 dir, Xg[0], Xg[1], Xg[2], Xg[3], lmap[0], lmap[1], lmap[2], lmap[3], nranks, (int) sloppy);
	}

	if(!no_gauge) check_gauge_force(dir, summary, nrep > 1 ? 10 * nrep : 10);
	if(gauge_only){
		if(0 == rank) printf("QUDA_REF_CHECK SUMMARY: %d checks, %d failed -> %s\n", nchecks, nfail, nfail ? "FAIL" : "PASS");
		free(summary);
		endQuda();
		MPI_Finalize();
		return nfail ? 1 : 0;
	}

	reffile V, chi, psi;
	ref_read(&V, dir, "conf_smeared");
	ref_read(&chi, dir, "src_chi_even");
	ref_read(&psi, dir, "src_psi_odd");
	for(int k = 0; k < 4; k++) if(V.h.dims[lmap[k]] != Xg[k]) die("conf_smeared dims mismatch", NULL);

	const size_t vs = 3 * volh;
	double complex * hchi = malloc(vs * sizeof(double complex));
	double complex * hpsi = malloc(vs * sizeof(double complex));
	double complex * hout = malloc(vs * sizeof(double complex));
	double complex * href = malloc(vs * sizeof(double complex));
	double complex * hacc = malloc(vs * sizeof(double complex));
	double * gauge = malloc((size_t) 4 * 2 * volh * 18 * sizeof(double));
	build_vec(hchi, &chi, 0, 1.0);
	build_vec(hpsi, &psi, 0, 1.0);

	// flavours: "flavours": [{"name": "up", "mass": 0.02, ...}, ...]
	const char * fl = json_find(summary, "flavours");
	if(!fl) die("summary.json: flavours not found", NULL);
	double t_quda = 0;
	while((fl = strstr(fl, "{\"name\": \"")) != NULL){
		fl += strlen("{\"name\": \"");
		char name[64]; int n = 0;
		while(fl[n] && fl[n] != '"' && n < 63){ name[n] = fl[n]; n++; }
		name[n] = 0;
		const double mass = json_number(fl, "mass");
		if(0 == rank) printf("\n==== flavour %s, mass %g ====\n", name, mass);

		char fname[128];
		reffile th;
		snprintf(fname, sizeof(fname), "phases_%s", name);
		ref_read(&th, dir, fname);
		build_gauge(gauge, &V, &th);
		ref_free(&th);
		void * gptr[4];
		for(int k = 0; k < 4; k++) gptr[k] = (void *) (gauge + (size_t) k * 2 * volh * 18);
		QudaGaugeParam gp;
		ospq_gauge_param(&gp, X, sloppy);
		loadGaugeQuda((void *) gptr, &gp);

		QudaInvertParam ip;
		ospq_invert_param(&ip, mass, 0, sloppy, rdelta, qverb);

		reffile r;
		// D_oe chi (odd output) and D_eo psi (even output)
		snprintf(fname, sizeof(fname), "Doe_chi_%s", name);
		ref_read(&r, dir, fname); build_vec(href, &r, 0, 2.0); ref_free(&r);
		dslashQuda((void *) hout, (void *) hchi, &ip, QUDA_ODD_PARITY);
		report("dslashQuda(chi, odd) vs 2 Doe_chi", reldiff(hout, href), 1e-13);
		snprintf(fname, sizeof(fname), "Deo_psi_%s", name);
		ref_read(&r, dir, fname); build_vec(href, &r, 0, 2.0); ref_free(&r);
		dslashQuda((void *) hout, (void *) hpsi, &ip, QUDA_EVEN_PARITY);
		report("dslashQuda(psi, even) vs 2 Deo_psi", reldiff(hout, href), 1e-13);
		// M chi
		snprintf(fname, sizeof(fname), "M_chi_%s", name);
		ref_read(&r, dir, fname); build_vec(href, &r, 0, 4.0); ref_free(&r);
		MatQuda((void *) hout, (void *) hchi, &ip);
		report("MatQuda(chi) vs 4 M_chi", reldiff(hout, href), 1e-13);

		// multishift: md and metro approximations, coefficients from the reference metadata
		const char * kinds[2] = {"md", "metro"};
		for(int ik = 0; ik < 2; ik++){
			snprintf(fname, sizeof(fname), "multishift_%s_%s", name, kinds[ik]);
			ref_read(&r, dir, fname);
			double a[64], b[64];
			const int na = json_array(r.meta, "a", a, 64);
			const int nb = json_array(r.meta, "b", b, 64);
			const double a0 = json_number(r.meta, "a0");
			const double res = json_number(r.meta, "target_rel_residual");
			if(na != nb || nb != r.h.nfields || nb > QUDA_MAX_MULTI_SHIFT) die("multishift metadata inconsistent", fname);
			const int ns = nb;
			for(int i = 1; i < ns; i++) if(b[i] < b[i-1]) die("shifts not ascending", fname);
			QudaInvertParam mp;
			ospq_invert_param(&mp, mass, 0, sloppy, rdelta, qverb);
			mp.tol = res;
			mp.maxiter = 100000;
			mp.num_offset = ns;
			double complex * hx[QUDA_MAX_MULTI_SHIFT];
			void * vx[QUDA_MAX_MULTI_SHIFT];
			for(int i = 0; i < ns; i++){
				hx[i] = malloc(vs * sizeof(double complex));
				vx[i] = (void *) hx[i];
				mp.offset[i] = 4.0 * (mass * mass + b[i]);
				mp.tol_offset[i] = res;
			}
			double t0 = wtime();
			for(int rep = 0; rep < nrep; rep++) invertMultiShiftQuda(vx, (void *) hchi, &mp);
			const double dt = (wtime() - t0) / nrep;
			t_quda += dt;
			if(0 == rank) printf(" multishift %s: %d shifts, target %g, QUDA %d iterations (last call), %.3f s per call\n",
													 kinds[ik], ns, res, mp.iter, dt);
			double wdiff = 0, wtrue = 0;
			for(int i = 0; i < ns; i++){
				for(size_t k = 0; k < vs; k++) hx[i][k] *= 4.0; // X_i(OSP) = 4 x_i(QUDA)
				build_vec(href, &r, i, 1.0);
				const double d = reldiff(hx[i], href);
				if(0 == rank) printf("   shift %2d  b = %12.5e  |X_quda - X_ref|/|X_ref| = %10.3e  QUDA true res = %10.3e\n",
														 i, b[i], d, mp.true_res_offset[i]);
				if(!(d <= wdiff)) wdiff = d;
				if(!(mp.true_res_offset[i] <= wtrue)) wtrue = mp.true_res_offset[i];
			}
			char lbl[160];
			snprintf(lbl, sizeof(lbl), "multishift %s: max_i |X_quda - X_ref| / |X_ref|", kinds[ik]);
			report(lbl, wdiff, 1e-8);
			if(sloppy == QUDA_DOUBLE_PRECISION){ // QUDA's true_res_offset is unusable with mixed precision (bug, QUDA_NOTES)
				snprintf(lbl, sizeof(lbl), "multishift %s: max_i QUDA true residual / target", kinds[ik]);
				report(lbl, wtrue / res, 1.0);
			}
			// r(M) chi = a0 chi + sum_i a_i X_i
			for(size_t k = 0; k < vs; k++){
				double complex s = a0 * hchi[k];
				for(int i = 0; i < ns; i++) s += a[i] * hx[i][k];
				hacc[k] = s;
			}
			ref_free(&r);
			snprintf(fname, sizeof(fname), "ratapprox_%s_%s", name, kinds[ik]);
			ref_read(&r, dir, fname); build_vec(href, &r, 0, 1.0); ref_free(&r);
			snprintf(lbl, sizeof(lbl), "r(M) chi (%s) vs ratapprox", kinds[ik]);
			report(lbl, reldiff(hacc, href), 1e-9);
			for(int i = 0; i < ns; i++) free(hx[i]);
		}
	}
	// Sigma' = sum_flav e^{i theta} O, O = sum_k sum_i a_i [x-outer products] of the MD multishift on the
	// seeded pseudofermions (force_pseudofermions), via the resident solutions + ospq_shim_oprod_resident
	if(do_sigma){
		reffile SP, PF;
		ref_read(&SP, dir, "sigma_prime");
		ref_read(&PF, dir, "force_pseudofermions");
		const size_t gs = (size_t) 4 * 2 * volh * 18;
		double * sig = calloc(gs, sizeof(double));
		double * opr = malloc(gs * sizeof(double));
		void * optr[4];
		for(int k = 0; k < 4; k++) optr[k] = (void *) (opr + (size_t) k * 2 * volh * 18);
		const char * f2 = json_find(summary, "flavours");
		while((f2 = strstr(f2, "{\"name\": \"")) != NULL){
			f2 += strlen("{\"name\": \"");
			char name[64]; int n = 0;
			while(f2[n] && f2[n] != '"' && n < 63){ name[n] = f2[n]; n++; }
			name[n] = 0;
			const double mass = json_number(f2, "mass");
			const int first = (int) json_number(f2, "first_ps"), nps = (int) json_number(f2, "pseudofermions");
			char fname[128];
			reffile th, ms;
			snprintf(fname, sizeof(fname), "phases_%s", name); ref_read(&th, dir, fname);
			build_gauge(gauge, &V, &th);
			void * gptr[4];
			for(int k = 0; k < 4; k++) gptr[k] = (void *) (gauge + (size_t) k * 2 * volh * 18);
			QudaGaugeParam gp;
			ospq_gauge_param(&gp, X, QUDA_DOUBLE_PRECISION);
			loadGaugeQuda((void *) gptr, &gp);
			snprintf(fname, sizeof(fname), "multishift_%s_md", name); ref_read(&ms, dir, fname);
			double a[64], b[64];
			const int ns = json_array(ms.meta, "b", b, 64);
			json_array(ms.meta, "a", a, 64);
			const double res = json_number(ms.meta, "target_rel_residual");
			ref_free(&ms);
			memset(opr, 0, gs * sizeof(double));
			for(int k = 0; k < nps; k++){
				build_vec(hchi, &PF, first + k, 1.0);
				QudaInvertParam mp;
				ospq_invert_param(&mp, mass, 0, QUDA_DOUBLE_PRECISION, rdelta, qverb);
				mp.tol = res; mp.maxiter = 100000; mp.num_offset = ns;
				mp.make_resident_solution = 1;
				double complex * hx[QUDA_MAX_MULTI_SHIFT]; void * vx[QUDA_MAX_MULTI_SHIFT];
				double coeff[QUDA_MAX_MULTI_SHIFT];
				for(int i = 0; i < ns; i++){
					hx[i] = malloc(vs * sizeof(double complex)); vx[i] = hx[i];
					mp.offset[i] = 4.0 * (mass * mass + b[i]); mp.tol_offset[i] = res;
					coeff[i] = 8.0 * a[i];
				}
				invertMultiShiftQuda(vx, (void *) hchi, &mp);
				QudaGaugeParam op = gp; // host QDP output, accumulated across pseudofermions on the device side? no: per call
				op.location = QUDA_CPU_FIELD_LOCATION;
				double * tmp = malloc(gs * sizeof(double));
				void * tptr[4];
				for(int d = 0; d < 4; d++) tptr[d] = (void *) (tmp + (size_t) d * 2 * volh * 18);
				ospq_shim_oprod_resident(tptr, &op, &mp, coeff, ns);
				for(size_t e = 0; e < gs; e++) opr[e] += tmp[e];
				free(tmp);
				for(int i = 0; i < ns; i++) free(hx[i]);
			}
			// Sigma' += e^{i theta} O (multiply_backfield_times_force)
			FOR_LOCAL_SITES {
				const int l[4] = {l0, l1, l2, l3};
				int p[4];
				phys_coords(l, p);
				const int par = (l0 + l1 + l2 + l3) & 1;
				const long xcb = xcb_of(l);
				const double * t = th.d + ospref_offset(&th.h, 0, p[0], p[1], p[2], p[3]);
				for(int kk = 0; kk < 4; kk++){
					const double complex ph = cos(t[lmap[kk]]) + I * sin(t[lmap[kk]]);
					const size_t o = (size_t) kk * 2 * volh * 18 + ((size_t) par * volh + xcb) * 18;
					for(int e = 0; e < 9; e++){
						const double complex z = ph * (opr[o + 2*e] + I * opr[o + 2*e + 1]);
						sig[o + 2*e] += creal(z); sig[o + 2*e + 1] += cimag(z);
					}
				}
			}
			ref_free(&th);
		}
		double num = 0, den = 0, mx = 0;
		FOR_LOCAL_SITES {
			const int l[4] = {l0, l1, l2, l3};
			int p[4];
			phys_coords(l, p);
			const int par = (l0 + l1 + l2 + l3) & 1;
			const long xcb = xcb_of(l);
			const double * r = SP.d + ospref_offset(&SP.h, 0, p[0], p[1], p[2], p[3]);
			for(int kk = 0; kk < 4; kk++){
				const size_t o = (size_t) kk * 2 * volh * 18 + ((size_t) par * volh + xcb) * 18;
				for(int e = 0; e < 18; e++){
					const double d = sig[o + e] - r[lmap[kk] * 18 + e];
					num += d * d; den += r[lmap[kk] * 18 + e] * r[lmap[kk] * 18 + e];
					if(fabs(d) > mx) mx = fabs(d);
				}
			}
		}
		double g[2] = {num, den}, gg[2], gmx;
		MPI_Allreduce(g, gg, 2, MPI_DOUBLE, MPI_SUM, comm);
		MPI_Allreduce(&mx, &gmx, 1, MPI_DOUBLE, MPI_MAX, comm);
		report("Sigma' (QUDA solves + oprod + phases) vs sigma_prime, relative L2", sqrt(gg[0] / gg[1]), 1e-9);
		if(0 == rank) printf("  Sigma' max abs diff %.3e\n", gmx);
		free(sig); free(opr); ref_free(&SP); ref_free(&PF);
	}

	if(0 == rank){
		printf("\nQUDA time in multishift: %.3f s\n", t_quda);
		printf("QUDA_REF_CHECK SUMMARY: %d checks, %d failed -> %s\n", nchecks, nfail, nfail ? "FAIL" : "PASS");
	}
	ref_free(&V); ref_free(&chi); ref_free(&psi);
	free(summary); free(gauge); free(hchi); free(hpsi); free(hout); free(href); free(hacc);
	endQuda();
	MPI_Finalize();
	return nfail ? 1 : 0;
}
