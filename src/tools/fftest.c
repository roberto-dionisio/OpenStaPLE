// Validation driver for OpenAcc/fermion_flow.{h,c}  (NOT part of the implementation).
// Thin I/O shim: reads a gauge field and quark vectors prepared by an independent
// reference code, calls the exposed building blocks, and writes the results.
//
// usage:
//   fftest <input.set> <conf> <flav> lap  <parity> <in.bin> <out.bin>
//   fftest <input.set> <conf> <flav> hop  <dir_logical> <sign> <out_parity> <in.bin> <out.bin>
//   fftest <input.set> <conf> <flav> flow <parity> <dt> <nsteps> <in.bin> <outprefix>
//   fftest <input.set> <conf> <flav> fmeas <outfile>          (existing fermion_measures)
//   fftest <input.set> <conf> <flav> plaq
// <conf> = "cold" or an ASCII/ILDG conf file (UseILDG of input file).
// Vector files: float64, C order [x][y][z][t][colour][re,im] over the global
// PHYSICAL lattice (gnx,gny,gnz,gnt). Only entries of the requested parity are
// read; the output has zeros on the other parity.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>

#include "../Include/common_defines.h"
#include "../Include/debug.h"
#include "../Include/fermion_parameters.h"
#include "../Include/inverter_tricks.h"
#include "../Include/montecarlo_parameters.h"
#include "../Include/setting_file_parser.h"
#include "../Meas/ferm_meas.h"
void set_fermion_file_header(ferm_meas_params * fmpar, ferm_param * tferm_par);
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
#include "../OpenAcc/io.h"
#include "../OpenAcc/md_parameters.h"
#include "../OpenAcc/random_assignement.h"
#include "../OpenAcc/sp_alloc_vars.h"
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

static void die(const char *m){ fprintf(stderr, "fftest: %s\n", m);
#ifdef MULTIDEVICE
	MPI_Abort(MPI_COMM_WORLD, 1);
#endif
	exit(1); }

static size_t gvol(void){ return (size_t)geom_par.gnx*geom_par.gny*geom_par.gnz*geom_par.gnt; }

// physical (x,y,z,t) -> local lnh index if owned by this rank, else -1; also parity
static int phys_to_local(int x, int y, int z, int t, int *idxh, int *par)
{
	int g[4];
	g[geom_par.xmap] = x; g[geom_par.ymap] = y; g[geom_par.zmap] = z; g[geom_par.tmap] = t;
	const int owner = g[3] / LOC_N3;
	if(owner != devinfo.myrank) return -1;
	const int l3 = g[3] - owner*LOC_N3 + D3_HALO;
	*idxh = snum_acc(g[0], g[1], g[2], l3);
	*par = (g[0] + g[1] + g[2] + l3) & 1;
	return 0;
}

static void read_vec(const char *fn, vec3_soa *v, int parity)
{
	const size_t n = gvol()*6;
	double *buf = malloc(n*sizeof(double));
	FILE *fp = fopen(fn, "rb"); if(!fp) die("cannot open input vector");
	if(fread(buf, sizeof(double), n, fp) != n) die("short vector file");
	fclose(fp);
	memset(v, 0, sizeof(vec3_soa));
	size_t k = 0;
	for(int x = 0; x < geom_par.gnx; x++) for(int y = 0; y < geom_par.gny; y++)
	for(int z = 0; z < geom_par.gnz; z++) for(int t = 0; t < geom_par.gnt; t++, k += 6){
		int idxh, par;
		if(phys_to_local(x, y, z, t, &idxh, &par)) continue;
		if(par != parity) continue;
		v->c0[idxh] = buf[k+0] + I*buf[k+1];
		v->c1[idxh] = buf[k+2] + I*buf[k+3];
		v->c2[idxh] = buf[k+4] + I*buf[k+5];
	}
	free(buf);
	#pragma acc update device(v[0:1])
	fermflow_vec_borders(v);
}

static void write_vec(const char *fn, vec3_soa *v, int parity)
{
	#pragma acc update self(v[0:1])
	const size_t n = gvol()*6;
	double *buf = calloc(n, sizeof(double));
	size_t k = 0;
	for(int x = 0; x < geom_par.gnx; x++) for(int y = 0; y < geom_par.gny; y++)
	for(int z = 0; z < geom_par.gnz; z++) for(int t = 0; t < geom_par.gnt; t++, k += 6){
		int idxh, par;
		if(phys_to_local(x, y, z, t, &idxh, &par)) continue;
		if(par != parity) continue;
		buf[k+0] = creal(v->c0[idxh]); buf[k+1] = cimag(v->c0[idxh]);
		buf[k+2] = creal(v->c1[idxh]); buf[k+3] = cimag(v->c1[idxh]);
		buf[k+4] = creal(v->c2[idxh]); buf[k+5] = cimag(v->c2[idxh]);
	}
#ifdef MULTIDEVICE
	if(0 == devinfo.myrank) MPI_Reduce(MPI_IN_PLACE, buf, (int)n, MPI_DOUBLE, MPI_SUM, 0, devinfo.mpi_comm);
	else                    MPI_Reduce(buf, NULL, (int)n, MPI_DOUBLE, MPI_SUM, 0, devinfo.mpi_comm);
#endif
	if(0 == devinfo.myrank){
		FILE *fp = fopen(fn, "wb"); if(!fp) die("cannot open output vector");
		fwrite(buf, sizeof(double), n, fp);
		fclose(fp);
	}
	free(buf);
}

int main(int argc, char **argv)
{
#ifdef MULTIDEVICE
	pre_init_multidev1D(&devinfo);
#else
	devinfo.myrank = 0; devinfo.nranks = 1; devinfo.myrank_world = 0; devinfo.replica_idx = 0;
#endif
	if(argc < 5) die("usage: see source");
	const char *setfile = argv[1], *confarg = argv[2], *mode = argv[4];
	const int f = atoi(argv[3]);

	if(set_global_vars_and_fermions_from_input_file(setfile)) die("input file");
#ifdef MULTIDEVICE
	init_multidev1D(&devinfo);
#endif
	verbosity_lv = debug_settings.input_vbl;

#ifndef __GNUC__
#ifdef MULTIDEVICE
	select_init_acc_device(acc_device_nvidia, (devinfo.single_dev_choice + devinfo.myrank_world) % devinfo.proc_per_node);
#else
	select_init_acc_device(acc_device_nvidia, devinfo.single_dev_choice);
#endif
#endif
	set_geom_glv(&geom_par);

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
	initrand((unsigned long)(mc_params.seed + devinfo.myrank_world));

	if(f < 0 || f >= alloc_info.NDiffFlavs) die("flavour index");
	const double_soa *ph = fermions_parameters[f].phases;

	if(!strcmp(confarg, "cold")) generate_Conf_cold(conf_acc, 0.0);
	else{
		int cid = 0;
		if(read_conf_wrapper(conf_acc, confarg, &cid, debug_settings.use_ildg)) die("reading conf");
	}
	#pragma acc update device(conf_acc[0:8])
	fermflow_gauge_borders(conf_acc);

	fermflow_work fw;
	vec3_soa *v = NULL, *w = NULL;
	if(fermflow_work_alloc(&fw)) die("alloc");
	if(posix_memalign((void **)&v, ALIGN, sizeof(vec3_soa)) || posix_memalign((void **)&w, ALIGN, sizeof(vec3_soa))) die("alloc");
	#pragma acc enter data create(v[0:1]) create(w[0:1])
	set_vec3_soa_to_zero(v); set_vec3_soa_to_zero(w);
	for(int i = 0; i < 4; i++) set_vec3_soa_to_zero(&fw.buf[i]);

	if(!strcmp(mode, "lap")){
		if(argc < 8) die("lap args");
		const int parity = atoi(argv[5]);
		read_vec(argv[6], v, parity);
		fermflow_laplacian2(conf_acc, ph, w, v, parity, &fw);
		write_vec(argv[7], w, parity);
	}else if(!strcmp(mode, "hop")){
		if(argc < 10) die("hop args");
		const int dir = atoi(argv[5]), sign = atoi(argv[6]), op = atoi(argv[7]);
		read_vec(argv[8], v, 1-op);
		fermflow_hop_dir(conf_acc, ph, w, v, dir, sign, op);
		write_vec(argv[9], w, op);
	}else if(!strcmp(mode, "flow")){
		if(argc < 10) die("flow args");
		const int parity = atoi(argv[5]);
		const double dt = atof(argv[6]);
		const int nsteps = atoi(argv[7]);
		const char *pref = argv[9];
		char fn[4096];
		read_vec(argv[8], v, parity);
		gradflow_workspace ws;
		if(gradflow_ws_alloc(&ws)) die("ws");
		su3_soa *W0 = NULL;
		if(posix_memalign((void **)&W0, ALIGN, 8*sizeof(su3_soa))) die("W0");
		#pragma acc enter data create(W0[0:8])
		for(int step = 0; step <= nsteps; step++){
			if(step > 0){
				fermflow_gauge_RKstep(conf_acc, &ws, W0, dt);
				fermflow_quark_RKstep(v, W0, ws.W1, ws.W2, ph, dt, parity, &fw);
			}
			fermflow_gauge_borders(conf_acc);
			const double plaq = calc_plaquette_soloopenacc(conf_acc, aux_conf_acc, local_sums)/GL_SIZE/6.0/3.0;
			if(0 == devinfo.myrank) printf("PLAQ %d %.17e\n", step, plaq);
			snprintf(fn, sizeof(fn), "%s_%04d.bin", pref, step);
			write_vec(fn, v, parity);
		}
	}else if(!strcmp(mode, "fmeas")){
		if(argc < 6) die("fmeas args");
		strcpy(fm_par.fermionic_outfilename, argv[5]);
		set_fermion_file_header(&fm_par, fermions_parameters);
		mc_params.measures_done = 0; mc_params.run_condition = RUN_CONDITION_GO; gettimeofday(&mc_params.start_time, NULL); mc_params.max_flavour_cycle_time = 0;
		const double plaq = calc_plaquette_soloopenacc(conf_acc, aux_conf_acc, local_sums)/GL_SIZE/6.0/3.0;
		fermion_measures(conf_acc, fermions_parameters, &fm_par, md_parameters.residue_metro,
		                 md_parameters.max_cg_iterations, 0, plaq, 0.0);
	}else if(!strcmp(mode, "phases")){
		// angle (radians) of the U(1) factor of link (x, mu_phys), float64 [x][y][z][t][mu]
		if(argc < 6) die("phases args");
		const int pm[4] = {geom_par.xmap, geom_par.ymap, geom_par.zmap, geom_par.tmap};
		const size_t n = gvol()*4;
		double *buf = calloc(n, sizeof(double));
		size_t k = 0;
		for(int x = 0; x < geom_par.gnx; x++) for(int y = 0; y < geom_par.gny; y++)
		for(int z = 0; z < geom_par.gnz; z++) for(int t = 0; t < geom_par.gnt; t++, k += 4){
			int idxh, par;
			if(phys_to_local(x, y, z, t, &idxh, &par)) continue;
			for(int mu = 0; mu < 4; mu++) buf[k+mu] = ph[2*pm[mu]+par].d[idxh];
		}
#ifdef MULTIDEVICE
		if(0 == devinfo.myrank) MPI_Reduce(MPI_IN_PLACE, buf, (int)n, MPI_DOUBLE, MPI_SUM, 0, devinfo.mpi_comm);
		else                    MPI_Reduce(buf, NULL, (int)n, MPI_DOUBLE, MPI_SUM, 0, devinfo.mpi_comm);
#endif
		if(0 == devinfo.myrank){ FILE *fp = fopen(argv[5], "wb"); fwrite(buf, sizeof(double), n, fp); fclose(fp); }
		free(buf);
	}else if(!strcmp(mode, "nnpcheck")){
		// compare the device copy of the neighbour tables with the host ones
		static int hp[sizeh][4][2], hm[sizeh][4][2];
		memcpy(hp, nnp_openacc, sizeof(hp)); memcpy(hm, nnm_openacc, sizeof(hm));
		memset(nnp_openacc, 0, sizeof(hp)); memset(nnm_openacc, 0, sizeof(hm));
		#pragma acc update self(nnp_openacc) self(nnm_openacc)
		long bp = 0, bm = 0;
		for(int i = 0; i < sizeh; i++) for(int d = 0; d < 4; d++) for(int p = 0; p < 2; p++){
			bp += (hp[i][d][p] != nnp_openacc[i][d][p]); bm += (hm[i][d][p] != nnm_openacc[i][d][p]);
		}
		printf("NNPCHECK mismatching entries: nnp %ld nnm %ld of %d\n", bp, bm, sizeh*8);
		// also: device-side read of the table inside a compute region
		long dsum = 0, hsum = 0;
		#pragma acc parallel loop reduction(+:dsum)
		for(int i = 0; i < sizeh; i++) dsum += nnp_openacc[i][1][0] + 3*nnm_openacc[i][2][1];
		for(int i = 0; i < sizeh; i++) hsum += hp[i][1][0] + 3*hm[i][2][1];
		printf("NNPCHECK checksum in compute region %ld host %ld\n", dsum, hsum);
	}else if(!strcmp(mode, "plaq")){
		const double plaq = calc_plaquette_soloopenacc(conf_acc, aux_conf_acc, local_sums)/GL_SIZE/6.0/3.0;
		if(0 == devinfo.myrank) printf("PLAQ 0 %.17e\n", plaq);
	}else die("unknown mode");

#ifdef MULTIDEVICE
	MPI_Finalize();
#endif
	return 0;
}
