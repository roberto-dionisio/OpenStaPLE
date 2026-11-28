#!/bin/bash
# mpirun wrapper: PGI_ACC_TIME=1 on MPI rank 0 only, its stderr (the timing table) to acc_time_r0.txt
# usage: mpirun ... tests/baseline/acc_time_rank0.sh <exe> <args...>
if [ "${OMPI_COMM_WORLD_RANK:-0}" = 0 ]; then
	export PGI_ACC_TIME=1
	exec "$@" 2> acc_time_r0.txt
fi
exec "$@"
