#!/bin/bash
#SBATCH -A INF26_npqcd
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --mem=240000
#SBATCH --job-name=qb_hold
#SBATCH -o /leonardo_work/INF26_npqcd/rdionisi/quda/logs/%x_%j.out
# Empty 1-node allocation; test steps are run into it from the login node with
#   srun --jobid=<id> --overlap -n1 --gres=gpu:1 ...    (scancel it when done)
date -u; hostname; nvidia-smi -L; nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1
sleep $(( 29*60 ))
