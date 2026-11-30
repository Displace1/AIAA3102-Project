#!/bin/bash
#SBATCH --job-name=fa-verify
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=/hpc2hdd/home/dsaa2012_065/fa-verify-%j.out
#SBATCH --error=/hpc2hdd/home/dsaa2012_065/fa-verify-%j.err

bash /hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent/analysis/verify_deployment.sh
