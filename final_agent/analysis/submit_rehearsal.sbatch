#!/bin/bash
#SBATCH --job-name=fa-rehearse
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=/hpc2hdd/home/dsaa2012_065/fa-rehearse-%j.out
#SBATCH --error=/hpc2hdd/home/dsaa2012_065/fa-rehearse-%j.err

bash "$HOME/fa_rehearse.sh"
