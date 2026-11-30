#!/bin/bash
# Inspect recent Slurm jobs for the fa-fz3 deployment run.
export PATH=/opt/slurm/bin:/usr/local/bin:/usr/bin:/bin
export SLURM_CONF=${SLURM_CONF:-/etc/slurm/slurm.conf}

echo "=== squeue ==="
/opt/slurm/bin/squeue -u dsaa2012_065 2>&1 | head -15

echo
echo "=== sacct (1 day) ==="
/opt/slurm/bin/sacct -u dsaa2012_065 --starttime=now-1day \
  --format=JobID%16,JobName%20,State%14,Elapsed%10,ExitCode%8 2>&1 | tail -40

echo
echo "=== files named fa-fz3 ==="
for d in "$HPC" "$HOME"; do
  [ -d "$d" ] || continue
  find "$d" -maxdepth 3 -name 'fa-fz3*' -o -maxdepth 3 -name '*fa-fz3*' 2>/dev/null
done 2>/dev/null | head -30

echo
echo "=== HPC env ==="
echo "HPC=$HPC"
echo "WORK=$WORK"
