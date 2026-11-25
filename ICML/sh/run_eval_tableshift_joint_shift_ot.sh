#!/bin/bash
#SBATCH --job-name=joint_ot_s2_cpu
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00

# Stage 2 for the NEW method: tabpfn, distpfn_t, response_transport, platt_scaling
# (same code as Table 1) + rt_ot and rt_ot_rot. 8 workers x 2 threads = 16 CPUs;
# --threads 2 matches the original run, so the old methods reproduce Table 1.
# Finished cases are skipped on rerun: if the job times out, just sbatch it again.

module load GCCcore/13.2.0 Python/3.11.5
module load git

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

echo "Running Stage 2: joint shift eval + OT methods"

cd /scratch/jk201/AttPFN/DistPFN-main
git pull

PYTHONPATH=/scratch/jk201/AttPFN/DistPFN-main \
python /scratch/jk201/AttPFN/ICML/eval/eval_tableshift_joint_shift_ot.py \
    --cache-dir /scratch/jk201/AttPFN/ICML/data/joint_shift_ot \
    --results-dir /scratch/jk201/AttPFN/ICML/results/joint_shift_ot \
    --workers 8 \
    --threads 2
