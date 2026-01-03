#!/bin/bash
#SBATCH --job-name=hdc_mnist
#SBATCH --account=lordamdal
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=1
#SBATCH --time=1-00:00:00
#SBATCH --output=hdc_mnist_%j.out
#SBATCH --error=hdc_mnist_%j.err

export WORLD_SIZE=$SLURM_NTASKS
export NCCL_DEBUG=INFO
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Optional: set NIC if you need to restrict interfaces
# export NCCL_SOCKET_IFNAME=eth0

source venv/bin/activate
cd "$SLURM_SUBMIT_DIR/HDC Ensemble"

# Run HDC MNIST classification
python3 main.py
