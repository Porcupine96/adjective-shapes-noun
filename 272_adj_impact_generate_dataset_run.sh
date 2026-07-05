#!/bin/bash
#SBATCH --job-name=272_adj_impact_generate_dataset
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=64000mb
#SBATCH --time=04:00:00
#SBATCH --output=outputs/272_adj_impact_generate_dataset_%j.stdout
#SBATCH --error=outputs/272_adj_impact_generate_dataset_%j.stderr
#SBATCH --chdir=/mnt/slurmips/lkazmierczak/rsa

POOLING=${1:-last_hidden_state}

source /mnt/slurmips/lkazmierczak/.bashrc
conda activate gpt_probability

python 272_adj_impact_generate_dataset.py --pooling "$POOLING"
