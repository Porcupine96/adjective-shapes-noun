#!/bin/bash
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "Usage: $0 <subject> [pooling]   (subject = 1, 2, or 3; pooling defaults to 24)" >&2
    exit 1
fi

SUBJECT=$1
POOLING=${2:-24}
SUBJECT_PADDED=$(printf '%03d' "$SUBJECT")
JOB_NAME="271b_all_words_source_native_sub-${SUBJECT_PADDED}_pool-${POOLING}"

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=64000mb
#SBATCH --time=24:00:00
#SBATCH --output=outputs/${JOB_NAME}_%j.stdout
#SBATCH --error=outputs/${JOB_NAME}_%j.stderr
#SBATCH --chdir=/mnt/slurmips/lkazmierczak/rsa

source /mnt/slurmips/lkazmierczak/.bashrc
conda activate gpt_probability

python 271b_all_words_source_native.py --subject ${SUBJECT} --pooling ${POOLING}
EOF
