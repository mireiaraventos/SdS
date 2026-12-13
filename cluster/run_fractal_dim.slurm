#!/bin/bash
#SBATCH --job-name=fractal_dim
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --output=logs/fractal_dim_%A_%a.out
#SBATCH --error=logs/fractal_dim_%A_%a.err
#SBATCH --array=0-39
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00

set -euo pipefail

cd /home/raventos/SdS/cluster
source .venv/bin/activate

# Configuration IDs
CONFIG_IDS=(
    13 113 114 115 116 117
    129 130 131 139 140 141
    118 119 120 121 122 123
    132 133 134 142 143 144
    124 125 126 127 128
    135 136 137 138
    145 146 147 148 149 150 151
)

CONFIG_ID=${CONFIG_IDS[$SLURM_ARRAY_TASK_ID]}

# Box-counting parameters
NORM="global"
K_MIN=0
K_MAX=25

# Scaling interval selection parameters
MIN_BOXES=10
MAX_OCCUPANCY=0.2
MAX_CURVATURE=0.05
MIN_FIT_POINTS=4
MAX_STD_SLOPES=0.15

echo "=========================================="
echo "Job ID: $SLURM_ARRAY_JOB_ID"
echo "Task ID: $SLURM_ARRAY_TASK_ID"
echo "Configuration: $CONFIG_ID"
echo "=========================================="

python -u fractal_dim.py "$CONFIG_ID" \
    --norm "$NORM" \
    --k_min "$K_MIN" \
    --k_max "$K_MAX" \
    --min_boxes "$MIN_BOXES" \
    --max_occupancy "$MAX_OCCUPANCY" \
    --max_curvature "$MAX_CURVATURE" \
    --min_fit_points "$MIN_FIT_POINTS" \
    --max_std_slopes "$MAX_STD_SLOPES"

echo "Configuration $CONFIG_ID completed successfully." 