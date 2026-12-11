#!/bin/bash
#SBATCH --job-name=chaos_sampling
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --output=logs/chaos_%A_%a.out
#SBATCH --error=logs/chaos_%A_%a.err
#SBATCH --array=0-39
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00

set -euo pipefail

# 1. Set working directory and activate Python environment
cd /home/raventos/SdS/cluster
source .venv/bin/activate

# 2. List of configurations
CONFIG_IDS=(
    13
    113 114 115 116 117
    129 130 131
    139 140 141
    118 119 120 121 122 123
    132 133 134
    142 143 144
    124 125 126 127 128
    135 136 137 138
    145 146 147
    148 149 150 151
)

# 3. Select configuration corresponding to array task
CONFIG_ID=${CONFIG_IDS[$SLURM_ARRAY_TASK_ID]}

# 4. Sampling parameters
N_LINES=50
N_CROSSINGS=10000

# 5. Print job information
echo "=============================="
echo "Job ID: $SLURM_ARRAY_JOB_ID"
echo "Task ID: $SLURM_ARRAY_TASK_ID"
echo "Configuration ID: $CONFIG_ID"
echo "Number of field lines: $N_LINES"
echo "Number of crossings: $N_CROSSINGS"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "=============================="

# 6. Sample chaotic region
python -u sample_chaos.py "$CONFIG_ID" \
    --n_lines "$N_LINES" \
    --n_crossings "$N_CROSSINGS"

echo "=============================="
echo "Job completed successfully"
echo "End time: $(date)"
echo "=============================="