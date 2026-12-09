#!/bin/bash
#SBATCH --job-name=kernelltl_analysis_exp1
#SBATCH --output=logs/kernelltl_analysis_exp1_%j.out
#SBATCH --error=logs/kernelltl_analysis_exp1_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=32G

set -euo pipefail

# ============================================================================
# Experiment 1 analysis: validation records -> tables of estimates.
#
# CPU work only (run on a GPU partition, the only one available; the GPU is
# not used): reads the per-output records of the greedy and sampling passes
# (snellius_validate_models.sh) and of the shuffled-embedding pass
# (snellius_validate_ablation.sh), emits tidy CSVs (point estimates + 95%
# percentile-bootstrap CIs) plus a manifest mapping thesis objects to files.
# No plotting -- data-viz happens locally on the synced tables.
#
# Run AFTER the validation run and the shuffle ablation run.
# ============================================================================

PROJECT_DIR="/projects/prjs2029/KernelLTL"
HOME_DIR="$HOME/KernelLTL"
VENV_DIR="$HOME_DIR/venv"

VALIDATION_ROOT="$PROJECT_DIR/artifacts/validation"
RUN_NAME="ce_base"                                   # conditioned run to analyse
DATASET_DIR="$PROJECT_DIR/artifacts/datasets/validation"
SHUFFLE_DATASET_DIR="$PROJECT_DIR/artifacts/datasets/validation_ablation_shuffle"
OUTPUT_DIR="$PROJECT_DIR/artifacts/analysis/exp1"

TOP_K=5
BOOTSTRAP_SAMPLES=10000
SEED=0

# ---------------------------- ENVIRONMENT ----------------------------------
echo "=============================================="
echo "KernelLTL Experiment 1 analysis"
echo "Job ID: ${SLURM_JOB_ID:-N/A}   Node: ${SLURMD_NODENAME:-N/A}   Start: $(date)"
echo "=============================================="

mkdir -p "$HOME_DIR/logs" "$OUTPUT_DIR"

module purge
module load 2025
module load Python/3.13.1-GCCcore-14.2.0

cd "$HOME_DIR"
source "$VENV_DIR/bin/activate"
export PYTHONPATH="$HOME_DIR:${PYTHONPATH:-}"

# ---------------------------- RUN ------------------------------------------
CMD=(
    python -u -m analysis.exp1.run_exp1
    --run-dir "$VALIDATION_ROOT/$RUN_NAME"
    --shuffle-dir "$VALIDATION_ROOT/${RUN_NAME}_ablation_shuffle"
    --dataset-dir "$DATASET_DIR"
    --shuffle-dataset-dir "$SHUFFLE_DATASET_DIR"
    --output-dir "$OUTPUT_DIR"
    --top-k "$TOP_K"
    --bootstrap-samples "$BOOTSTRAP_SAMPLES"
    --seed "$SEED"
)

echo "Running: ${CMD[*]}"
"${CMD[@]}"

echo ""
echo "=============================================="
echo "Analysis complete!  End: $(date)"
echo "Tables under: $OUTPUT_DIR"
ls -la "$OUTPUT_DIR"
echo "=============================================="
