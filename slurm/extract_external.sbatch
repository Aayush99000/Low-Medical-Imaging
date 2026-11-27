#!/bin/bash
#SBATCH --job-name=lowmed-external
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Cache the frozen features of one external test set for one or more probe models. From the repo root, after
# slurm/download_external.sbatch:
#   sbatch slurm/extract_external.sbatch nih chexpert C_medsiglip_probe C0_siglip_probe
#   sbatch slurm/extract_external.sbatch bcn ham10000 B_imagenet_probe
# The second argument is the dataset whose image loading is used (pneumonia and chexpert load images the same way).
# The set's images.zip is unpacked onto the node's local disk first; see slurm/download_external.sbatch.
set -euo pipefail

ENV=${LOWMED_ENV:-/scratch/$USER/envs/lowmed}
export HF_HOME=/scratch/$USER/.cache/huggingface   # MedSigLIP / SigLIP weights
export TORCH_HOME=/scratch/$USER/.cache/torch      # torchvision ImageNet weights
cd "$SLURM_SUBMIT_DIR"
# HF_TOKEN for the gated MedSigLIP weights, from .env in the repo root (gitignored; chmod 600)
if [[ -f .env ]]; then
    set -a; source .env; set +a
fi

EXT=$1 DATASET=$2
shift 2
case $EXT in
    nih) ROOT=NIH_ChestXray14 ;;
    bcn) ROOT=BCN20000_Dataset ;;
    *) echo "unknown external set $EXT"; exit 1 ;;
esac
LOCAL=$(mktemp -d "${TMPDIR:-/tmp}/lowmed-$EXT-XXXX")
trap 'rm -rf "$LOCAL"' EXIT
cp "$ROOT"/*.csv "$LOCAL"/
cp "$ROOT"/*.txt "$LOCAL"/ 2>/dev/null || true
start=$SECONDS
unzip -q "$ROOT/images.zip" -d "$LOCAL"
echo "[extract_external] unpacked $(ls "$LOCAL/images" | wc -l) images to $LOCAL in $((SECONDS - start)) s"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for m in "$@"; do
    "$ENV/bin/python" extract_features.py --dataset "$DATASET" --model "$m" --external "$EXT" --external_root "$LOCAL" \
        --num_workers "${SLURM_CPUS_PER_TASK:-4}"
done
