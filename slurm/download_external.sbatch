#!/bin/bash
#SBATCH --job-name=lowmed-download
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Download the external test sets into the repo root. From the repo root:
#   sbatch slurm/download_external.sbatch            # both
#   sbatch slurm/download_external.sbatch nih        # or just one of nih / bcn
# nih: NIH ChestX-ray14 (HF mirror of the NIH release), labels plus only the official test-split images (25,596 PNGs;
#      each of the 12 archives is deleted once its test images are packed).
# bcn: BCN20000, as the 12,413 Hospital Clinic Barcelona images (lesion_id BCN_*) of the ISIC 2019 training set.
# The images go into one uncompressed images.zip per set rather than one file each: creating many small files on
# /scratch can crawl. slurm/extract_external.sbatch unpacks it onto the GPU node's local disk.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
WHICH=${1:-all}

fetch() {  # fetch URL OUT: resumable and retried; OUT only appears once complete
    [[ -f $2 ]] && return
    curl -fL --retry 10 --retry-delay 30 --retry-all-errors -C - -o "$2.part" "$1"
    mv "$2.part" "$2"
}

pack() {  # pack ZIP LIST PACK: append the members of ZIP whose file name is in LIST to PACK, as images/<name>
    python3 - "$@" <<'EOF'
import os, sys, zipfile
archive, names, pack = sys.argv[1:]
want = set(open(names).read().split())
n = 0
with zipfile.ZipFile(archive) as z, zipfile.ZipFile(pack + ".part", "a", zipfile.ZIP_STORED) as out:
    done = set(out.namelist())
    for info in z.infolist():
        name = "images/" + os.path.basename(info.filename)
        if os.path.basename(info.filename) in want and name not in done:
            out.writestr(name, z.read(info))
            n += 1
print(f"[download] {archive}: {n} images packed", flush=True)
EOF
}

if [[ $WHICH == all || $WHICH == nih ]]; then
    NIH=https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data
    mkdir -p NIH_ChestXray14
    cd NIH_ChestXray14
    fetch "$NIH/Data_Entry_2017_v2020.csv" Data_Entry_2017_v2020.csv
    fetch "$NIH/test_list.txt" test_list.txt
    for i in $(seq -w 1 12); do
        z=images_0$i.zip
        if [[ -f .done_$i ]]; then continue; fi
        fetch "$NIH/images/$z" "$z"
        pack "$z" test_list.txt images.zip
        rm -f "$z"
        touch .done_$i
    done
    [[ -f images.zip ]] || mv images.zip.part images.zip
    echo "[download] NIH: $(python3 -c 'import zipfile; print(len(zipfile.ZipFile("images.zip").namelist()))') test images"
    cd ..
fi

if [[ $WHICH == all || $WHICH == bcn ]]; then
    ISIC=https://isic-archive.s3.amazonaws.com/challenges/2019
    mkdir -p BCN20000_Dataset
    cd BCN20000_Dataset
    fetch "$ISIC/ISIC_2019_Training_Metadata.csv" ISIC_2019_Training_Metadata.csv
    fetch "$ISIC/ISIC_2019_Training_GroundTruth.csv" ISIC_2019_Training_GroundTruth.csv
    if [[ ! -f .done ]]; then
        fetch "$ISIC/ISIC_2019_Training_Input.zip" ISIC_2019_Training_Input.zip
        awk -F, '$4 ~ /^BCN_/ {print $1 ".jpg"}' ISIC_2019_Training_Metadata.csv > bcn_images.txt
        pack ISIC_2019_Training_Input.zip bcn_images.txt images.zip
        mv images.zip.part images.zip
        rm -f ISIC_2019_Training_Input.zip bcn_images.txt
        touch .done
    fi
    echo "[download] BCN20000: $(python3 -c 'import zipfile; print(len(zipfile.ZipFile("images.zip").namelist()))') images"
    cd ..
fi
