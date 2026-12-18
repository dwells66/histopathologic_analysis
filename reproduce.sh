#!/usr/bin/env bash
# Reproduce the whole project with one command:
#
#     bash reproduce.sh
#
# Steps (each is skipped if its output already exists, so the script is safe to re-run
# after a disconnect):
#   1. download PCam into data/pcam/                        (see data/README.md)
#   2. train ResNet-18/34/50 with plain SGD (baselines)     -> runs/sgd.log
#   3. train ResNet-34 (chosen baseline) with Adam          -> runs/adam.log
#   4. evaluate all four models once on the test split      -> runs/comparison.csv
#   5. CAM heatmaps for 2 look-alike groups (TP, FP, FN, TN) -> runs/figures/cam/
#   6. Shapley values for the same patches                  -> runs/figures/shapley/
#   7. results figures (metrics, training curves, confusion matrices) -> runs/figures/
#
# Install the dependencies first:   pip install -r requirements.txt
# Needs an NVIDIA GPU; full training takes roughly 6-8 hours on a Colab L4.
#
# Settings (environment variables):
#   OUT   output folder for checkpoints, logs and figures (default: runs)
#         On Colab use Google Drive so results survive a disconnect:
#           OUT=/content/drive/MyDrive/pcam_runs bash reproduce.sh
#   DATA  PCam data folder (default: data)
#
# If OUT already contains finished training logs (sgd.log / adam.log ending in "ALL DONE")
# and their checkpoints, training is skipped and only evaluation and figures are redone.

set -euo pipefail
cd "$(dirname "$0")"

OUT="${OUT:-runs}"
DATA="${DATA:-data}"
FIG="$OUT/figures"
MAIN="pcam_resnet_baseline_selection.py"
mkdir -p "$OUT" "$FIG"

say() { echo; echo "##### $(date '+%F %T')  $*"; }

python -c "import torch, torchvision, h5py, matplotlib, numpy, PIL" 2>/dev/null \
    || { echo "Missing packages: run  pip install -r requirements.txt"; exit 1; }
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (training will be very slow)')"

# 1. data -------------------------------------------------------------------------------
say "1/7 data"
python "$MAIN" download --root "$DATA"

# 2-3. training -------------------------------------------------------------------------
train() {  # train <log name> <runner settings...>
    local log="$OUT/$1"; shift
    if [ -f "$log" ] && grep -q "ALL DONE" "$log"; then
        echo "$log is complete: skipping training"
    else
        env "$@" OUT="$OUT" ROOT="$DATA" bash run_pcam_baselines.sh 2>&1 | tee -a "$log"
    fi
}
say "2/7 SGD baselines (ResNet-18, 34, 50)"
train sgd.log  OPT=sgd  LR1=0.01 LR2=0.01 TAG=_sgd  ARCHS="resnet18 resnet34 resnet50"
say "3/7 ResNet-34 optimised with Adam"
train adam.log OPT=adam LR1=1e-3 LR2=1e-4 TAG=_adam ARCHS="resnet34"

# 4. test-split evaluation (one row per model) -------------------------------------------
say "4/7 test-split evaluation"
rm -f "$OUT/comparison.csv"
for m in resnet18_sgd resnet34_sgd resnet50_sgd resnet34_adam; do
    python "$MAIN" test --root "$DATA" --model "$OUT/pcam_${m}_full.pth" --results-csv "$OUT/comparison.csv"
done

# 5. CAM on two groups of look-alike patches (one TP, FP, FN, TN each), Adam model --------
ADAM_MODEL="$OUT/pcam_resnet34_adam_full.pth"
say "5/7 CAM"
python pcam_cam.py --model "$ADAM_MODEL" --root "$DATA" --out "$FIG/cam" \
    --groups 2 --min-tissue 0.9 --match-colour

# 6. Shapley values for exactly the same patches ------------------------------------------
say "6/7 Shapley values"
IDX=$(python - "$FIG/cam/groups.csv" <<'EOF'
import csv, sys
print(" ".join(r["patch"].split("#")[1] for r in csv.DictReader(open(sys.argv[1]))))
EOF
)
echo "patches: $IDX"
python pcam_shapley.py --model "$ADAM_MODEL" --root "$DATA" --out "$FIG/shapley" --indices $IDX

# 7. results figures --------------------------------------------------------------------
say "7/7 results figures"
python pcam_results_plots.py --sgd-log "$OUT/sgd.log" --adam-log "$OUT/adam.log" \
    --csv "$OUT/comparison.csv" --out "$FIG"

say "DONE. Figures are in $FIG/ (all_results.pdf has the metric figures in one file)."
