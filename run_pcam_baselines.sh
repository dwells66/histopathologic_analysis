#!/usr/bin/env bash
# Train all ResNet baselines on PCam, one after another (stage 1 + stage 2 each).
#
# Safe to re-run after a disconnect: finished stages are skipped and an
# interrupted stage continues from its <out>_last.pth checkpoint.
#
# Run in the background on Colab:
#   !nohup bash run_pcam_baselines.sh > /content/drive/MyDrive/pcam_runs/run.log 2>&1 &
# Watch progress:
#   !tail -n 5 /content/drive/MyDrive/pcam_runs/run.log
#
# Optional settings (environment variables):
#   OUT    folder for checkpoints   (default: /content/drive/MyDrive/pcam_runs)
#   ROOT   PCam data folder         (default: data/)
#   ARCHS  models to train, in order (default: "resnet18 resnet34 resnet50")
#   OPT    optimizer: adamw (default), adam or sgd
#   LR1    stage-1 learning rate (default 1e-3)
#   LR2    stage-2 learning rate (default 1e-4)
#   TAG    added to every file name, e.g. TAG=_sgd -> pcam_resnet34_sgd_full.pth
# e.g. only two models:
#   !ARCHS="resnet34 resnet50" nohup bash run_pcam_baselines.sh > .../run.log 2>&1 &

set -u
OUT="${OUT:-/content/drive/MyDrive/pcam_runs}"
ROOT="${ROOT:-data/}"
ARCHS="${ARCHS:-resnet18 resnet34 resnet50}"
OPT="${OPT:-adamw}"
LR1="${LR1:-1e-3}"
LR2="${LR2:-1e-4}"
TAG="${TAG:-}"
SCRIPT="pcam_resnet_baseline_selection.py"

mkdir -p "$OUT"
echo "=== $(date '+%F %T')  starting: $ARCHS  optimizer=$OPT  lr=$LR1/$LR2  tag='$TAG'  ->  $OUT"

for a in $ARCHS; do
    bs=128

    # Stage 1: train only the new head (1 epoch). Skipped if already done.
    if [ -f "$OUT/pcam_$a$TAG.pth" ]; then
        echo "=== $(date '+%F %T')  $a stage 1 already done, skipping"
    else
        echo "=== $(date '+%F %T')  $a stage 1 (head only)"
        python -u "$SCRIPT" train --arch "$a" --root "$ROOT" --epochs 1 \
            --optimizer "$OPT" --lr "$LR1" \
            --batch-size "$bs" --out "$OUT/pcam_$a$TAG.pth" \
            || { echo "!!! $a stage 1 failed"; exit 1; }
    fi

    # Stage 2: fine-tune the whole network (8 epochs). Continues automatically
    # from pcam_<arch>_full_last.pth if an earlier run was interrupted.
    echo "=== $(date '+%F %T')  $a stage 2 (full fine-tune)"
    python -u "$SCRIPT" train --arch "$a" --root "$ROOT" --epochs 8 \
        --unfreeze --optimizer "$OPT" --lr "$LR2" --batch-size "$bs" \
        --resume "$OUT/pcam_$a$TAG.pth" --out "$OUT/pcam_${a}${TAG}_full.pth" \
        || { echo "!!! $a stage 2 failed"; exit 1; }

    echo "=== $(date '+%F %T')  $a finished"
done

echo "=== $(date '+%F %T')  ALL DONE. Next: run the test loop (see README) to fill comparison.csv"
