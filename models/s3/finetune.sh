#!/bin/bash
# Continue both S3 models on the training scenes as of 2026-12-16 (callers send their call once,
# pileup._call_text), from the weights kept here, 50k steps each, one after the other:
#   bash models/s3/finetune.sh            # both
#   bash models/s3/finetune.sh d96        # width 96 only
#   bash models/s3/finetune.sh L2         # width 120 only
# Then compare each with its parent on data/wifi_cq and data/wifi_qso (see models/s3/README.md).
# --workers suits a 16-thread CPU; lower it on a smaller one.
set -e
cd "$(dirname "$0")/../.."
COMMON=(--prosign-tokens --durations 8,12,12 --alpha 0.5 --kd-delay 4 --lr 3e-4 --warmup 1000 --steps 50000
  --farnsworth 0.05 1.8 --norm-causal 0.3 --norm-jitter-p 0.5 --norm-jitter 1.0
  --pileup-frac 0.25 --scene-mix s3 --channel-synth 0.9 --channel-bp 1.0 --channel-bw 40 70
  --channel-err 22 --ctc-gate 0.3 --ctc-gate-scope pileup --mid-start 0.3 --eval-pileup 24
  --workers 14 --teacher-amp --compile --compile-teacher --fused-adam --compile-mode reduce-overhead)
which=${1:-both}
if [ "$which" = both ] || [ "$which" = d96 ]; then
  .venv/bin/python -m deepcw_distill.train --preset st96x4 --init models/s3/s3d96/best.pt \
    --out runs/s3_d96_ft --seed 41 "${COMMON[@]}"
fi
if [ "$which" = both ] || [ "$which" = L2 ]; then
  .venv/bin/python -m deepcw_distill.train --preset st120la --left-chunks 2 --init models/s3/s3L2/best.pt \
    --out runs/s3_L2_ft --seed 42 "${COMMON[@]}"
fi
