#!/bin/bash
# How runs/s3_L2 was trained (2026-12-16; from its config.json): st120la with 2 past chunks,
# initialised from runs/st120la_s3/best.pt (the S3 model with 6 past chunks; not kept here).
cd "$(dirname "$0")/../../.."
exec .venv/bin/python -m deepcw_distill.train --preset st120la --left-chunks 2 --prosign-tokens \
  --init runs/st120la_s3/best.pt --out runs/s3_L2 \
  --durations 8,12,12 --alpha 0.5 --kd-delay 4 --lr 5e-4 --warmup 1000 --steps 50000 \
  --farnsworth 0.05 1.8 --norm-causal 0.3 --norm-jitter-p 0.5 --norm-jitter 1.0 \
  --pileup-frac 0.25 --scene-mix s3 --channel-synth 0.9 --channel-bp 1.0 --channel-bw 40 70 \
  --channel-err 22 --ctc-gate 0.3 --ctc-gate-scope pileup \
  --mid-start 0.3 --eval-pileup 24 --seed 30 \
  --workers 14 --teacher-amp --compile --compile-teacher --fused-adam --compile-mode reduce-overhead
