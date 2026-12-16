#!/bin/bash
# st96x4 from scratch for the CoreS3 (2026-12-16): the S3 recipe of runs/s3_L2 (2 past chunks, clips
# 8 and 12 s, S3 scene mix) at width 96; compare with s3_L2 on data/wifi_qso (compare_models.py)
cd "$(dirname "$0")/../../.."
exec .venv/bin/python -m deepcw_distill.train --preset st96x4 --prosign-tokens --out runs/s3_d96 \
  --durations 8,12,12 --alpha 0.5 --kd-delay 4 --steps 150000 \
  --farnsworth 0.05 1.8 --norm-causal 0.3 --norm-jitter-p 0.5 --norm-jitter 1.0 \
  --pileup-frac 0.25 --scene-mix s3 --channel-synth 0.9 --channel-bp 1.0 --channel-bw 40 70 \
  --channel-err 22 --ctc-gate 0.3 --ctc-gate-scope pileup \
  --mid-start 0.3 --eval-pileup 24 --seed 31 \
  --workers 14 --teacher-amp --compile --compile-teacher --fused-adam --compile-mode reduce-overhead
