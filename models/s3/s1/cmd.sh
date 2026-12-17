#!/bin/bash
# S1 for the CoreS3 (2026-12-17): s3d96 + --long-frac 0.3, 10k steps, then 4k steps from that with --long-carrier 0.5 (runs/s1_car); best.pt = the EMA of that step 4k
# docs/en/model_family_plan.md step 4. Continue from last.pt with --resume, or fine-tune from best.pt with --init.
cd "$(dirname "$0")/../../.."
COMMON=(--prosign-tokens --durations 8,12,12 --alpha 0.5 --kd-delay 4 --lr 3e-4 --warmup 1000 --steps 10000
  --farnsworth 0.05 1.8 --norm-causal 0.3 --norm-jitter-p 0.5 --norm-jitter 1.0
  --pileup-frac 0.25 --scene-mix s3 --channel-synth 0.9 --channel-bp 1.0 --channel-bw 40 70
  --channel-err 22 --ctc-gate 0.3 --ctc-gate-scope pileup --mid-start 0.3 --eval-pileup 24
  --long-frac 0.3 --long-dur 36
  --workers 14 --teacher-amp --compile --compile-teacher --fused-adam)
.venv/bin/python -m deepcw_distill.train --preset st96x4 --init models/s3/s3d96/best.pt \
  --out runs/s1_long --seed 44 "${COMMON[@]}" > runs/s1_long.log 2>&1
# then, from the weights above:
# .venv/bin/python -m deepcw_distill.train ... --init models/s3/s1/best.pt --steps 4000 --long-carrier 0.5 --seed 46 (runs/train_car.sh)
