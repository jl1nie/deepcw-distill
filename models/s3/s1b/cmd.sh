#!/bin/bash
# S1b for the CoreS3 (2026-12-18): S1 (models/s3/s1) + 4k steps with fading and flutter in the long
# clips (S1's B, runs/train_flt.sh, seed 48), then its BatchNorm statistics re-estimated for the EMA
# weights on the training mix (scripts/bn_recal.py --mix s3): results.md, 2026-12-18.
# best.pt = that re-estimated EMA of step 4k; last.pt = the 4k run's state (statistics not re-estimated).
cd "$(dirname "$0")/../../.."
COMMON=(--prosign-tokens --durations 8,12,12 --alpha 0.5 --kd-delay 4 --lr 3e-4 --warmup 1000 --steps 4000
  --farnsworth 0.05 1.8 --norm-causal 0.3 --norm-jitter-p 0.5 --norm-jitter 1.0
  --pileup-frac 0.25 --scene-mix s3 --channel-synth 0.9 --channel-bp 1.0 --channel-bw 40 70
  --channel-err 22 --ctc-gate 0.3 --ctc-gate-scope pileup --mid-start 0.3 --eval-pileup 24
  --long-frac 0.3 --long-dur 36 --long-carrier 0.5 --long-fading 0.5 --long-flutter 0.1
  --workers 14 --teacher-amp --compile --compile-teacher --fused-adam)
.venv/bin/python -m deepcw_distill.train --preset st96x4 --init models/s3/s1/best.pt \
  --out runs/s1_flt --seed 48 --bn-recal 0 "${COMMON[@]}" > runs/s1_flt.log 2>&1
.venv/bin/python scripts/bn_recal.py runs/s1_flt/best.pt --mix s3 --out models/s3/s1b/best.pt --no-eval
# (train.py now re-estimates at every eval, --bn-recal 100 by default; its own best.pt would differ a little)
