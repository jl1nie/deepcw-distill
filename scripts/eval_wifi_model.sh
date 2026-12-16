#!/bin/bash
# Score a model on the Wi-Fi evaluation corpora (docs/ja/wifi_eval.md) through the CoreS3's own
# path on the host (embedded/tiny decode_stream: resampler, lock, channel, int8 model):
#
#   scripts/eval_wifi_model.sh runs/st120la_ms/best.pt st120la_ms     # a checkpoint: exported first
#   scripts/eval_wifi_model.sh export/st120la.dcwt app                 # a .dcwt blob as it is
#
# Corpora (made with scripts/make_wifi_eval.py; any that is missing is skipped):
#   data/wifi_eval  the sweep          data/wifi_hard  --hard 20 --dur 120
#   data/wifi_tune  --tune 10 (dial)   data/wifi_cq    --cq 40 --dur 150 (our own transmissions)
# More with CORPORA="data/wifi_qso ..." (data/wifi_qso: --sweep 0 --qso 100 --seed 707, the S3 QSOs
# for model comparisons with scripts/compare_models.py).
# Logs go to <corpus>/host_<name>.log; the score of each corpus is printed with every log
# already there, so runs of other models line up beside it. Extra arguments go to
# decode_stream (e.g. --reset 4 --replay 2). ORT_LIB_PATH and friends as for the tiny tests.
set -euo pipefail
cd "$(dirname "$0")/.."
model=$1; name=$2; shift 2
PY=${PY:-.venv/bin/python}
if [[ $model == *.pt ]]; then
  blob=export/$name.dcwt
  $PY -m deepcw_distill.export "$model" --out "export/$name.onnx" >/dev/null
  $PY scripts/export_tiny.py "$model" --out "$blob" >/dev/null
else
  blob=$model
fi
for d in data/wifi_eval data/wifi_hard data/wifi_tune data/wifi_cq ${CORPORA:-}; do
  [ -f $d/stream.wav ] || continue
  extra=()
  [ -f $d/dial.txt ] && extra+=(--dial "$PWD/$d/dial.txt")
  [ -f $d/txrx.txt ] && extra+=(--txrx "$PWD/$d/txrx.txt")
  (cd embedded && cargo run -q --release -p distillcw-tiny --example decode_stream -- \
     "../$d/stream.wav" --blob "../$blob" "${extra[@]}" "$@" > "../$d/host_$name.log" 2>/dev/null)
  echo "== $d"
  $PY scripts/score_wifi_eval.py $d/manifest.json $(ls -tr $d/host_*.log) | grep -E "^(all|scene| {20})|by where"
done
