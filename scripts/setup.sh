#!/usr/bin/env bash
# Fetch the DeepCW teacher model (MIT, e04/deepcw-engine) into third_party/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
if [ ! -d third_party/deepcw-engine/.git ]; then
  git clone --depth 1 https://github.com/e04/deepcw-engine.git third_party/deepcw-engine
else
  git -C third_party/deepcw-engine pull --ff-only
fi
ls -la third_party/deepcw-engine/*.onnx
