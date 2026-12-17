#!/usr/bin/env bash
# Một round: run_round.sh train  →  (workflow xuất ONNX)  →  run_round.sh report
set -euo pipefail
STAGE="${1:?train|report}"; DURATION="${DURATION:-?}"
if [ "$STAGE" = train ]; then
  MINUTES="${MINUTES:?}"
  ROUND=1; [ -f state/state.json ] && ROUND=$(( $(python -c "import json;print(json.load(open('state/state.json')).get('round',0))") + 1 ))
  START=models_orig; CKPT=""
  if [ -f state/ckpt.pt ]; then START=state/models; CKPT=state/ckpt.pt; fi
  mkdir -p out
  python src/train_plus.py --start "$START" ${CKPT:+--ckpt "$CKPT"} --out out/models --minutes "$MINUTES" --round "$ROUND"
  exit 0
fi
python src/evaluate.py --new out/models --meta out/train_meta.json --duration "$DURATION"
# gói state + báo cáo
mkdir -p pack/state && cp -r out/models pack/state/models && cp out/ckpt.pt pack/state/ckpt.pt
tar czf ckpt.tar.gz -C pack/state .
cp state/state.json state.json
(cd out/report && zip -qr ../../report_images.zip images && cd ../..)
