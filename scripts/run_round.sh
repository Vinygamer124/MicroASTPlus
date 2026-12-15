#!/usr/bin/env bash
# Một round: train -> eval/report -> ONNX -> đóng gói
set -euo pipefail
MINUTES="${MINUTES:?}"; DURATION="${DURATION:-?}"
ROUND=1; [ -f state/state.json ] && ROUND=$(( $(python -c "import json;print(json.load(open('state/state.json')).get('round',0))") + 1 ))
START=models_orig; CKPT=""
if [ -f state/ckpt.pt ]; then START=state/models; CKPT=state/ckpt.pt; fi
mkdir -p out
python src/train_plus.py --start "$START" ${CKPT:+--ckpt "$CKPT"} --out out/models --minutes "$MINUTES" --round "$ROUND"
mv out/train_meta.json out/train_meta.json 2>/dev/null || true
python src/evaluate.py --new out/models --meta out/train_meta.json --duration "$DURATION"
python src/export_onnx.py --models out/models --out out/MicroAST-Plus.onnx || echo "ONNX export lỗi — xem log, có thể cần chỉnh adapter" >&2
# gói state + báo cáo
mkdir -p pack/state && cp -r out/models pack/state/models && cp out/ckpt.pt pack/state/ckpt.pt
tar czf ckpt.tar.gz -C pack/state .
cp state/state.json state.json
(cd out/report && zip -qr ../../report_images.zip images && cd ../..)
echo "round=$ROUND" >> "${GITHUB_OUTPUT:-/dev/null}"
