#!/usr/bin/env bash
# Chỉ tải trọng số (không tải dataset): MicroAST gốc + MicroAST-Plus (latest = state, final = bản cuối)
set -euo pipefail
WEIGHTS="${1:-latest}"
bash scripts/fetch_microast.sh
gh release download resources --clobber -p "weights.tar.gz"
tar xzf weights.tar.gz && rm -f weights.tar.gz
mkdir -p state/models
if [ "$WEIGHTS" = "final" ]; then
  gh release download microast-plus-final --clobber -p "MicroAST-Plus-weights.zip" -D state \
    || { echo "Chưa có release microast-plus-final — chọn weights=latest hoặc train tới khi dừng." >&2; exit 1; }
  unzip -oq state/MicroAST-Plus-weights.zip -d state/models
else
  gh release download state --clobber -p "ckpt.tar.gz" -D state \
    || { echo "Chưa có trọng số Plus — chạy workflow Automatic Training ít nhất 1 round." >&2; exit 1; }
  tar xzf state/ckpt.tar.gz -C state
fi
ls state/models | grep -q decoder || { echo "Không thấy trọng số Plus trong state/models" >&2; exit 1; }
ls state/models
