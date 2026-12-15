#!/usr/bin/env bash
# Tải resources + state (nếu có) về runner
set -euo pipefail
bash scripts/fetch_microast.sh
gh release download resources --clobber -p "weights.tar.gz" -p "data.tar.gz.part-*"
tar xzf weights.tar.gz
cat data.tar.gz.part-* | tar xzf -
rm -f data.tar.gz.part-* weights.tar.gz
mkdir -p state
if gh release download state --clobber -D state 2>/dev/null; then
  tar xzf state/ckpt.tar.gz -C state 2>/dev/null || true
fi
ls state || true
