#!/usr/bin/env bash
# Workflow Setup: tải code, trọng số gốc, dataset -> đẩy lên Release "resources"
set -euo pipefail
WEIGHTS_URL="${WEIGHTS_URL:-}"
bash scripts/fetch_microast.sh | tee setup_commit.txt
# Ghi lại API MicroAST để dễ chỉnh src/adapter.py nếu cần
grep -nE "^(class|def) |def forward" third_party/MicroAST/net_microAST.py > microast_api.txt || true

mkdir -p models_orig
if [ -n "$WEIGHTS_URL" ]; then
  if [[ "$WEIGHTS_URL" == *drive.google.com* ]]; then gdown --fuzzy "$WEIGHTS_URL" -O w.download
  else curl -L "$WEIGHTS_URL" -o w.download; fi
  case "$(file -b w.download)" in
    Zip*) unzip -o w.download -d models_orig ;;
    gzip*|POSIX\ tar*) tar xf w.download -C models_orig ;;
    *) cp w.download models_orig/ ;;
  esac
fi
# Nếu repo đã kèm trọng số thì dùng luôn
if ! ls models_orig/*/* models_orig/* >/dev/null 2>&1; then
  find third_party/MicroAST -name "*.pth*" -not -path "*/.git/*" -exec cp {} models_orig/ \; || true
fi
python - <<'PY'
import glob
need=["content_encoder","style_encoder","modulator","decoder"]
fs=glob.glob("models_orig/**/*",recursive=True)
miss=[n for n in need if not any(n in f for f in fs)]
assert not miss, f"Thiếu trọng số MicroAST gốc: {miss}. Điền input weights_url (link tải models trong README MicroAST)."
PY
tar czf weights.tar.gz models_orig

python src/prepare_data.py --coco "${COCO_COUNT:-20000}" --wikiart "${WIKIART_COUNT:-20000}" \
  --div2k "${USE_DIV2K:-true}" --dtd "${USE_DTD:-true}"
tar czf - data | split -b 1900M - data.tar.gz.part-

gh release view resources >/dev/null 2>&1 || gh release create resources --title "resources" --notes "Dataset + trọng số gốc (tự động)"
gh release upload resources weights.tar.gz data.tar.gz.part-* setup_commit.txt microast_api.txt --clobber
echo "Setup xong."
