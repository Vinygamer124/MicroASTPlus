#!/usr/bin/env bash
# Tải ảnh từ URL (nếu có) vào manual_test/content|style
set -euo pipefail
get() {  # $1=url $2=thư mục $3=tên gốc
  [ -z "$1" ] && return 0
  mkdir -p "$2"; local tmp="$2/.dl"
  if [[ "$1" == *drive.google.com* ]]; then gdown --fuzzy "$1" -O "$tmp"; else curl -fsSL "$1" -o "$tmp"; fi
  case "$(file -b --mime-type "$tmp")" in
    image/png) e=png;; image/webp) e=webp;; image/bmp) e=bmp;; image/jpeg) e=jpg;;
    *) echo "URL không phải ảnh: $1" >&2; exit 1;;
  esac
  mv "$tmp" "$2/$3_url.$e"
}
get "${CONTENT_URL:-}" manual_test/content content
get "${STYLE_URL:-}" manual_test/style style
ls manual_test/content manual_test/style
