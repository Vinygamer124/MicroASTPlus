#!/usr/bin/env bash
# Clone code MicroAST gốc vào third_party/
set -euo pipefail
mkdir -p third_party
[ -d third_party/MicroAST ] || git clone --depth 1 https://github.com/EndyWon/MicroAST third_party/MicroAST
git -C third_party/MicroAST rev-parse HEAD
