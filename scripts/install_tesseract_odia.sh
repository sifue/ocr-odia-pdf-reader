#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

mkdir -p "$ROOT_DIR/tessdata"
curl -L https://github.com/tesseract-ocr/tessdata_best/raw/main/ori.traineddata \
  -o "$ROOT_DIR/tessdata/ori.traineddata"

echo "Odia用の traineddata を $ROOT_DIR/tessdata/ori.traineddata に保存しました。"
