# セットアップ手順

## 1. 仮想環境の作成と依存関係の導入

```bash
bash scripts/setup.sh
```

## 2. Odia用Tesseractデータの導入

```bash
bash scripts/install_tesseract_odia.sh
```

## 3. OCRの実行

```bash
source .venv/bin/activate
python3 -m ocr_pdf_reader \
  --input "pdf/Utkal Dipika v.39 (1904).part001.pdf" \
  --engine tesseract
```

補足:

- `--pages` を省略すると全ページを実行
- `--input` は複数回指定可能
- `--input` にフォルダを渡すと中のPDFを順次処理

## 4. 出力確認

```bash
ls output
```
