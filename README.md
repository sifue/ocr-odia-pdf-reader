# OCR PDF Reader

Odia語PDFをOCRするPythonツールです。主対象は、低コントラストで劣化した古い新聞スキャンです。

現在の主経路は `tesseract` です。ページごとに紙面の暗さを見て `contrast` と `sharpen` の初期値を推定し、必要なページだけ追加探索してからOCRします。

## 前提条件

- Python 3.9.6 以上
- `tesseract` コマンド

## セットアップ

```bash
bash scripts/setup.sh
bash scripts/install_tesseract_odia.sh
```

## 使い方

### 推奨: 単一PDFを自動最適化つきでOCRする

```bash
source .venv/bin/activate
python3 -m ocr_pdf_reader \
  --input "pdf/Utkal Dipika v.39 (1904).part001.pdf" \
  --engine tesseract
```

`--pages` を省略すると全ページを実行します。

### ページ範囲を指定する

```bash
source .venv/bin/activate
python3 -m ocr_pdf_reader \
  --input "pdf/Utkal Dipika v.39 (1904).part001.pdf" \
  --pages "1-30" \
  --engine tesseract
```

### 複数ファイルをまとめて処理する

```bash
source .venv/bin/activate
python3 -m ocr_pdf_reader \
  --input "pdf/Utkal Dipika v.39 (1904).part001.pdf" \
  --input "pdf/Utkal Dipika v.39 (1904).part002.pdf" \
  --pages "1-5" \
  --engine tesseract
```

### フォルダ内のPDFをまとめて処理する

```bash
source .venv/bin/activate
python3 -m ocr_pdf_reader \
  --input "pdf" \
  --engine tesseract
```

### サブフォルダも含めて処理する

```bash
source .venv/bin/activate
python3 -m ocr_pdf_reader \
  --input "archive" \
  --recursive \
  --engine tesseract
```

### 固定値で実行する

```bash
source .venv/bin/activate
python3 -m ocr_pdf_reader \
  --input "pdf/Utkal Dipika v.39 (1904).part001.pdf" \
  --engine tesseract \
  --disable-preprocess-optimization \
  --contrast 2.2 \
  --sharpen 1.4
```

## 最適化アルゴリズム

各ページごとに以下を行います。

1. PDFページを300 DPIのグレースケール画像に描画
2. ページの暗さとコントラストから `contrast` / `sharpen` の初期値を推定
3. 前ページの最適値も候補に加える
4. 良い候補が早く見つかったページはそこで探索を打ち切る
5. 迷うページだけ `psm 6` と `grayscale` を限定的に試す
6. Tesseract結果の文字種統計を使ってスコア化
7. 最良前処理で最終OCR

現在の評価は次を重視します。

- Odia文字数
- Odia文字率
- 単語密度
- ラテン文字や数字の混入ペナルティ

## 前処理

OCR前に以下を実施します。

- グレースケール化
- コントラスト強調
- シャープ化
- Otsu法による自動2値化
- PNG化

既定値:

- `--dpi 300`
- `--image-mode binary`
- `--image-format png`

## 出力

OCR結果は `output/` 以下に保存されます。

- `*.txt`: ページごとのOCRテキスト
- `*.json`: OCR結果、選択された前処理、候補スコア

出力ファイル名には元PDF名、ページ範囲、エンジン名が入ります。

例:

- `Utkal Dipika v.39 (1904).part001_p1-40_tesseract.txt`
- `Utkal Dipika v.39 (1904).part002_p1-5_tesseract.json`

## 付録: Azure Vision

`azure-vision` バックエンドは残していますが、この資料では Odia本文の認識精度が低く、主用途には推奨しません。

詳細は [docs/design.md](/Users/soichiro_yoshimura/workspace/ocr-pdf-reader/docs/design.md) を参照してください。
