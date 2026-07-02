# 設計概要

## 目的

Odia語新聞PDFのOCR精度を、ページごとの前処理最適化で最大化することを目的とします。

## 主方針

- OCRエンジンの主経路は `tesseract`
- ページごとに `contrast` と `sharpen` を自動最適化
- 低コントラスト紙面向けに2値化を前提とする
- 単一PDFだけでなく、複数PDFとフォルダ入力を一括処理できるようにする

## 構成

- `ocr_pdf_reader/pdf_rasterizer.py`
  - PDF描画と前処理
- `ocr_pdf_reader/tesseract_ocr.py`
  - Tesseract OCR実行
- `ocr_pdf_reader/preprocess_optimizer.py`
  - ページごとの前処理探索
- `ocr_pdf_reader/cli.py`
  - 実行制御と保存

## 入力モデル

- `--input` は複数指定可能
- `--input` がPDFならそのファイルを処理
- `--input` がフォルダなら配下のPDFを列挙して処理
- `--recursive` 指定時はサブフォルダも探索
- `--pages` 省略時は各PDFの全ページを自動選択

## 最適化アルゴリズム

各ページごとに以下を実行します。

1. 300 DPIのグレースケール画像を生成
2. ページの暗さと標準偏差から初期 `contrast` / `sharpen` を推定
3. 前ページの最適値も候補に加える
4. 良い候補が早く見つかれば探索を打ち切る
5. 迷うページだけ `psm 6` と `grayscale` を追加評価
6. 候補ごとのOCR出力を文字種統計でスコア化
7. 最良候補で最終OCR

## スコア指標

- Odia文字率を高く評価
- Odia文字数を高く評価
- 単語密度を補助指標として評価
- ラテン文字、数字、非Odia文字を減点

## 前処理

- グレースケール化
- コントラスト強調
- シャープ化
- Otsu法による2値化
- PNG化

## Azure Visionの位置づけ

- 互換確認用の付録的バックエンド
- この資料では主用途に適さない
