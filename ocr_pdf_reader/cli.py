from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from pypdf import PdfReader
from tqdm import tqdm

from .azure_read_client import AzureReadClient
from .config import load_azure_config
from .page_range import ensure_pages_within_limit, normalize_page_ranges, parse_page_ranges
from .pdf_rasterizer import PdfRasterizer, RasterizedPage
from .preprocess_optimizer import OptimizedPageResult, TesseractPreprocessOptimizer
from .tesseract_ocr import TesseractOcrEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PDFの指定ページ範囲をOCRします。Azure Vision と Tesseract を選択できます。"
    )
    parser.add_argument("--input", required=True, help="OCR対象のPDFファイルパス")
    parser.add_argument("--pages", required=True, help="対象ページ範囲。例: 1-30 または 1,3,5-8")
    parser.add_argument("--output-dir", default="output", help="OCR結果の出力先ディレクトリ")
    parser.add_argument(
        "--engine",
        choices=["tesseract", "azure-vision"],
        default="tesseract",
        help="OCRエンジン。Odia文書では tesseract を推奨",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Azure Read API に明示的な言語コードを指定する場合のみ使用",
    )
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Azure OCRのポーリング間隔秒数")
    parser.add_argument("--timeout", type=int, default=900, help="Azure OCR完了待機のタイムアウト秒数")
    parser.add_argument("--env-file", default=".env", help=".env ファイルのパス")
    parser.add_argument("--dpi", type=int, default=300, help="画像化の初期DPI")
    parser.add_argument(
        "--max-image-size-mb",
        type=float,
        default=3.8,
        help="Azure送信用に1ページ画像をこのサイズ以下へ圧縮します",
    )
    parser.add_argument(
        "--image-mode",
        choices=["binary", "grayscale"],
        default="binary",
        help="OCR前処理の画像モード",
    )
    parser.add_argument(
        "--image-format",
        choices=["png", "jpeg"],
        default="png",
        help="OCRに渡す画像形式",
    )
    parser.add_argument(
        "--contrast",
        type=float,
        default=2.2,
        help="最適化を使わない場合の固定コントラスト係数",
    )
    parser.add_argument(
        "--sharpen",
        type=float,
        default=1.4,
        help="最適化を使わない場合の固定シャープ化係数",
    )
    parser.add_argument(
        "--disable-preprocess-optimization",
        action="store_true",
        help="ページごとの contrast/sharpen 最適化を無効化します",
    )
    parser.add_argument("--tessdata-dir", default="tessdata", help="Tesseractのtraineddataディレクトリ")
    parser.add_argument("--tesseract-lang", default="ori", help="Tesseractの言語コード")
    parser.add_argument("--tesseract-psm", type=int, default=4, help="TesseractのPSM値")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        input_path = Path(args.input).expanduser().resolve()
        output_dir = Path(args.output_dir).expanduser().resolve()
        env_file = Path(args.env_file).expanduser().resolve()

        if not input_path.exists():
            parser.error(f"指定されたPDFファイルが存在しません: {input_path}")

        normalized_pages = normalize_page_ranges(args.pages)
        page_numbers = parse_page_ranges(normalized_pages)
        total_pages = _read_total_pages(input_path)
        ensure_pages_within_limit(page_numbers, total_pages)

        rasterizer = PdfRasterizer(
            max_file_size_bytes=int(args.max_image_size_mb * 1024 * 1024),
            initial_dpi=args.dpi,
            image_mode=args.image_mode,
            preferred_format=args.image_format,
            contrast_factor=args.contrast,
            sharpen_factor=args.sharpen,
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        if args.engine == "azure-vision":
            rasterized_pages = rasterizer.rasterize_pages(input_path, page_numbers)
            config = load_azure_config(env_file=env_file if env_file.exists() else None)
            client = AzureReadClient(config=config)
            result = run_azure_ocr_for_pages(
                client=client,
                rasterized_pages=rasterized_pages,
                language=args.language,
                poll_interval=args.poll_interval,
                timeout=args.timeout,
            )
        else:
            engine = TesseractOcrEngine(
                language=args.tesseract_lang,
                tessdata_dir=Path(args.tessdata_dir),
                psm=args.tesseract_psm,
            )
            result = run_tesseract_ocr_for_pages(
                engine=engine,
                rasterizer=rasterizer,
                input_path=input_path,
                page_numbers=page_numbers,
                optimize_preprocess=not args.disable_preprocess_optimization,
            )

        text_output = format_ocr_text(result["page_results"])
        json_output = build_persisted_result(
            page_results=result["page_results"],
            page_images=result["page_images"],
            input_path=input_path,
            requested_pages=normalized_pages,
            total_pages=total_pages,
            engine=args.engine,
            optimization=result.get("optimization", []),
        )

        output_prefix = f"{input_path.stem}_p{normalized_pages.replace(',', '_')}_{args.engine}"
        text_path = output_dir / f"{output_prefix}.txt"
        json_path = output_dir / f"{output_prefix}.json"

        text_path.write_text(text_output, encoding="utf-8")
        json_path.write_text(json.dumps(json_output, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"OCRテキストを保存しました: {text_path}")
        print(f"APIレスポンスJSONを保存しました: {json_path}")
        return 0
    except Exception as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 1


def run_azure_ocr_for_pages(
    client: AzureReadClient,
    rasterized_pages: List[RasterizedPage],
    language: str | None,
    poll_interval: float,
    timeout: int,
) -> Dict[str, Any]:
    page_results: List[Dict[str, Any]] = []
    page_images: List[Dict[str, Any]] = []
    progress_bar = tqdm(total=len(rasterized_pages), desc="Azure OCR 実行中", unit="page")

    try:
        for rasterized_page in rasterized_pages:
            status_holder = {"value": ""}

            def on_progress(status: str) -> None:
                if status and status != status_holder["value"]:
                    progress_bar.set_postfix_str(f"page={rasterized_page.page_number} {status}")
                    status_holder["value"] = status

            operation_location = client.submit_image(
                image_bytes=rasterized_page.image_bytes,
                content_type=f"image/{rasterized_page.image_format}",
                language=language,
            )
            result = client.poll_result(
                operation_location=operation_location,
                poll_interval_seconds=poll_interval,
                max_wait_seconds=timeout,
                progress_callback=on_progress,
            )
            page_results.append(remap_page_result(result, source_page_number=rasterized_page.page_number))
            page_images.append(_page_image_metadata(rasterized_page))
            progress_bar.update(1)
    finally:
        progress_bar.close()

    return {"page_results": page_results, "page_images": page_images}


def run_tesseract_ocr_for_pages(
    engine: TesseractOcrEngine,
    rasterizer: PdfRasterizer,
    input_path: Path,
    page_numbers: List[int],
    optimize_preprocess: bool,
) -> Dict[str, Any]:
    if not optimize_preprocess:
        rasterized_pages = rasterizer.rasterize_pages(input_path, page_numbers)
        progress_bar = tqdm(total=len(rasterized_pages), desc="Tesseract OCR 実行中", unit="page")
        try:
            result = engine.run_pages(rasterized_pages)
            progress_bar.update(len(rasterized_pages))
            result["optimization"] = []
            return result
        finally:
            progress_bar.close()

    base_pages = rasterizer.render_base_pages(input_path, page_numbers)
    optimizer = TesseractPreprocessOptimizer(rasterizer=rasterizer, tesseract_engine=engine)

    optimization_progress = tqdm(total=1, desc="前処理最適化中", unit="job")
    try:
        optimized_pages = optimizer.optimize_pages(base_pages)
        optimization_progress.update(1)
    finally:
        optimization_progress.close()

    rasterized_pages = [optimized_page.rasterized_page for optimized_page in optimized_pages]
    psm_overrides = {
        optimized_page.rasterized_page.page_number: optimized_page.selected_psm
        for optimized_page in optimized_pages
    }
    progress_bar = tqdm(total=len(rasterized_pages), desc="Tesseract OCR 実行中", unit="page")
    try:
        result = engine.run_pages(rasterized_pages, page_psm_overrides=psm_overrides)
        progress_bar.update(len(rasterized_pages))
    finally:
        progress_bar.close()

    result["optimization"] = [
        {
            "page_number": optimized_page.rasterized_page.page_number,
            "selected_contrast": optimized_page.rasterized_page.contrast_factor,
            "selected_sharpen": optimized_page.rasterized_page.sharpen_factor,
            "selected_threshold": optimized_page.rasterized_page.threshold,
            "selected_image_mode": optimized_page.rasterized_page.image_mode,
            "selected_psm": optimized_page.selected_psm,
            "selected_score": optimized_page.analysis.score,
            "selected_average_confidence": optimized_page.analysis.average_confidence,
            "selected_odia_chars": optimized_page.analysis.odia_chars,
            "candidates": optimized_page.evaluated_profiles,
        }
        for optimized_page in optimized_pages
    ]
    return result


def remap_page_result(result: Dict[str, Any], source_page_number: int) -> Dict[str, Any]:
    analyze_result = result.get("analyzeResult", {})
    read_results = analyze_result.get("readResults", [])
    for page in read_results:
        page["page"] = source_page_number
        result["engine"] = "azure-vision"
    return result


def format_ocr_text(page_results: List[Dict[str, Any]]) -> str:
    blocks = []
    for result in page_results:
        if result.get("engine") == "tesseract":
            page_number = result.get("page_number", "?")
            page_text = str(result.get("text", "")).strip()
            blocks.append("\n".join([f"=== Page {page_number} ===", page_text]).strip())
            continue

        read_results: List[Dict[str, Any]] = result.get("analyzeResult", {}).get("readResults", [])
        for page in read_results:
            page_number = page.get("page", "?")
            lines = page.get("lines", [])
            page_lines = [line.get("text", "") for line in lines]
            blocks.append("\n".join([f"=== Page {page_number} ===", *page_lines]).strip())

    return "\n\n".join(blocks).strip() + "\n"


def build_persisted_result(
    page_results: List[Dict[str, Any]],
    page_images: List[Dict[str, Any]],
    input_path: Path,
    requested_pages: str,
    total_pages: int,
    engine: str,
    optimization: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "source_file": str(input_path),
        "requested_pages": requested_pages,
        "total_pages": total_pages,
        "engine": engine,
        "status": "succeeded",
        "page_images": page_images,
        "page_results": page_results,
        "optimization": optimization,
    }


def _page_image_metadata(rasterized_page: RasterizedPage) -> Dict[str, Any]:
    return {
        "page_number": rasterized_page.page_number,
        "width": rasterized_page.width,
        "height": rasterized_page.height,
        "file_size_bytes": rasterized_page.file_size_bytes,
        "dpi": rasterized_page.dpi,
        "quality": rasterized_page.quality,
        "image_format": rasterized_page.image_format,
        "image_mode": rasterized_page.image_mode,
        "threshold": rasterized_page.threshold,
        "contrast_factor": rasterized_page.contrast_factor,
        "sharpen_factor": rasterized_page.sharpen_factor,
    }


def _read_total_pages(pdf_path: Path) -> int:
    reader = PdfReader(str(pdf_path))
    return len(reader.pages)
