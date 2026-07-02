from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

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
        description="PDFの指定ページ範囲をOCRします。複数ファイル入力、フォルダ入力、全ページ実行に対応しています。"
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="OCR対象のPDFまたはPDFを含むフォルダ。複数指定可能",
    )
    parser.add_argument(
        "--pages",
        default=None,
        help="対象ページ範囲。省略時は全ページ。例: 1-30 または 1,3,5-8",
    )
    parser.add_argument(
        "--all-pages",
        action="store_true",
        help="全ページを対象にします。--pages を省略した場合と同義です",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="フォルダ入力時にサブフォルダも再帰的に探索します",
    )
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
        input_targets = [Path(raw_input).expanduser().resolve() for raw_input in args.input]
        output_dir = Path(args.output_dir).expanduser().resolve()
        env_file = Path(args.env_file).expanduser().resolve()

        pdf_paths = _collect_pdf_paths(input_targets, recursive=args.recursive)
        if not pdf_paths:
            parser.error("入力からPDFファイルを見つけられませんでした。")

        if args.pages and args.all_pages:
            parser.error("--pages と --all-pages は同時に指定できません。")

        rasterizer = PdfRasterizer(
            max_file_size_bytes=int(args.max_image_size_mb * 1024 * 1024),
            initial_dpi=args.dpi,
            image_mode=args.image_mode,
            preferred_format=args.image_format,
            contrast_factor=args.contrast,
            sharpen_factor=args.sharpen,
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        azure_client = None
        if args.engine == "azure-vision":
            config = load_azure_config(env_file=env_file if env_file.exists() else None)
            azure_client = AzureReadClient(config=config)

        tesseract_engine = None
        if args.engine == "tesseract":
            tesseract_engine = TesseractOcrEngine(
                language=args.tesseract_lang,
                tessdata_dir=Path(args.tessdata_dir),
                psm=args.tesseract_psm,
            )

        file_progress = tqdm(total=len(pdf_paths), desc="PDF処理中", unit="file")
        try:
            for pdf_path in pdf_paths:
                process_single_pdf(
                    input_path=pdf_path,
                    output_dir=output_dir,
                    rasterizer=rasterizer,
                    engine=args.engine,
                    azure_client=azure_client,
                    tesseract_engine=tesseract_engine,
                    pages_arg=args.pages,
                    all_pages=args.all_pages,
                    poll_interval=args.poll_interval,
                    timeout=args.timeout,
                    language=args.language,
                    optimize_preprocess=not args.disable_preprocess_optimization,
                )
                file_progress.update(1)
        finally:
            file_progress.close()

        return 0
    except Exception as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 1


def process_single_pdf(
    input_path: Path,
    output_dir: Path,
    rasterizer: PdfRasterizer,
    engine: str,
    azure_client: AzureReadClient | None,
    tesseract_engine: TesseractOcrEngine | None,
    pages_arg: str | None,
    all_pages: bool,
    poll_interval: float,
    timeout: int,
    language: str | None,
    optimize_preprocess: bool,
) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"指定されたPDFファイルが存在しません: {input_path}")

    total_pages = _read_total_pages(input_path)
    normalized_pages, page_numbers = _resolve_page_selection(
        pages_arg=pages_arg,
        all_pages=all_pages,
        total_pages=total_pages,
    )

    if engine == "azure-vision":
        if azure_client is None:
            raise RuntimeError("Azure OCR クライアントが初期化されていません。")
        rasterized_pages = rasterizer.rasterize_pages(input_path, page_numbers)
        result = run_azure_ocr_for_pages(
            client=azure_client,
            rasterized_pages=rasterized_pages,
            language=language,
            poll_interval=poll_interval,
            timeout=timeout,
        )
    else:
        if tesseract_engine is None:
            raise RuntimeError("Tesseract OCR エンジンが初期化されていません。")
        result = run_tesseract_ocr_for_pages(
            engine=tesseract_engine,
            rasterizer=rasterizer,
            input_path=input_path,
            page_numbers=page_numbers,
            optimize_preprocess=optimize_preprocess,
        )

    text_output = format_ocr_text(result["page_results"])
    json_output = build_persisted_result(
        page_results=result["page_results"],
        page_images=result["page_images"],
        input_path=input_path,
        requested_pages=normalized_pages,
        total_pages=total_pages,
        engine=engine,
        optimization=result.get("optimization", []),
    )

    output_prefix = f"{input_path.stem}_p{normalized_pages.replace(',', '_')}_{engine}"
    text_path = output_dir / f"{output_prefix}.txt"
    json_path = output_dir / f"{output_prefix}.json"

    text_path.write_text(text_output, encoding="utf-8")
    json_path.write_text(json.dumps(json_output, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"OCRテキストを保存しました: {text_path}")
    print(f"APIレスポンスJSONを保存しました: {json_path}")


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


def _collect_pdf_paths(input_targets: Sequence[Path], recursive: bool) -> List[Path]:
    pdf_paths: List[Path] = []
    seen_paths = set()

    for target in input_targets:
        if not target.exists():
            raise FileNotFoundError(f"指定された入力が存在しません: {target}")

        if target.is_file():
            if target.suffix.lower() != ".pdf":
                raise ValueError(f"PDFではないファイルが指定されました: {target}")
            resolved = target.resolve()
            if resolved not in seen_paths:
                pdf_paths.append(resolved)
                seen_paths.add(resolved)
            continue

        pattern = "**/*.pdf" if recursive else "*.pdf"
        for pdf_path in sorted(target.glob(pattern)):
            resolved = pdf_path.resolve()
            if resolved not in seen_paths:
                pdf_paths.append(resolved)
                seen_paths.add(resolved)

    return pdf_paths


def _resolve_page_selection(
    pages_arg: str | None,
    all_pages: bool,
    total_pages: int,
) -> tuple[str, List[int]]:
    if all_pages or not pages_arg:
        all_pages_text = f"1-{total_pages}"
        return all_pages_text, list(range(1, total_pages + 1))

    normalized_pages = normalize_page_ranges(pages_arg)
    page_numbers = parse_page_ranges(normalized_pages)
    ensure_pages_within_limit(page_numbers, total_pages)
    return normalized_pages, page_numbers


def _read_total_pages(pdf_path: Path) -> int:
    reader = PdfReader(str(pdf_path))
    return len(reader.pages)
