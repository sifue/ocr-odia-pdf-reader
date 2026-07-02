from __future__ import annotations

import os
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .pdf_rasterizer import RasterizedPage


@dataclass(frozen=True)
class TesseractPageAnalysis:
    text_preview: str
    average_confidence: float
    word_count: int
    odia_chars: int
    latin_chars: int
    digit_chars: int
    other_letter_chars: int
    score: float


class TesseractOcrEngine:
    """Tesseract CLI を利用してOCRする。"""

    def __init__(
        self,
        language: str = "ori",
        tessdata_dir: Optional[Path] = None,
        psm: int = 4,
    ) -> None:
        self._language = language
        self._tessdata_dir = tessdata_dir
        self._psm = psm

    def run_pages(
        self,
        rasterized_pages: List[RasterizedPage],
        page_psm_overrides: Optional[Dict[int, int]] = None,
    ) -> Dict[str, List[Dict[str, object]]]:
        page_results: List[Dict[str, object]] = []
        page_images: List[Dict[str, object]] = []

        for rasterized_page in rasterized_pages:
            text = self.run_page_text(
                rasterized_page,
                psm_override=(page_psm_overrides or {}).get(rasterized_page.page_number),
            )
            page_results.append(
                {
                    "status": "succeeded",
                    "engine": "tesseract",
                    "page_number": rasterized_page.page_number,
                    "text": text,
                }
            )
            page_images.append(_page_image_metadata(rasterized_page))

        return {
            "page_results": page_results,
            "page_images": page_images,
        }

    def analyze_page(
        self,
        rasterized_page: RasterizedPage,
        psm_override: Optional[int] = None,
    ) -> TesseractPageAnalysis:
        """文字種の統計から前処理候補の良し悪しを評価する。"""
        preview_text = self.run_page_text(rasterized_page, psm_override=psm_override)
        words = preview_text.split()
        average_confidence = 0.0

        odia_chars = 0
        latin_chars = 0
        digit_chars = 0
        other_letter_chars = 0

        for character in preview_text:
            if character.isdigit():
                digit_chars += 1
                continue
            if "\u0b00" <= character <= "\u0b7f":
                odia_chars += 1
                continue
            category = unicodedata.category(character)
            if category.startswith("L"):
                if "LATIN" in unicodedata.name(character, ""):
                    latin_chars += 1
                else:
                    other_letter_chars += 1

        score = _compute_page_score(
            average_confidence=average_confidence,
            odia_chars=odia_chars,
            latin_chars=latin_chars,
            digit_chars=digit_chars,
            other_letter_chars=other_letter_chars,
            word_count=len(words),
        )

        return TesseractPageAnalysis(
            text_preview=preview_text,
            average_confidence=average_confidence,
            word_count=len(words),
            odia_chars=odia_chars,
            latin_chars=latin_chars,
            digit_chars=digit_chars,
            other_letter_chars=other_letter_chars,
            score=score,
        )

    def run_page_text(self, rasterized_page: RasterizedPage, psm_override: Optional[int] = None) -> str:
        suffix = ".png" if rasterized_page.image_format == "png" else ".jpg"
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir_path = Path(temp_dir)
            temp_path = temp_dir_path / f"page{suffix}"
            temp_path.write_bytes(rasterized_page.image_bytes)

            env = os.environ.copy()
            if self._tessdata_dir is not None:
                env["TESSDATA_PREFIX"] = str(self._tessdata_dir.resolve())

            command = [
                "tesseract",
                str(temp_path),
                "stdout",
                "-l",
                self._language,
                "--psm",
                str(self._psm if psm_override is None else psm_override),
            ]

            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                env=env,
            )

            if completed.returncode != 0:
                raise RuntimeError(f"Tesseract OCR に失敗しました: {completed.stderr.strip()}")

            return completed.stdout


def _compute_page_score(
    average_confidence: float,
    odia_chars: int,
    latin_chars: int,
    digit_chars: int,
    other_letter_chars: int,
    word_count: int,
) -> float:
    total_letters = odia_chars + latin_chars + other_letter_chars
    odia_ratio = odia_chars / total_letters if total_letters else 0.0
    latin_ratio = latin_chars / total_letters if total_letters else 0.0
    other_ratio = other_letter_chars / total_letters if total_letters else 0.0
    digit_ratio = digit_chars / max(odia_chars + latin_chars + digit_chars + other_letter_chars, 1)
    odia_coverage = min(odia_chars / 900, 1.0)
    word_density = min(word_count / 180, 1.0)

    score = (
        average_confidence * 0.15
        + odia_ratio * 0.45
        + odia_coverage * 0.25
        + word_density * 0.15
        - latin_ratio * 0.12
        - other_ratio * 0.06
        - digit_ratio * 0.07
    )

    if odia_chars >= 80:
        score += 0.08
    if odia_chars < 10 and latin_chars > 40:
        score -= 0.08

    return score


def _page_image_metadata(rasterized_page: RasterizedPage) -> Dict[str, object]:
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
