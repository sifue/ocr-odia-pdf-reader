from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from PIL import ImageStat

from .pdf_rasterizer import BasePageImage, PdfRasterizer, RasterizedPage
from .tesseract_ocr import TesseractOcrEngine, TesseractPageAnalysis


@dataclass(frozen=True)
class PreprocessProfile:
    contrast: float
    sharpen: float
    image_mode: str = "binary"
    psm: int = 4


@dataclass(frozen=True)
class OptimizedPageResult:
    rasterized_page: RasterizedPage
    analysis: TesseractPageAnalysis
    selected_psm: int
    evaluated_profiles: List[Dict[str, float | str | int]]


class TesseractPreprocessOptimizer:
    """文書全体の暗さと前ページの結果を使って高速に前処理最適化する。"""

    def __init__(
        self,
        rasterizer: PdfRasterizer,
        tesseract_engine: TesseractOcrEngine,
    ) -> None:
        self._rasterizer = rasterizer
        self._tesseract_engine = tesseract_engine

    def optimize_pages(self, base_pages: List[BasePageImage]) -> List[OptimizedPageResult]:
        document_profile = self._estimate_document_profile(base_pages)
        results: List[OptimizedPageResult] = []
        previous_profile: PreprocessProfile | None = None

        for base_page in base_pages:
            page_result = self.optimize_page(
                base_page=base_page,
                document_profile=document_profile,
                previous_profile=previous_profile,
            )
            results.append(page_result)
            previous_profile = PreprocessProfile(
                contrast=page_result.rasterized_page.contrast_factor,
                sharpen=page_result.rasterized_page.sharpen_factor,
                image_mode=page_result.rasterized_page.image_mode,
                psm=page_result.selected_psm,
            )

        return results

    def optimize_page(
        self,
        base_page: BasePageImage,
        document_profile: PreprocessProfile,
        previous_profile: PreprocessProfile | None,
    ) -> OptimizedPageResult:
        predicted_profile = self._predict_profile(base_page, document_profile)

        evaluated: Dict[Tuple[float, float, str, int], Tuple[RasterizedPage, TesseractPageAnalysis]] = {}

        seed_profiles = [predicted_profile]
        if previous_profile is not None:
            seed_profiles.append(previous_profile)
        seed_best = self._evaluate_profiles(base_page, seed_profiles, evaluated)
        _, seed_analysis = evaluated[_profile_key(seed_best)]

        if seed_analysis.score >= 0.92 and seed_analysis.odia_chars >= 1800:
            rasterized_page, analysis = evaluated[_profile_key(seed_best)]
            return OptimizedPageResult(
                rasterized_page=rasterized_page,
                analysis=analysis,
                selected_psm=seed_best.psm,
                evaluated_profiles=_serialize_profiles(evaluated),
            )

        if seed_analysis.latin_chars > seed_analysis.odia_chars and seed_analysis.odia_chars < 300:
            additional_profiles = [document_profile]
        else:
            additional_profiles = [
                document_profile,
                PreprocessProfile(
                    contrast=_round_profile_value(seed_best.contrast - 0.2),
                    sharpen=seed_best.sharpen,
                    image_mode="binary",
                    psm=4,
                ),
                PreprocessProfile(
                    contrast=_round_profile_value(seed_best.contrast + 0.2),
                    sharpen=seed_best.sharpen,
                    image_mode="binary",
                    psm=4,
                ),
                PreprocessProfile(
                    contrast=seed_best.contrast,
                    sharpen=_round_profile_value(max(1.0, seed_best.sharpen - 0.2)),
                    image_mode="binary",
                    psm=4,
                ),
                PreprocessProfile(
                    contrast=seed_best.contrast,
                    sharpen=_round_profile_value(seed_best.sharpen + 0.2),
                    image_mode="binary",
                    psm=4,
                ),
            ]

        best_profile = self._evaluate_profiles(base_page, additional_profiles, evaluated)

        _, best_analysis = evaluated[_profile_key(best_profile)]
        if (
            best_analysis.score < 0.88
            and best_analysis.odia_chars < 1200
            and best_analysis.latin_chars < 600
        ):
            fallback_profiles = [
                PreprocessProfile(
                    contrast=best_profile.contrast,
                    sharpen=best_profile.sharpen,
                    image_mode="binary",
                    psm=6,
                ),
                PreprocessProfile(
                    contrast=best_profile.contrast,
                    sharpen=best_profile.sharpen,
                    image_mode="grayscale",
                    psm=4,
                ),
                PreprocessProfile(
                    contrast=best_profile.contrast,
                    sharpen=best_profile.sharpen,
                    image_mode="grayscale",
                    psm=6,
                ),
            ]
            best_profile = self._evaluate_profiles(base_page, fallback_profiles, evaluated)

        rasterized_page, analysis = evaluated[_profile_key(best_profile)]

        return OptimizedPageResult(
            rasterized_page=rasterized_page,
            analysis=analysis,
            selected_psm=best_profile.psm,
            evaluated_profiles=_serialize_profiles(evaluated),
        )

    def _estimate_document_profile(self, base_pages: List[BasePageImage]) -> PreprocessProfile:
        darkness_values = []
        contrast_values = []
        for base_page in base_pages:
            darkness, contrast_level = _compute_image_statistics(base_page)
            darkness_values.append(darkness)
            contrast_values.append(contrast_level)

        average_darkness = sum(darkness_values) / len(darkness_values)
        average_contrast = sum(contrast_values) / len(contrast_values)
        return _profile_from_statistics(average_darkness, average_contrast)

    def _predict_profile(self, base_page: BasePageImage, document_profile: PreprocessProfile) -> PreprocessProfile:
        darkness, contrast_level = _compute_image_statistics(base_page)
        predicted = _profile_from_statistics(darkness, contrast_level)
        return PreprocessProfile(
            contrast=_blend_values(predicted.contrast, document_profile.contrast, weight=0.75),
            sharpen=_blend_values(predicted.sharpen, document_profile.sharpen, weight=0.75),
            image_mode="binary",
            psm=4,
        )

    def _evaluate_profiles(
        self,
        base_page: BasePageImage,
        profiles: Iterable[PreprocessProfile],
        evaluated: Dict[Tuple[float, float, str, int], Tuple[RasterizedPage, TesseractPageAnalysis]],
    ) -> PreprocessProfile:
        best_profile: PreprocessProfile | None = None
        best_score = float("-inf")

        for profile in profiles:
            key = _profile_key(profile)
            if key not in evaluated:
                rasterized_page = self._rasterizer.rasterize_base_page(
                    base_page=base_page,
                    contrast_factor=profile.contrast,
                    sharpen_factor=profile.sharpen,
                    image_mode=profile.image_mode,
                    enforce_size_limit=False,
                )
                analysis = self._tesseract_engine.analyze_page(
                    rasterized_page,
                    psm_override=profile.psm,
                )
                evaluated[key] = (rasterized_page, analysis)

            _, analysis = evaluated[key]
            if analysis.score > best_score:
                best_score = analysis.score
                best_profile = profile

        if best_profile is None:
            raise RuntimeError(f"ページ {base_page.page_number} の前処理最適化に失敗しました。")

        return best_profile

def _compute_image_statistics(base_page: BasePageImage) -> Tuple[float, float]:
    stat = ImageStat.Stat(base_page.image)
    mean = stat.mean[0]
    stddev = stat.stddev[0]
    darkness = 1.0 - (mean / 255.0)
    contrast_level = min(stddev / 64.0, 1.0)
    return darkness, contrast_level


def _profile_from_statistics(darkness: float, contrast_level: float) -> PreprocessProfile:
    contrast = 1.5 + (darkness * 1.6) + max(0.0, (0.55 - contrast_level)) * 1.2
    sharpen = 1.0 + (darkness * 0.6) + max(0.0, (0.50 - contrast_level)) * 1.4
    return PreprocessProfile(
        contrast=_clamp_profile_value(contrast, lower=1.4, upper=3.2),
        sharpen=_clamp_profile_value(sharpen, lower=1.0, upper=2.2),
        image_mode="binary",
        psm=4,
    )


def _blend_values(primary: float, secondary: float, weight: float) -> float:
    return _round_profile_value((primary * weight) + (secondary * (1 - weight)))


def _profile_key(profile: PreprocessProfile) -> Tuple[float, float, str, int]:
    return (
        _round_profile_value(profile.contrast),
        _round_profile_value(profile.sharpen),
        profile.image_mode,
        profile.psm,
    )


def _clamp_profile_value(value: float, lower: float, upper: float) -> float:
    return _round_profile_value(max(lower, min(upper, value)))


def _round_profile_value(value: float) -> float:
    return round(value, 1)


def _serialize_profiles(
    evaluated: Dict[Tuple[float, float, str, int], Tuple[RasterizedPage, TesseractPageAnalysis]]
) -> List[Dict[str, float | str | int]]:
    return [
        {
            "contrast": contrast,
            "sharpen": sharpen,
            "image_mode": image_mode,
            "psm": psm,
            "score": candidate_analysis.score,
            "average_confidence": candidate_analysis.average_confidence,
            "odia_chars": candidate_analysis.odia_chars,
            "latin_chars": candidate_analysis.latin_chars,
            "digit_chars": candidate_analysis.digit_chars,
        }
        for (contrast, sharpen, image_mode, psm), (_, candidate_analysis) in sorted(
            evaluated.items(),
            key=lambda item: item[1][1].score,
            reverse=True,
        )
    ]
