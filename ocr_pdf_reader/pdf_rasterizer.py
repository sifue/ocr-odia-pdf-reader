from __future__ import annotations

import io
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Tuple

import pypdfium2 as pdfium
from PIL import Image, ImageEnhance, ImageFilter


@dataclass(frozen=True)
class RasterizedPage:
    page_number: int
    image_bytes: bytes
    image_format: str
    width: int
    height: int
    file_size_bytes: int
    dpi: int
    quality: int
    image_mode: str
    threshold: int | None
    contrast_factor: float
    sharpen_factor: float


@dataclass(frozen=True)
class BasePageImage:
    page_number: int
    image: Image.Image
    dpi: int


class PdfRasterizer:
    """PDFページをOCR向け画像へ変換し、サイズ制約内に収める。"""

    def __init__(
        self,
        max_file_size_bytes: int = 4 * 1024 * 1024,
        initial_dpi: int = 300,
        minimum_dpi: int = 110,
        initial_jpeg_quality: int = 85,
        minimum_jpeg_quality: int = 45,
        image_mode: str = "binary",
        preferred_format: str = "png",
        contrast_factor: float = 2.2,
        sharpen_factor: float = 1.4,
    ) -> None:
        self._max_file_size_bytes = max_file_size_bytes
        self._initial_dpi = initial_dpi
        self._minimum_dpi = minimum_dpi
        self._initial_jpeg_quality = initial_jpeg_quality
        self._minimum_jpeg_quality = minimum_jpeg_quality
        self._image_mode = image_mode
        self._preferred_format = preferred_format.lower()
        self._contrast_factor = contrast_factor
        self._sharpen_factor = sharpen_factor

    def rasterize_pages(self, pdf_path: Path, page_numbers: List[int]) -> List[RasterizedPage]:
        """指定ページを順番どおりにラスタライズする。"""
        document = pdfium.PdfDocument(str(pdf_path))
        try:
            return [self._rasterize_page(document, page_number) for page_number in page_numbers]
        finally:
            document.close()

    def render_base_pages(self, pdf_path: Path, page_numbers: List[int]) -> List[BasePageImage]:
        """前処理前のグレースケール画像をページごとに返す。"""
        document = pdfium.PdfDocument(str(pdf_path))
        try:
            return [
                BasePageImage(
                    page_number=page_number,
                    image=self._render_page(document, page_index=page_number - 1, dpi=self._initial_dpi),
                    dpi=self._initial_dpi,
                )
                for page_number in page_numbers
            ]
        finally:
            document.close()

    def rasterize_base_page(
        self,
        base_page: BasePageImage,
        contrast_factor: float | None = None,
        sharpen_factor: float | None = None,
        image_mode: str | None = None,
        preferred_format: str | None = None,
        enforce_size_limit: bool = False,
    ) -> RasterizedPage:
        """既に描画済みのページ画像へ任意の前処理を適用する。"""
        target_contrast = self._contrast_factor if contrast_factor is None else contrast_factor
        target_sharpen = self._sharpen_factor if sharpen_factor is None else sharpen_factor
        target_mode = self._image_mode if image_mode is None else image_mode
        target_format = self._preferred_format if preferred_format is None else preferred_format.lower()

        processed_image, threshold = self._preprocess_image(
            image=base_page.image,
            contrast_factor=target_contrast,
            sharpen_factor=target_sharpen,
            image_mode=target_mode,
        )

        if target_format == "png":
            image_bytes = self._encode_png(processed_image, dpi=base_page.dpi)
            quality = 100
        else:
            image_bytes = self._encode_jpeg(
                processed_image,
                quality=self._initial_jpeg_quality,
                dpi=base_page.dpi,
            )
            quality = self._initial_jpeg_quality

        if enforce_size_limit and len(image_bytes) > self._max_file_size_bytes:
            raise RuntimeError(
                "前処理後のページ画像がサイズ上限を超えました。"
                f" page={base_page.page_number}, size={len(image_bytes)}"
            )

        width, height = processed_image.size
        return RasterizedPage(
            page_number=base_page.page_number,
            image_bytes=image_bytes,
            image_format=target_format,
            width=width,
            height=height,
            file_size_bytes=len(image_bytes),
            dpi=base_page.dpi,
            quality=quality,
            image_mode=target_mode,
            threshold=threshold,
            contrast_factor=target_contrast,
            sharpen_factor=target_sharpen,
        )

    def _rasterize_page(self, document: pdfium.PdfDocument, page_number: int) -> RasterizedPage:
        page_index = page_number - 1
        dpi = self._initial_dpi
        last_attempt: Tuple[bytes, int, int, int, int, str, int | None] | None = None

        while dpi >= self._minimum_dpi:
            image = self._render_page(document, page_index=page_index, dpi=dpi)
            processed_image, threshold = self._preprocess_image(
                image=image,
                contrast_factor=self._contrast_factor,
                sharpen_factor=self._sharpen_factor,
                image_mode=self._image_mode,
            )

            if self._preferred_format == "png":
                image_bytes = self._encode_png(processed_image, dpi=dpi)
                width, height = processed_image.size
                last_attempt = (image_bytes, width, height, dpi, 100, "png", threshold)
                if len(image_bytes) <= self._max_file_size_bytes:
                    return RasterizedPage(
                        page_number=page_number,
                        image_bytes=image_bytes,
                        image_format="png",
                        width=width,
                        height=height,
                        file_size_bytes=len(image_bytes),
                        dpi=dpi,
                        quality=100,
                        image_mode=self._image_mode,
                        threshold=threshold,
                        contrast_factor=self._contrast_factor,
                        sharpen_factor=self._sharpen_factor,
                    )
                dpi -= 20
                continue

            current_quality = self._initial_jpeg_quality
            while current_quality >= self._minimum_jpeg_quality:
                image_bytes = self._encode_jpeg(processed_image, quality=current_quality, dpi=dpi)
                width, height = processed_image.size
                last_attempt = (image_bytes, width, height, dpi, current_quality, "jpeg", threshold)
                if len(image_bytes) <= self._max_file_size_bytes:
                    return RasterizedPage(
                        page_number=page_number,
                        image_bytes=image_bytes,
                        image_format="jpeg",
                        width=width,
                        height=height,
                        file_size_bytes=len(image_bytes),
                        dpi=dpi,
                        quality=current_quality,
                        image_mode=self._image_mode,
                        threshold=threshold,
                        contrast_factor=self._contrast_factor,
                        sharpen_factor=self._sharpen_factor,
                    )
                current_quality -= 10

            dpi -= 20

        if last_attempt is None:
            raise RuntimeError(f"ページ {page_number} の画像化に失敗しました。")

        image_bytes, width, height, last_dpi, last_quality, image_format, threshold = last_attempt
        raise RuntimeError(
            "ページ画像を4MB以下に圧縮できませんでした。"
            f" page={page_number}, size={len(image_bytes)}, width={width}, height={height},"
            f" dpi={last_dpi}, quality={last_quality}, format={image_format}, threshold={threshold}"
        )

    def _render_page(self, document: pdfium.PdfDocument, page_index: int, dpi: int) -> Image.Image:
        scale = dpi / 72
        page = document.get_page(page_index)
        try:
            bitmap = page.render(scale=scale)
            pil_image = bitmap.to_pil()
        finally:
            page.close()

        if pil_image.mode != "L":
            pil_image = pil_image.convert("L")
        return pil_image

    def _preprocess_image(
        self,
        image: Image.Image,
        contrast_factor: float,
        sharpen_factor: float,
        image_mode: str,
    ) -> Tuple[Image.Image, int | None]:
        contrasted = ImageEnhance.Contrast(image).enhance(contrast_factor)
        sharpened = contrasted
        if sharpen_factor > 1.0:
            sharpened = contrasted.filter(ImageFilter.SHARPEN)
            sharpened = ImageEnhance.Sharpness(sharpened).enhance(sharpen_factor)

        if image_mode == "grayscale":
            return sharpened, None

        if image_mode == "binary":
            threshold = _compute_otsu_threshold(sharpened)
            binary = sharpened.point(lambda x: 255 if x > threshold else 0, mode="1")
            return binary, threshold

        raise ValueError(f"未対応の画像モードです: {image_mode}")

    def _encode_jpeg(self, image: Image.Image, quality: int, dpi: int) -> bytes:
        buffer = io.BytesIO()
        save_image = image.convert("L") if image.mode != "L" else image
        save_image.save(
            buffer,
            format="JPEG",
            quality=quality,
            optimize=True,
            progressive=False,
            dpi=(dpi, dpi),
        )
        return buffer.getvalue()

    def _encode_png(self, image: Image.Image, dpi: int) -> bytes:
        buffer = io.BytesIO()
        image.save(
            buffer,
            format="PNG",
            optimize=True,
            dpi=(dpi, dpi),
        )
        return buffer.getvalue()


def _compute_otsu_threshold(image: Image.Image) -> int:
    histogram = image.histogram()
    total = sum(histogram)
    weighted_total = sum(index * count for index, count in enumerate(histogram))

    background_sum = 0
    background_weight = 0
    best_threshold = 127
    best_variance = -1.0

    for threshold in range(256):
        background_weight += histogram[threshold]
        if background_weight == 0:
            continue

        foreground_weight = total - background_weight
        if foreground_weight == 0:
            break

        background_sum += threshold * histogram[threshold]
        background_mean = background_sum / background_weight
        foreground_mean = (weighted_total - background_sum) / foreground_weight
        variance = background_weight * foreground_weight * (background_mean - foreground_mean) ** 2

        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold

    return best_threshold
