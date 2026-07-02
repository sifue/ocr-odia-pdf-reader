from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

import requests

from .config import AzureConfig


class AzureReadClient:
    """Azure Vision Read API の送信と結果取得を担当する。"""

    def __init__(self, config: AzureConfig, timeout_seconds: int = 300) -> None:
        self._config = config
        self._timeout_seconds = timeout_seconds

    def submit_image(
        self,
        image_bytes: bytes,
        content_type: str = "image/jpeg",
        language: Optional[str] = None,
    ) -> str:
        """画像を送信し、Operation-Location を返す。"""
        params = {
            "model-version": "latest",
        }
        if language:
            params["language"] = language

        url = f"{self._config.endpoint}/vision/v3.2/read/analyze"
        headers = {
            "Ocp-Apim-Subscription-Key": self._config.subscription_key,
            "Content-Type": content_type,
        }

        response = requests.post(
            url,
            headers=headers,
            params=params,
            data=image_bytes,
            timeout=self._timeout_seconds,
        )

        if response.status_code != 202:
            response_text = response.text
            hint = ""
            if "NotSupportedLanguage" in response_text:
                hint = (
                    " language パラメータがこのAPIまたは現在のモデルで未対応の可能性があります。"
                    " Odia文書では --language を付けずに自動判定を試してください。"
                )
            raise RuntimeError(
                "Azure Read API への画像送信に失敗しました: "
                f"status={response.status_code}, body={response_text}.{hint}"
            )

        operation_location = response.headers.get("Operation-Location", "").strip()
        if not operation_location:
            raise RuntimeError("Azure Read API のレスポンスに Operation-Location が含まれていません。")

        return operation_location

    def poll_result(
        self,
        operation_location: str,
        poll_interval_seconds: float = 2.0,
        max_wait_seconds: int = 900,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """OCR完了までポーリングし、成功時のJSONを返す。"""
        headers = {"Ocp-Apim-Subscription-Key": self._config.subscription_key}
        started_at = time.monotonic()

        while True:
            response = requests.get(
                operation_location,
                headers=headers,
                timeout=self._timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            status = str(payload.get("status", "")).lower()

            if progress_callback is not None:
                progress_callback(status)

            if status == "succeeded":
                return payload

            if status == "failed":
                raise RuntimeError(f"Azure Read API のOCR処理が失敗しました: {payload}")

            elapsed = time.monotonic() - started_at
            if elapsed >= max_wait_seconds:
                raise TimeoutError(
                    f"OCR結果の待機がタイムアウトしました。待機秒数: {max_wait_seconds}"
                )

            time.sleep(poll_interval_seconds)
