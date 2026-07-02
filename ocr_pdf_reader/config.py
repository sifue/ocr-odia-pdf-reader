from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass(frozen=True)
class AzureConfig:
    subscription_key: str
    endpoint: str


def load_azure_config(env_file: Optional[Path] = None) -> AzureConfig:
    """環境変数と .env を読み込み、Azure接続設定を返す。"""
    load_dotenv(dotenv_path=env_file, override=False)

    subscription_key = os.getenv("AZURE_SUBSCRIPTION_KEY", "").strip()
    endpoint = os.getenv("AZURE_ENDPOINT", "").strip().rstrip("/")

    if not subscription_key:
        raise ValueError(
            "環境変数 AZURE_SUBSCRIPTION_KEY が設定されていません。.env または環境変数を確認してください。"
        )

    if not endpoint:
        raise ValueError(
            "環境変数 AZURE_ENDPOINT が設定されていません。.env または環境変数を確認してください。"
        )

    return AzureConfig(subscription_key=subscription_key, endpoint=endpoint)
