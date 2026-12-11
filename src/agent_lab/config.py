from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv


class ConfigError(ValueError):
    """Raised when required model configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    model: str
    base_url: str | None = None
    max_rounds: int = 8
    timeout_seconds: float = 30.0


def _positive_int(raw: str, name: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是正整数") from exc
    if value <= 0:
        raise ConfigError(f"{name} 必须是正整数")
    return value


def _positive_float(raw: str, name: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是正数") from exc
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{name} 必须是正数")
    return value


def load_settings(
    env_file: Path | None = Path(".env"),
    environ: Mapping[str, str] | None = None,
) -> Settings:
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)

    source = os.environ if environ is None else environ
    api_key = source.get("AGENT_API_KEY", "").strip()
    model = source.get("AGENT_MODEL", "").strip()
    missing = [
        name
        for name, value in (
            ("AGENT_API_KEY", api_key),
            ("AGENT_MODEL", model),
        )
        if not value
    ]
    if missing:
        raise ConfigError(f"缺少配置：{'、'.join(missing)}")

    base_url = source.get("AGENT_BASE_URL", "").strip() or None
    max_rounds = _positive_int(
        source.get("AGENT_MAX_ROUNDS", "8"),
        "AGENT_MAX_ROUNDS",
    )
    timeout_seconds = _positive_float(
        source.get("AGENT_TIMEOUT_SECONDS", "30"),
        "AGENT_TIMEOUT_SECONDS",
    )
    return Settings(
        api_key=api_key,
        model=model,
        base_url=base_url,
        max_rounds=max_rounds,
        timeout_seconds=timeout_seconds,
    )
