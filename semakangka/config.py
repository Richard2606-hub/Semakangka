"""Configuration and paths for SemakAngka."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CATALOGUE_DIR = DATA_DIR / "catalogue"
BENCHMARK_DIR = DATA_DIR / "benchmark"
EXPERIMENTS_DIR = DATA_DIR / "experiments"
EXPORTS_DIR = DATA_DIR / "exports"
REVIEWS_DIR = DATA_DIR / "reviews"

for _d in (CATALOGUE_DIR, BENCHMARK_DIR, EXPERIMENTS_DIR, EXPORTS_DIR, REVIEWS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass
class LLMConfig:
    """Configuration for optional external or local LLM backend (vLLM / OpenAI / Gemini / Ollama)."""

    provider: str = field(default_factory=lambda: os.getenv("SEMAKANGKA_LLM_PROVIDER", "builtin"))
    api_base: str = field(default_factory=lambda: os.getenv("SEMAKANGKA_API_BASE", ""))
    api_key: str = field(default_factory=lambda: os.getenv("SEMAKANGKA_API_KEY", ""))
    model: str = field(default_factory=lambda: os.getenv("SEMAKANGKA_MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: int = 30

    @property
    def is_external(self) -> bool:
        return self.provider not in ("builtin", "", "none") and bool(self.api_base or self.api_key)


@dataclass
class AgentConfig:
    """Runtime toggles for StatCheck-PoT (also used by ablations in E5)."""

    use_typed_helpers: bool = True
    use_dual_computation: bool = True
    use_framing_checks: bool = True
    use_calibrator: bool = True
    abstention_threshold: float = 0.42
    relative_tolerance: float = 0.01  # 1% relative tolerance per proposal
    sandbox_timeout_sec: float = 5.0
    top_k_tables: int = 5
    llm: LLMConfig = field(default_factory=LLMConfig)
