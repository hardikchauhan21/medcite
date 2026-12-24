"""All settings in one place. Each can be overridden with an environment variable."""

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"MEDCITE_{name}", default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(_env("DATA_DIR", "data"))

    # Any OpenAI-compatible chat endpoint works. The default is a local Ollama.
    llm_url: str = _env("LLM_URL", "http://localhost:11434/v1")
    llm_model: str = _env("LLM_MODEL", "qwen3.5:4b")
    llm_api_key: str = _env("LLM_API_KEY", "")
    # "none" stops Qwen from thinking for minutes before it answers. Empty leaves it to the server.
    llm_reasoning: str = _env("LLM_REASONING", "none")
    llm_timeout_s: float = float(_env("LLM_TIMEOUT_S", "120"))

    # Retrieval
    candidates: int = 50  # taken from each of keyword and vector search
    rrf_k: int = 10  # these were chosen on the practice sets, see docs/evaluation.md
    keyword_weight: float = float(_env("KEYWORD_WEIGHT", "0.5"))  # vector search counts as 1.0
    name_weight: float = 1.0  # pages about a condition the question names
    original_weight: float = 0.5  # a long message counts half next to its shortened version
    # At 1.5 most of the five passages are labels, and there is still room for the NIH pages.
    medicine_weight: float = 1.5
    context_passages: int = 5  # passages shown to the LLM

    # Refusal: both thresholds were chosen on eval/dev.jsonl, never on the test set.
    min_similarity: float = float(_env("MIN_SIMILARITY", "0.45"))
    min_support: float = float(_env("MIN_SUPPORT", "0.5"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "medcite.db"

    @property
    def model_dir(self) -> Path:
        return self.data_dir / "minilm"

    @property
    def entailment_dir(self) -> Path:
        return self.data_dir / "nli-deberta-v3-xsmall"


settings = Settings()
