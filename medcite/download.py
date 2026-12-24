"""Fetch the corpus and the embedding model, pinned so every run sees the same bytes."""

import hashlib
import io
import tarfile
from pathlib import Path

import httpx

MEDQUAD_COMMIT = "577bd37b96c02d1833b2c9eed2de9f96964e96cb"
MEDQUAD_URL = f"https://codeload.github.com/abachaa/MedQuAD/tar.gz/{MEDQUAD_COMMIT}"
MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"

ENTAILMENT_URL = (
    "https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall/resolve/"
    "a150876415327c80daeff35ca6f68f5ed8cf5c24"
)
ENTAILMENT_FILES = {
    "model.onnx": (
        "onnx/model_quint8_avx2.onnx",
        "21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964",
    ),
}


def _get(url: str) -> bytes:
    response = httpx.get(url, follow_redirects=True, timeout=300)
    response.raise_for_status()
    return response.content


def _extract(blob: bytes, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")  # "data" blocks path traversal


def fetch_corpus(data_dir: Path) -> Path:
    root = data_dir / "corpus" / f"MedQuAD-{MEDQUAD_COMMIT}"
    if not root.exists():
        _extract(_get(MEDQUAD_URL), root.parent)
    return root


def fetch_model(data_dir: Path) -> Path:
    root = data_dir / "minilm"
    if not (root / "onnx" / "model.onnx").exists():
        blob = _get(MODEL_URL)
        digest = hashlib.sha256(blob).hexdigest()
        if digest != MODEL_SHA256:
            raise RuntimeError(f"embedding model checksum mismatch: {digest}")
        _extract(blob, root)
    return root


def fetch_entailment_model(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, (remote, sha256) in ENTAILMENT_FILES.items():
        if (root / name).exists():
            continue
        blob = _get(f"{ENTAILMENT_URL}/{remote}")
        digest = hashlib.sha256(blob).hexdigest()
        if digest != sha256:
            raise RuntimeError(f"entailment {name} checksum mismatch: {digest}")
        (root / name).write_bytes(blob)
    return root
