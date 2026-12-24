"""Does a page sentence say the same as the answer, or the opposite?

Embeddings barely notice the word "not": "is safe" and "is not safe" look almost the same. A
small entailment model (DeBERTa v3 xsmall, 87 MB) reads the two sentences together and gives
the probability of contradiction, entailment and neutral.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class EntailmentModel:
    def __init__(self, model_dir: Path):
        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.tokenizer.enable_truncation(256)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(
            str(Path(model_dir) / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def judge(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """One row (contradiction, entailment, neutral) for each (page sentence, answer)."""
        tokens = self.tokenizer.encode_batch(pairs)
        logits = self.session.run(
            None,
            {
                "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": np.array([t.attention_mask for t in tokens], dtype=np.int64),
            },
        )[0]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)
