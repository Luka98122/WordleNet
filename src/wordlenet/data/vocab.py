"""Canonical 5-letter English Wordle vocabulary and deterministic train/val/test splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"


@dataclass(frozen=True)
class VocabSplits:
    """Deterministic secret-word indices (into `answers`) for train, val, and test."""

    train_answer_ids: np.ndarray
    val_answer_ids: np.ndarray
    test_answer_ids: np.ndarray
    train_words: List[str]
    val_words: List[str]
    test_words: List[str]


class WordleVocab:
    """Manages the valid 5-letter English vocabulary and official Wordle answer set.

    Every prediction made by WordleNet is indexed into `self.allowed` (size 12,953),
    structurally guaranteeing that the neural network can only ever output a valid
    5-letter English word.
    """

    def __init__(self, allowed_words: Sequence[str], answer_words: Sequence[str]) -> None:
        self.allowed: List[str] = sorted({w.strip().lower() for w in allowed_words if w.strip()})
        self.answers: List[str] = sorted({w.strip().lower() for w in answer_words if w.strip()})

        if not all(len(w) == 5 and w.isalpha() for w in self.allowed):
            raise ValueError("All allowed words must be 5 alphabetic characters.")
        if not set(self.answers).issubset(set(self.allowed)):
            raise ValueError("All answer words must be present in the allowed vocabulary.")

        self.word_to_id: Dict[str, int] = {w: i for i, w in enumerate(self.allowed)}
        self.answer_to_ans_id: Dict[str, int] = {w: i for i, w in enumerate(self.answers)}

        self.answer_vocab_ids: np.ndarray = np.array(
            [self.word_to_id[w] for w in self.answers], dtype=np.int64
        )
        self.is_answer_mask: np.ndarray = np.zeros(len(self.allowed), dtype=bool)
        self.is_answer_mask[self.answer_vocab_ids] = True

        # Character-ID matrix: (|V|, 5) with entries in [0, 25]
        self.char_ids: np.ndarray = np.array(
            [[ord(c) - ord("a") for c in w] for w in self.allowed], dtype=np.int64
        )
        self.answer_char_ids: np.ndarray = self.char_ids[self.answer_vocab_ids]

    @property
    def vocab_size(self) -> int:
        return len(self.allowed)

    @property
    def num_answers(self) -> int:
        return len(self.answers)

    def __len__(self) -> int:
        return len(self.allowed)

    def __contains__(self, word: str) -> bool:
        return word.strip().lower() in self.word_to_id

    def encode_word(self, word: str) -> int:
        w = word.strip().lower()
        if w not in self.word_to_id:
            raise KeyError(f"Word {word!r} is not in the valid 5-letter English vocabulary.")
        return self.word_to_id[w]

    def decode_word(self, word_id: int) -> str:
        return self.allowed[int(word_id)]

    def word_to_chars(self, word: str) -> np.ndarray:
        return self.char_ids[self.encode_word(word)]

    def get_or_create_splits(
        self,
        splits_path: Path | None = None,
        seed: int = 42,
        train_frac: float = 0.70,
        val_frac: float = 0.10,
    ) -> VocabSplits:
        """Load or deterministically create a strict held-out split of secret words."""
        if splits_path is None:
            splits_path = DEFAULT_DATA_DIR / "splits.json"

        if splits_path.exists():
            data = json.loads(splits_path.read_text())
            train_words = data["train"]
            val_words = data["val"]
            test_words = data["test"]
        else:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(self.num_answers)
            n_train = int(round(self.num_answers * train_frac))
            n_val = int(round(self.num_answers * val_frac))
            train_idx = sorted(perm[:n_train].tolist())
            val_idx = sorted(perm[n_train : n_train + n_val].tolist())
            test_idx = sorted(perm[n_train + n_val :].tolist())

            train_words = [self.answers[i] for i in train_idx]
            val_words = [self.answers[i] for i in val_idx]
            test_words = [self.answers[i] for i in test_idx]

            splits_path.parent.mkdir(parents=True, exist_ok=True)
            splits_path.write_text(
                json.dumps(
                    {
                        "seed": seed,
                        "counts": {
                            "train": len(train_words),
                            "val": len(val_words),
                            "test": len(test_words),
                        },
                        "train": train_words,
                        "val": val_words,
                        "test": test_words,
                    },
                    indent=2,
                )
            )

        return VocabSplits(
            train_answer_ids=np.array([self.answer_to_ans_id[w] for w in train_words], dtype=np.int64),
            val_answer_ids=np.array([self.answer_to_ans_id[w] for w in val_words], dtype=np.int64),
            test_answer_ids=np.array([self.answer_to_ans_id[w] for w in test_words], dtype=np.int64),
            train_words=train_words,
            val_words=val_words,
            test_words=test_words,
        )


_CACHED_VOCAB: Dict[Path, WordleVocab] = {}


def load_vocab(data_dir: Path | str | None = None) -> WordleVocab:
    """Load and cache the canonical Wordle vocabulary."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    root = root.resolve()
    if root not in _CACHED_VOCAB:
        answers = (root / "answers.txt").read_text().splitlines()
        allowed = (root / "allowed_guesses.txt").read_text().splitlines()
        _CACHED_VOCAB[root] = WordleVocab(allowed_words=allowed, answer_words=answers)
    return _CACHED_VOCAB[root]
