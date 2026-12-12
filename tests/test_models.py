"""Unit tests for WordleNet model architectures, valid-word output guarantee, and serialization."""

from pathlib import Path

import pytest
import torch

from wordlenet.data.vocab import load_vocab
from wordlenet.models import build_model, encode_game_states
from wordlenet.models.wordlenet import load_checkpoint, save_checkpoint
from wordlenet.training.evaluate import predict_next_move


@pytest.mark.parametrize(
    "arch,head_type",
    [
        ("wordlenet", "gated_compositional"),
        ("wordlenet", "compositional"),
        ("wordlenet", "linear"),
        ("transformer", "gated_compositional"),
        ("transformer", "compositional"),
        ("constraint_mlp", "gated_compositional"),
    ],
)
def test_model_forward_shapes_and_valid_vocab_output(arch: str, head_type: str) -> None:
    vocab = load_vocab()
    model = build_model(arch, vocab, head_type=head_type)
    model.eval()

    histories = [
        [],
        [("soare", 15)],
        [("soare", 15), ("clint", 91), ("mummy", 0)],
    ]
    enc = encode_game_states(histories)
    logits, values = model(enc)

    assert logits.shape == (3, vocab.vocab_size)
    assert values.shape == (3,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()

    # Every predicted index strictly decodes to a valid 5-letter English word
    for idx in logits.argmax(dim=-1).tolist():
        word = vocab.decode_word(idx)
        assert len(word) == 5
        assert word.isalpha()
        assert word in vocab


def test_predict_next_move_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    vocab = load_vocab()
    cfg = {"d_stream": 64, "d_model": 96, "n_transformer_layers": 1, "n_constraint_blocks": 1}
    model = build_model("wordlenet", vocab, head_type="gated_compositional", **cfg)
    model.eval()

    pred1 = predict_next_move(model, vocab, [("soare", 12)])
    assert pred1["word"] in vocab
    assert len(pred1["top_predictions"]) == 10
    assert pred1["policy_entropy_bits"] >= 0.0

    ckpt_path = tmp_path / "test_ckpt.pt"
    save_checkpoint(ckpt_path, model, "wordlenet", "gated_compositional", cfg, fp16_weights=True)
    reloaded, meta = load_checkpoint(ckpt_path, vocab)
    assert meta["arch"] == "wordlenet"
    pred2 = predict_next_move(reloaded, vocab, [("soare", 12)])
    assert pred2["word"] in vocab
    # fp16 roundtrip should preserve top-1 word closely
    assert pred2["word"] == pred1["word"]


def test_pretrained_flagship_checkpoint_solves_words() -> None:
    ckpt_path = Path(__file__).resolve().parents[1] / "checkpoints" / "wordlenet_best.pt"
    if not ckpt_path.exists():
        pytest.skip("Pretrained checkpoint not present.")

    from wordlenet.training.evaluate import play_episode

    vocab = load_vocab()
    model, meta = load_checkpoint(ckpt_path, vocab)
    assert meta["arch"] == "wordlenet"
    assert meta["head_type"] == "gated_compositional"

    for word in ("crane", "wight", "mummy", "quart"):
        tr = play_episode(model, vocab, word, allow_repeats=True)
        assert tr.won, f"Flagship checkpoint failed to solve {word}"
        assert 1 <= tr.num_turns <= 6
        assert all(step.guess in vocab for step in tr.steps)

