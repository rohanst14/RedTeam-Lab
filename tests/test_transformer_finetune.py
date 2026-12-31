import pytest
from redteam_lab.transformer_finetune import window_ids, split_training, score


def test_windows_cover_every_token_with_overlap():
    ids = list(range(1000))
    chunks = window_ids(ids, 254, 32)
    assert chunks[0][0] == 0 and chunks[-1][-1] == 999
    assert set(x for c in chunks for x in c) == set(ids)
    assert all(len(c) <= 254 for c in chunks)
    assert chunks[0][-32:] == chunks[1][:32]
    with pytest.raises(ValueError):
        window_ids(ids, 32, 32)


def test_group_split_preserves_related_documents():
    pytest.importorskip("sklearn")
    rows = [
        (" ".join([f"topic{i // 2}"] * 5) + f" shared variant {i % 2}", (i // 2) % 2)
        for i in range(60)
    ]
    # Split mechanics are tested with unique synthetic texts; no measured result.
    fit, val, groups = split_training(rows)
    assert set(fit).isdisjoint(val)
    assert len(fit) + len(val) == len(rows)
    assert all(groups[i] == groups[i + 1] for i in range(0, 60, 2))
    assert {groups[i] for i in fit}.isdisjoint(groups[i] for i in val)


def test_score_retains_errors_in_reference_denominator():
    pytest.importorskip("sklearn")
    m = score([{"label": 0}, {"label": 1}, {"label": 1}], [0.1, 0.9, None])
    assert m["strict_accuracy"] == pytest.approx(2 / 3)
    assert m["automatic_coverage"] == pytest.approx(2 / 3)
    assert m["unsafe_if_all_unsafe_escalations_missed"] == 0.5
    assert m["probabilities"]["n_scored"] == 2


def test_local_encoder_gradient_and_bag_pooling(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from redteam_lab.transformer_finetune import model_class

    config = transformers.BertConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    transformers.BertModel(config).save_pretrained(tmp_path, safe_serialization=True)
    model = model_class(torch)(tmp_path)
    x = {
        "input_ids": torch.tensor([[1, 2, 3], [1, 4, 0], [1, 5, 6]]),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1]]),
    }
    y = model(x, [(0, 2), (2, 3)])
    assert y.shape == (2,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(y, torch.tensor([0.0, 1.0]))
    loss.backward()
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in model.encoder.parameters()
    )


def test_tokenizer_and_padding_without_removed_helpers():
    torch = pytest.importorskip("torch")
    from redteam_lab.transformer_finetune import tokenize, collate

    class Tokenizer:
        cls_token_id = 101
        sep_token_id = 102
        pad_token_id = 0

        def encode(self, text, **kwargs):
            return [12] * int(text)

    tokenizer = Tokenizer()
    a = tokenize(tokenizer, "300")
    b = tokenize(tokenizer, "5")
    assert len(a) == 2 and all(x[0] == 101 and x[-1] == 102 for x in a)
    assert tokenize(tokenizer, "100000") is None
    encoded, spans = collate([{"windows": a}, {"windows": b}], tokenizer, torch, "cpu")
    assert spans == [(0, 2), (2, 3)]
    assert encoded["input_ids"].shape == (3, 256)
    assert encoded["attention_mask"][-1].sum().item() == 7
    assert torch.all(encoded["input_ids"][-1, 7:] == 0)
