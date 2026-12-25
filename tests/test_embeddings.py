import numpy as np
import polars as pl
import pytest

from complaints_copilot import embeddings


def frame(n):
    rows = [(str(i), "a" * (i + 1)) for i in range(n)]
    return pl.DataFrame(rows, schema=["id", "text"], orient="row")


def fake_encoder(texts):
    return np.array([[len(t), 1.0] for t in texts])


def test_shards_keep_order_and_are_not_recomputed(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "SHARD_ROWS", 2)
    df = frame(5)
    embeddings.encode_split(df, "val", fake_encoder, tmp_path)
    embeddings.encode_split(df, "val", lambda _: pytest.fail("ya estaba calculado"), tmp_path)
    assert embeddings.load_split(df, "val", tmp_path)[:, 0].tolist() == [1, 2, 3, 4, 5]


def test_load_rejects_embeddings_of_other_data(tmp_path):
    embeddings.encode_split(frame(3), "val", fake_encoder, tmp_path)
    with pytest.raises(ValueError, match="no corresponden"):
        embeddings.load_split(frame(4), "val", tmp_path)


def test_rejects_non_finite_vectors(tmp_path):
    with pytest.raises(ValueError, match="no finitos"):
        embeddings.encode_split(frame(1), "val", lambda t: np.array([[np.nan]]), tmp_path)
