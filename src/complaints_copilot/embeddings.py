"""Calcula los embeddings de entrenamiento y validación, por bloques reanudables."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from complaints_copilot.data import PROCESSED

MODEL = "Alibaba-NLP/gte-modernbert-base"
REVISION = "e7f32e3c00f91d699e8c43b53106206bcc72bb22"
MAX_TOKENS = 1024  # solo recorta el 2,4 % de los textos
BATCH_SIZE = 16
SHARD_ROWS = 2048
EMBEDDINGS_DIR = Path("data/processed/embeddings/gte-modernbert-base-1024")
# La prueba queda fuera a propósito: los modelos se comparan solo en validación.
SPLITS = ("val", "train")

Encoder = Callable[[list[str]], np.ndarray]


def load_encoder() -> Encoder:
    import torch
    from sentence_transformers import SentenceTransformer

    gpu = torch.accelerator.is_available() and torch.accelerator.current_accelerator().type
    model = SentenceTransformer(
        MODEL,
        revision=REVISION,
        device=gpu or "cpu",
        model_kwargs={"dtype": torch.float16 if gpu else torch.float32},
    )
    model.max_seq_length = MAX_TOKENS
    return lambda texts: model.encode(
        texts, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False
    )


def encode_split(
    df: pl.DataFrame, name: str, encoder: Encoder, out_dir: Path = EMBEDDINGS_DIR
) -> None:
    """Guarda un fichero por bloque y se salta los que ya existen con los mismos ids."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total = -(-df.height // SHARD_ROWS)
    for i, shard in enumerate(df.iter_slices(SHARD_ROWS)):
        path = out_dir / f"{name}-{i:03d}.npz"
        ids = shard["id"].to_numpy().astype(str)
        if path.exists() and np.array_equal(np.load(path)["ids"], ids):
            continue
        vectors = np.asarray(encoder(shard["text"].to_list()), dtype=np.float32)
        if not np.isfinite(vectors).all():
            raise ValueError(f"{path.name}: hay embeddings no finitos")
        partial = path.with_suffix(".part")
        with partial.open("wb") as out:
            np.savez(out, ids=ids, vectors=vectors)
        partial.rename(path)
        print(f"{name} {i + 1}/{total}", flush=True)


def load_split(df: pl.DataFrame, name: str, out_dir: Path = EMBEDDINGS_DIR) -> np.ndarray:
    """Devuelve los vectores en el orden de `df`; falla si no corresponden a sus ids."""
    shards = [np.load(path) for path in sorted(out_dir.glob(f"{name}-*.npz"))]
    ids = np.concatenate([s["ids"] for s in shards]) if shards else np.array([])
    if not np.array_equal(ids, df["id"].to_numpy().astype(str)):
        raise ValueError(f"Los embeddings de {name} no corresponden a los datos: recalcúlalos")
    return np.concatenate([s["vectors"] for s in shards])


def main() -> None:
    df = pl.read_parquet(PROCESSED)
    encoder = load_encoder()
    for name in SPLITS:
        encode_split(df.filter(pl.col("split") == name), name, encoder)


if __name__ == "__main__":
    main()
