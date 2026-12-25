"""Limpia las reclamaciones con texto y las reparte en train/val/test por fecha."""

import zipfile
from datetime import date
from pathlib import Path

import polars as pl

from complaints_copilot.download import FILES, RAW_DIR

PROCESSED = Path("data/processed/complaints.parquet")
COLUMNS = {
    "Complaint ID": "id",
    "Date received": "date",
    "Product": "product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Company": "company",
    "Consumer complaint narrative": "text",
}
# Cada partición es posterior a la anterior: nunca se entrena con el futuro.
VAL_START = date(2026, 5, 1)
TEST_START = date(2026, 6, 1)
END = date(2026, 8, 1)  # agosto solo tiene una reclamación con texto
KEY_CHARS = 200


def read_raw(path: Path) -> pl.DataFrame:
    with zipfile.ZipFile(path) as archive:
        content = archive.read(archive.namelist()[0])
    return (
        pl.read_csv(content, infer_schema=False, columns=list(COLUMNS))
        .rename(COLUMNS)
        .with_columns(pl.col("date").str.to_date())
        .filter(pl.col("text").str.strip_chars().str.len_chars() > 0)
    )


def template_key() -> pl.Expr:
    """Comienzo del texto sin censuras (XXXX), cifras ni signos: detecta plantillas copiadas."""
    return (
        pl.col("text")
        .str.to_lowercase()
        .str.replace_all(r"x{2,}", " ")
        .str.replace_all(r"[^a-z]+", " ")
        .str.strip_chars()
        .str.slice(0, KEY_CHARS)
    )


def deduplicate(df: pl.DataFrame) -> pl.DataFrame:
    """Conserva la primera aparición de cada plantilla."""
    return (
        df.sort("date", "id")
        .with_columns(template_key().alias("key"))
        .filter(pl.col("key") != "")
        .unique("key", keep="first", maintain_order=True)
        .drop("key")
    )


def add_split(
    df: pl.DataFrame,
    val_start: date = VAL_START,
    test_start: date = TEST_START,
    end: date = END,
) -> pl.DataFrame:
    return df.filter(pl.col("date") < end).with_columns(
        pl.when(pl.col("date") < val_start)
        .then(pl.lit("train"))
        .when(pl.col("date") < test_start)
        .then(pl.lit("val"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )


def main() -> None:
    raw = pl.concat([read_raw(RAW_DIR / name) for name in FILES])
    clean = add_split(deduplicate(raw))
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(PROCESSED)
    print(f"Con texto: {raw.height:,} | tras quitar plantillas: {clean.height:,}")
    print(clean.group_by("split").agg(pl.len(), pl.col("date").min().alias("desde"),
                                      pl.col("date").max().alias("hasta")).sort("desde"))


if __name__ == "__main__":
    main()
