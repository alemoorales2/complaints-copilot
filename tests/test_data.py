from datetime import date

import polars as pl

from complaints_copilot.data import add_split, deduplicate


def frame(rows):
    return pl.DataFrame(rows, schema=["id", "date", "text"], orient="row")


def test_deduplicate_ignores_redactions_case_and_numbers():
    df = frame([
        ("2", date(2026, 6, 1), "I dispute account XXXX, balance $200!"),
        ("1", date(2026, 1, 1), "i dispute ACCOUNT 1234 balance $50"),
        ("3", date(2026, 1, 2), "My card was stolen"),
    ])
    assert deduplicate(df)["id"].to_list() == ["1", "3"]


def test_deduplicate_drops_texts_without_words():
    assert deduplicate(frame([("1", date(2026, 1, 1), "XXXX 123 !!")])).is_empty()


def test_split_is_temporal_and_excludes_august():
    days = [date(2026, 4, 30), date(2026, 5, 1), date(2026, 5, 31), date(2026, 6, 1),
            date(2026, 7, 31), date(2026, 8, 1)]
    out = add_split(frame([(str(i), d, "x") for i, d in enumerate(days)]))
    assert out["split"].to_list() == ["train", "val", "val", "test", "test"]
