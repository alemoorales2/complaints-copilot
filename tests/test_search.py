import numpy as np
import polars as pl
import pytest

from complaints_copilot.data import PROCESSED
from complaints_copilot.evaluate_search import CASES_PATH, case_scores, summarize
from complaints_copilot.search import (
    BM25,
    LAW_NAMES,
    PRODUCT_LAWS,
    Index,
    embeddings_dir,
    law_probabilities,
)


@pytest.fixture
def index():
    return Index(
        pl.DataFrame({
            "id": ["a", "b", "c"],
            "law": ["FDCPA", "FDCPA", "Reg E"],
            "section": ["s1", "s1", "s2"],
            "title": ["Debts", "Debts", "Transfers"],
            "text": ["validation of the debt", "collector notice", "unauthorized transfer error"],
        }),
        np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]]),
    )


def test_bm25_prefers_rare_and_matching_words():
    scores = BM25(["debt debt notice", "debt transfer", "debt notice"]).scores("transfer debt")
    assert scores.argmax() == 1
    assert BM25(["debt", "card"]).scores("zzz").tolist() == [0, 0]


def test_search_returns_each_section_once_with_its_best_fragment(index):
    found = index.search("unauthorized transfer", np.array([0.0, 1.0]))
    assert found["section"].to_list() == ["s2", "s1"]
    assert found["id"].to_list() == ["c", "b"]
    found = index.search("x", np.array([1.0, 0.0]), k=1, method="embeddings")
    assert found["id"].to_list() == ["a"]



def test_search_can_return_several_fragments_grouped_by_section(index):
    vector = np.array([0.6, 0.5])  # a: 0,60; b: 0,78; c: 0,50
    found = index.search("x", vector, k=2, method="embeddings", per_section=2)
    assert found["id"].to_list() == ["b", "a", "c"]
    assert index.search("x", vector, k=1, method="embeddings")["id"].to_list() == ["b"]

def test_law_weights_reorder_but_never_discard(index):
    vector = np.array([0.0, 1.0])
    laws = dict.fromkeys(LAW_NAMES, 0.0) | {"FDCPA": 1.0}
    assert index.search("x", vector, method="embeddings")["section"].to_list() == ["s2", "s1"]
    found = index.search("x", vector, method="embeddings", laws=laws)
    assert found["section"].to_list() == ["s1", "s2"]


def test_law_probabilities_add_up_the_products_of_each_law():
    classes = np.array(["Credit card", "Debt collection", "Prepaid card"])
    laws = law_probabilities(np.array([0.5, 0.3, 0.2]), classes)
    expected = {"Reg E": 0.2, "Reg X": 0, "Reg Z": 0.5, "FCRA": 0.8, "FDCPA": 0.3}
    assert laws == pytest.approx(expected)


def test_changed_text_gets_its_own_embeddings(index):
    other = index.fragments.with_columns(pl.col("text") + ".")
    assert embeddings_dir(index.fragments) != embeddings_dir(other)


def test_case_scores():
    scores = case_scores(["a", "b"], ["x", "a", *"cdefghijk", "b"])
    assert scores == {"hit@1": 0, "hit@5": 1, "hit@10": 1, "recall@10": 0.5, "mrr": 0.5}
    assert set(case_scores(["a"], ["x"]).values()) == {0}
    assert summarize([scores, scores])["mrr"] == {"value": 0.5, "ci95": [0.5, 0.5]}


def test_labelled_cases_are_consistent():
    cases = pl.read_ndjson(CASES_PATH)
    assert cases["id"].n_unique() == cases.height
    assert all(not set(c) & set(r) for c, r in cases.select("core", "related").iter_rows())


@pytest.mark.skipif(not PROCESSED.exists(), reason="faltan los datos")
def test_every_product_has_its_laws():
    assert set(pl.read_parquet(PROCESSED)["product"]) == set(PRODUCT_LAWS)
