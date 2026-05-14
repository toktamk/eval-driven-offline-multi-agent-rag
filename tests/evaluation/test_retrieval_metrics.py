from src.evaluation.retrieval_metrics import (
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_recall_at_k() -> None:
    retrieved = ["a", "b", "c"]
    relevant = {"a", "d"}

    assert recall_at_k(retrieved, relevant, k=3) == 0.5


def test_precision_at_k() -> None:
    retrieved = ["a", "b", "c"]
    relevant = {"a", "d"}

    assert precision_at_k(retrieved, relevant, k=2) == 0.5


def test_mrr_at_k() -> None:
    retrieved = ["x", "b", "c"]
    relevant = {"b"}

    assert mrr_at_k(retrieved, relevant, k=3) == 0.5


def test_ndcg_at_k_perfect_ranking() -> None:
    retrieved = ["a", "b", "c"]
    relevant = {"a", "b"}

    assert ndcg_at_k(retrieved, relevant, k=2) == 1.0
