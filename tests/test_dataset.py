"""Tests for Phase 1 multilingual ticket dataset generation and splitting."""

from __future__ import annotations

from indicsupport.config import INTENT_LABELS, LANGUAGE_LABELS, URGENCY_LABELS
from indicsupport.data import generate_tickets, stratified_split


def test_generate_tickets_schema_and_counts() -> None:
    df = generate_tickets(total_samples=1500, seed=42)
    assert len(df) == 1500
    assert set(["ticket_id", "text", "language", "intent", "urgency", "source", "char_len"]).issubset(df.columns)
    assert df["text"].nunique() == 1500
    assert set(df["intent"].unique()) == set(INTENT_LABELS)
    assert set(df["urgency"].unique()) == set(URGENCY_LABELS)
    assert set(df["language"].unique()) == set(LANGUAGE_LABELS)


def test_stratified_split_ratios_and_no_leakage() -> None:
    df = generate_tickets(total_samples=1600, seed=7)
    train_df, val_df, test_df = stratified_split(df, 0.70, 0.15, 0.15, seed=7)

    assert len(train_df) + len(val_df) + len(test_df) == 1600
    assert abs(len(train_df) - 1120) <= 2
    assert abs(len(val_df) - 240) <= 2
    assert abs(len(test_df) - 240) <= 2

    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])
    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)
