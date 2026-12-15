"""Tests de l'étude d'événements sur les notes d'actualités (sans réseau)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from trading_bot.news_eval import (
    ScoreRecord,
    closes_by_session,
    compute_outcomes,
    first_tradable_session,
    format_report,
    load_records,
    summarize,
)

DAYS = [date(2026, 12, 7) + timedelta(days=i) for i in range(5)]  # lun. → ven.


def series(values: list[float]) -> pd.Series:
    return pd.Series(values, index=DAYS[: len(values)])


def record(symbol: str, score: float, at: datetime, confidence: float = 0.8) -> ScoreRecord:
    return ScoreRecord(
        symbol=symbol,
        score=score,
        confidence=confidence,
        critical=False,
        scored_at=at,
        source="journal",
    )


def test_first_tradable_session_respects_new_york_close() -> None:
    # 15:55 New York (20:55 UTC en hiver) : la clôture du jour est atteignable.
    assert first_tradable_session(datetime(2026, 12, 8, 20, 55, tzinfo=UTC)) == date(
        2026, 12, 8
    )
    # 16:30 New York : trop tard, on mesure depuis la séance suivante.
    assert first_tradable_session(datetime(2026, 12, 8, 21, 30, tzinfo=UTC)) == date(
        2026, 12, 9
    )


def test_weekend_score_is_measured_from_next_session() -> None:
    closes = {"AAA": series([100, 110, 121, 121, 121])}
    bench = series([100, 100, 100, 100, 100])
    saturday = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)
    [outcome] = compute_outcomes([record("AAA", 0.5, saturday)], closes, bench, [1])
    assert outcome.reference_date == DAYS[0]
    assert outcome.excess_returns[1] == pytest.approx(0.10)


def test_excess_return_subtracts_benchmark_and_missing_horizon_is_none() -> None:
    closes = {"AAA": series([100, 105, 110])}
    bench = series([100, 102, 104])
    at = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)
    [outcome] = compute_outcomes([record("AAA", 0.5, at)], closes, bench, [1, 2, 5])
    assert outcome.excess_returns[1] == pytest.approx(0.05 - 0.02)
    assert outcome.excess_returns[2] == pytest.approx(0.10 - 0.04)
    assert outcome.excess_returns[5] is None


def test_duplicate_scores_same_session_keep_latest() -> None:
    closes = {"AAA": series([100, 101, 102])}
    bench = series([100, 100, 100])
    early = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)
    late = datetime(2026, 12, 7, 18, 0, tzinfo=UTC)
    outcomes = compute_outcomes(
        [record("AAA", 0.9, late), record("AAA", -0.9, early)], closes, bench, [1]
    )
    assert len(outcomes) == 1
    assert outcomes[0].record.score == 0.9


def test_summary_detects_a_perfectly_predictive_score() -> None:
    bench = series([100] * 5)
    closes = {}
    recs = []
    at = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)
    for i, score in enumerate([-0.8, -0.4, 0.0, 0.4, 0.8]):
        sym = f"S{i}"
        closes[sym] = series([100, 100 * (1 + score / 10), 100, 100, 100])
        recs.append(record(sym, score, at))
    summary = summarize(compute_outcomes(recs, closes, bench, [1]), 1)
    assert summary.observations == 5
    assert summary.spearman == pytest.approx(1.0)
    assert summary.hit_rate == 1.0
    assert summary.bucket_counts == {"négatif": 2, "neutre": 1, "positif": 2}
    assert "trop petit" in format_report([summary], total_records=5)


def test_load_records_merges_log_and_snapshot_and_skips_fallbacks(tmp_path: Path) -> None:
    good = {
        "symbol": "nvda",
        "sentiment_score": 0.4,
        "confidence": 0.7,
        "is_critical_threat": False,
        "updated_at": "2026-12-08T20:55:00+00:00",
        "source": "universe",
    }
    fallback = {**good, "symbol": "AMD", "sentiment_score": 0.0, "confidence": 0.0}
    (tmp_path / "news_scores.jsonl").write_text(
        json.dumps(good) + "\nnot json\n" + json.dumps(fallback) + "\n", encoding="utf-8"
    )
    (tmp_path / "news_sentiment.json").write_text(
        json.dumps({"assessments": {"MSFT": {**good, "symbol": "MSFT"}}}), encoding="utf-8"
    )
    records = load_records(tmp_path)
    assert sorted((r.symbol, r.source) for r in records) == [
        ("MSFT", "universe"),
        ("NVDA", "universe"),
    ]


def test_closes_by_session_drops_todays_unfinished_bar() -> None:
    index = pd.DatetimeIndex(
        ["2026-12-14 05:00", "2026-12-15 05:00"], tz=UTC
    )  # minuit New York
    bars = pd.DataFrame({"close": [10.0, 11.0]}, index=index)
    intraday = datetime(2026, 12, 15, 18, 0, tzinfo=UTC)  # 13:00 New York
    after_close = datetime(2026, 12, 15, 22, 0, tzinfo=UTC)
    assert list(closes_by_session(bars, now=intraday).index) == [date(2026, 12, 14)]
    assert len(closes_by_session(bars, now=after_close)) == 2
