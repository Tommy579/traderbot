"""Évaluation a posteriori des notes d'actualités (étude d'événements).

Question posée : une note du LLM prédit-elle le rendement **relatif** (titre
moins benchmark) des séances suivantes ? Si la réponse est non, le filtre
d'actualités ne peut rien apporter d'autre qu'une protection, et la
découverte de titres achète du bruit.

Règle de datation, sans regard vers le futur : une note émise avant la
clôture de New York (16:00) est mesurée depuis la clôture de cette séance
(le cycle quotidien tourne à 15:55 et peut donc trader à ce prix) ; une note
émise après la clôture, un week-end ou un jour férié, depuis la clôture de
la séance suivante. Le rendement à ``h`` séances est ``close[t+h] / close[t] - 1``.

Ce module ne fait aucun appel réseau : les clôtures sont injectées.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

LOGGER = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
MARKET_CLOSE = time(16, 0)

#: En deçà de cette valeur absolue, une note est considérée neutre : elle
#: n'entre ni dans le taux de bonne direction ni dans les paniers +/-.
NEUTRAL_BAND = 0.2

#: Nombre d'observations sous lequel aucune conclusion n'est affichée.
MIN_OBSERVATIONS = 30


@dataclass(frozen=True, slots=True)
class ScoreRecord:
    """Une note du modèle, telle que journalisée."""

    symbol: str
    score: float
    confidence: float
    critical: bool
    scored_at: datetime
    source: str


@dataclass(frozen=True, slots=True)
class Outcome:
    """Une note et ce que le marché a fait ensuite."""

    record: ScoreRecord
    reference_date: date
    excess_returns: dict[int, float | None]


@dataclass(frozen=True, slots=True)
class HorizonSummary:
    """Synthèse pour un horizon donné (en séances)."""

    horizon: int
    observations: int
    spearman: float | None
    hit_rate: float | None
    directional: int
    bucket_means: dict[str, float | None] = field(default_factory=dict)
    bucket_counts: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Lecture des notes
# ---------------------------------------------------------------------------
def _parse_record(payload: Mapping[str, object], source: str) -> ScoreRecord | None:
    try:
        stamp = datetime.fromisoformat(str(payload["updated_at"]))
        score = float(payload["sentiment_score"])  # type: ignore[arg-type]
        confidence = float(payload["confidence"])  # type: ignore[arg-type]
        symbol = str(payload["symbol"]).strip().upper()
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(score) and math.isfinite(confidence)) or not symbol:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return ScoreRecord(
        symbol=symbol,
        score=score,
        confidence=confidence,
        critical=bool(payload.get("is_critical_threat", False)),
        scored_at=stamp,
        source=str(payload.get("source", source)),
    )


def load_records(state_dir: Path) -> list[ScoreRecord]:
    """Lit le journal ``news_scores.jsonl`` et le complète par ``news_sentiment.json``.

    Le second fichier ne garde que la dernière note par symbole ; il sert
    d'amorçage pour les notes antérieures à la création du journal. Les
    doublons sont éliminés plus tard (une note par symbole et par séance).
    Les notes neutres de repli (confiance nulle : panne, clé absente, aucune
    actualité) sont écartées : elles ne viennent pas du modèle.
    """
    records: list[ScoreRecord] = []
    log_path = state_dir / "news_scores.jsonl"
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, Mapping):
                record = _parse_record(payload, "journal")
                if record is not None:
                    records.append(record)

    snapshot_path = state_dir / "news_sentiment.json"
    if snapshot_path.exists():
        try:
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            snapshot = {}
        assessments = (
            snapshot.get("assessments", {}) if isinstance(snapshot, Mapping) else {}
        )
        if isinstance(assessments, Mapping):
            for payload in assessments.values():
                if isinstance(payload, Mapping):
                    record = _parse_record(payload, "amorçage")
                    if record is not None:
                        records.append(record)

    return [r for r in records if r.confidence > 0.0]


# ---------------------------------------------------------------------------
# Calcul
# ---------------------------------------------------------------------------
def first_tradable_session(scored_at: datetime) -> date:
    """Première séance dont la clôture est postérieure (ou égale) à la note."""
    local = scored_at.astimezone(NEW_YORK)
    if local.time() < MARKET_CLOSE:
        return local.date()
    return local.date() + timedelta(days=1)


def _forward_return(closes: pd.Series, start: int, horizon: int) -> float | None:
    end = start + horizon
    if end >= len(closes):
        return None
    base = float(closes.iloc[start])
    if base <= 0.0:
        return None
    return float(closes.iloc[end]) / base - 1.0


def compute_outcomes(
    records: Iterable[ScoreRecord],
    closes: Mapping[str, pd.Series],
    benchmark: pd.Series,
    horizons: Sequence[int],
) -> list[Outcome]:
    """Associe chaque note au rendement relatif des séances suivantes.

    ``closes`` et ``benchmark`` sont indexés par date de séance (``date``),
    triés. Une seule note par symbole et par séance de référence est gardée
    (la plus récente) : la vigie horaire note parfois le même titre plusieurs
    fois par jour, et compter ces notes séparément gonflerait artificiellement
    l'échantillon.
    """
    latest: dict[tuple[str, date], ScoreRecord] = {}
    bench_dates = list(benchmark.index)
    for record in records:
        series = closes.get(record.symbol)
        if series is None or series.empty:
            continue
        target = first_tradable_session(record.scored_at)
        position = series.index.searchsorted(target)
        if position >= len(series):
            continue
        ref_date = series.index[position]
        key = (record.symbol, ref_date)
        if key not in latest or latest[key].scored_at < record.scored_at:
            latest[key] = record

    outcomes: list[Outcome] = []
    for (symbol, ref_date), record in sorted(latest.items(), key=lambda kv: kv[0]):
        series = closes[symbol]
        start = series.index.get_loc(ref_date)
        if ref_date not in benchmark.index:
            continue
        bench_start = bench_dates.index(ref_date)
        excess: dict[int, float | None] = {}
        for horizon in horizons:
            own = _forward_return(series, start, horizon)
            bench = _forward_return(benchmark, bench_start, horizon)
            excess[horizon] = None if own is None or bench is None else own - bench
        outcomes.append(
            Outcome(record=record, reference_date=ref_date, excess_returns=excess)
        )
    return outcomes


def _bucket(score: float) -> str:
    if score <= -NEUTRAL_BAND:
        return "négatif"
    if score >= NEUTRAL_BAND:
        return "positif"
    return "neutre"


def summarize(outcomes: Sequence[Outcome], horizon: int) -> HorizonSummary:
    """Corrélation de rang, taux de bonne direction et moyenne par panier."""
    pairs = [
        (o.record.score, value)
        for o in outcomes
        if (value := o.excess_returns.get(horizon)) is not None
    ]
    buckets: dict[str, list[float]] = {"négatif": [], "neutre": [], "positif": []}
    for score, value in pairs:
        buckets[_bucket(score)].append(value)

    spearman: float | None = None
    if len(pairs) >= 3:
        frame = pd.DataFrame(pairs, columns=["score", "excess"])
        if frame["score"].nunique() > 1 and frame["excess"].nunique() > 1:
            # Spearman = Pearson sur les rangs (évite une dépendance à scipy).
            ranks = frame.rank()
            spearman = float(ranks["score"].corr(ranks["excess"]))

    directional = [(s, v) for s, v in pairs if abs(s) >= NEUTRAL_BAND and v != 0.0]
    hit_rate = (
        sum(1 for s, v in directional if (s > 0) == (v > 0)) / len(directional)
        if directional
        else None
    )
    return HorizonSummary(
        horizon=horizon,
        observations=len(pairs),
        spearman=spearman,
        hit_rate=hit_rate,
        directional=len(directional),
        bucket_means={k: (sum(v) / len(v) if v else None) for k, v in buckets.items()},
        bucket_counts={k: len(v) for k, v in buckets.items()},
    )


# ---------------------------------------------------------------------------
# Restitution
# ---------------------------------------------------------------------------
def _pct(value: float | None) -> str:
    return "   n/d" if value is None else f"{value * 100:+6.2f} %"


def format_report(summaries: Sequence[HorizonSummary], *, total_records: int) -> str:
    """Rapport texte, en français, avec un verdict prudent."""
    lines = [
        f"Notes analysées : {total_records} (une par titre et par séance)",
        "Rendement mesuré : titre MOINS benchmark, depuis la clôture de la séance de la note.",
        "",
        f"{'Horizon':<13}{'Obs.':>6}{'Corr. rang':>12}{'Bonne dir.':>12}"
        f"{'Négatif':>11}{'Neutre':>11}{'Positif':>11}",
        "-" * 76,
    ]
    for s in summaries:
        corr = "n/d" if s.spearman is None else f"{s.spearman:+.3f}"
        hit = "n/d" if s.hit_rate is None else f"{s.hit_rate * 100:.0f} % ({s.directional})"
        lines.append(
            f"{f'{s.horizon} séance(s)':<13}{s.observations:>6}{corr:>12}{hit:>12}"
            f"{_pct(s.bucket_means['négatif']):>11}{_pct(s.bucket_means['neutre']):>11}"
            f"{_pct(s.bucket_means['positif']):>11}"
        )
    lines.append("")
    lines.append(
        "Lecture : si le modèle voit juste, la corrélation est positive, la bonne "
        "direction dépasse 50 %\net le panier « positif » bat le panier « négatif »."
    )
    usable = max((s.observations for s in summaries), default=0)
    if usable < MIN_OBSERVATIONS:
        lines.append(
            f"Verdict : échantillon trop petit ({usable} < {MIN_OBSERVATIONS}) — "
            "aucune conclusion possible, laissez le journal se remplir."
        )
    else:
        lines.append(
            "Verdict : une corrélation entre -0,05 et +0,05, ou une bonne direction "
            "proche de 50 %,\nsignifie que les notes ne prédisent rien d'exploitable."
        )
    return "\n".join(lines)


def outcomes_frame(outcomes: Sequence[Outcome], horizons: Sequence[int]) -> pd.DataFrame:
    """Détail ligne à ligne, pour export CSV."""
    rows = []
    for o in outcomes:
        row: dict[str, object] = {
            "symbol": o.record.symbol,
            "scored_at": o.record.scored_at.isoformat(),
            "reference_date": o.reference_date.isoformat(),
            "score": o.record.score,
            "confidence": o.record.confidence,
            "critical": o.record.critical,
            "source": o.record.source,
        }
        for h in horizons:
            row[f"excess_{h}d"] = o.excess_returns.get(h)
        rows.append(row)
    return pd.DataFrame(rows)


def closes_by_session(bars: pd.DataFrame, *, now: datetime) -> pd.Series:
    """Clôtures indexées par date de séance new-yorkaise, sans la barre du jour en cours."""
    index = pd.DatetimeIndex(bars.index)
    if index.tz is None:
        index = index.tz_localize(UTC)
    dates = [ts.date() for ts in index.tz_convert(NEW_YORK)]
    series = pd.Series(bars["close"].to_numpy(dtype=float), index=dates)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    local_now = now.astimezone(NEW_YORK)
    if local_now.time() < MARKET_CLOSE:
        series = series[series.index < local_now.date()]
    return series
