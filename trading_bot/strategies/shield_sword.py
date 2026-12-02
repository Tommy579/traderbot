"""Stratégie Bouclier + Épée (Core-Satellite CPPI).

Philosophie :
* 70 % du portefeuille dans l'actif du Bouclier (« Le Bouclier ») : un support
  défensif réel (SGOV, Bons du Trésor US court terme), acheté sur le marché et
  sans stop. Le cash nu ne rapporte rien chez le courtier paper : c'est le
  titre qui porte le rendement sans risque.
* 30 % répartis équitablement sur le Top 3 des actions en forte tendance (« L'Épée »),
  soit 10 % du portefeuille par action.
* Rebalancement lent (le premier jour de bourse du mois, soit ~20 séances) :
  - Sélection Top 3 sur SMA(100), rendement 60j > 0 et score momentum composite
    (0.6 * r60 + 0.4 * r120) / vol60.
  - Conservation stricte des 3 lignes en HOLD entre deux rebalancements.
  - Si une action reste dans le Top 3 au rebalancement : conservée en HOLD (0 frais).
  - Stop-Loss catastrophe ultra-large (5.0 * ATR ou perte max -12 % sur la ligne)
    pour ne jamais être éjecté par le bruit quotidien.
  - Si SPY < SMA(200) au rebalancement : 100 % sur le Bouclier sans risque.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from typing import ClassVar, Final

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from trading_bot.data.loader import compute_atr, momentum_zscores
from trading_bot.strategies.base import SignalType, Strategy, StrategyError

#: Séances de bourse par mois, pour convertir ``sword_rebalance_days`` en mois.
_SESSIONS_PER_MONTH: Final[float] = 21.0
#: Rendement minimal sur 60 séances (+1 %, soit ~4 % annualisé) pour justifier
#: de sortir du Bouclier sans risque (SGOV) vers une action offensive.
_MIN_FAST_RETURN: Final[float] = 0.01
#: Seuil de rupture franche du benchmark sous sa SMA(200) (-3 %) autorisant
#: un repli défensif anticipé en cours de mois sans whipsaw sur un simple contact.
_MIDMONTH_BEAR_BREAK_RATIO: Final[float] = 0.97


class ShieldSwordParams(BaseModel):
    """Paramètres configurables de la stratégie Bouclier + Épée."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shield_allocation_pct: float = Field(0.70, ge=0.0, le=1.0)
    sword_allocation_pct: float = Field(0.30, ge=0.0, le=1.0)
    sword_top_n: int = Field(3, ge=1, le=20)
    sword_rebalance_days: int = Field(20, ge=1, le=250)
    sword_trend_sma: int = Field(100, ge=10, le=500)
    benchmark_trend_sma: int = Field(200, ge=10, le=500)
    fast_mom: int = Field(60, ge=5, le=250)
    slow_mom: int = Field(120, ge=10, le=500)
    vol_length: int = Field(60, ge=10, le=250)
    atr_length: int = Field(14, ge=2, le=100)
    sword_stop_atr_multiplier: float = Field(5.0, ge=1.0, le=20.0)
    sword_max_loss_pct: float = Field(0.12, ge=0.01, le=0.50)
    dynamic_allocation: bool = True
    strong_bull_sword_pct: float = Field(0.50, ge=0.0, le=1.0)
    strong_bull_sma: int = Field(50, ge=5, le=200)
    strong_bull_max_vol: float = Field(0.22, ge=0.05, le=1.0)
    shield_symbol: str = "SGOV"
    shield_symbols: tuple[str, ...] = ("SGOV", "BRK.B", "WMT", "KO")

    @model_validator(mode="after")
    def _validate(self) -> ShieldSwordParams:
        if self.fast_mom >= self.slow_mom:
            raise ValueError("fast_mom doit être strictement inférieur à slow_mom")
        if self.shield_allocation_pct + self.sword_allocation_pct > 1.0 + 1e-6:
            raise ValueError("l'allocation bouclier + épée ne peut pas dépasser 100 %")
        return self


class ShieldSwordStrategy(Strategy):
    """Stratégie Core-Satellite CPPI : 70 % Bouclier défensif + 30 % Épée momentum mensuelle."""

    name: ClassVar[str] = "shield_sword"
    benchmark_symbol: str | None = "SPY"
    indicator_columns: ClassVar[tuple[str, ...]] = (
        "sma_100",
        "composite_mom",
        "atr",
        "proposed_stop",
    )

    def __init__(
        self,
        params: ShieldSwordParams | None = None,
        *,
        benchmark: pd.DataFrame | None = None,
    ) -> None:
        self._params = params or ShieldSwordParams()
        self._benchmark_close: pd.Series | None = None
        self._universe: dict[str, pd.DataFrame] = {}
        self._top_by_date: dict[pd.Timestamp, set[str]] = {}
        self._rebalance_dates: set[pd.Timestamp] = set()
        self._start_date: pd.Timestamp | None = None
        self._current_symbol: str = ""
        if benchmark is not None:
            self.set_benchmark(benchmark)

    @property
    def params(self) -> ShieldSwordParams:
        """Paramètres effectifs de la stratégie."""
        return self._params

    def allocation_schedule(
        self, benchmark: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """Calcule l'allocation dynamique (shield_pct, sword_pct, regime) par séance.

        Sans lookahead : la ligne ``t`` n'utilise que les clôtures du benchmark
        jusqu'à ``t`` inclus.

        Trois paliers :
        * **strong_bull** : ``SPY > SMA200`` et ``SPY > SMA50`` avec volatilité
          20j annualisée ``<= strong_bull_max_vol`` → Épée portée à
          ``strong_bull_sword_pct`` (50 % par défaut), Bouclier à ``1 - sword``.
        * **cautious_bull** : ``SPY > SMA200`` mais tendance courte fragile ou
          volatilité élevée (ou ``dynamic_allocation=False``) → base ``70 / 30``.
        * **bear** : ``SPY <= SMA200`` → ``99,5 %`` Bouclier, ``0 %`` Épée.
        """
        close: pd.Series | None = None
        if benchmark is not None and not benchmark.empty and "close" in benchmark.columns:
            close = benchmark["close"].astype(float)
        elif self._benchmark_close is not None and not self._benchmark_close.empty:
            close = self._benchmark_close.astype(float)

        base_shield = self._params.shield_allocation_pct
        base_sword = self._params.sword_allocation_pct
        if close is None or close.empty:
            return pd.DataFrame(
                columns=["shield_pct", "sword_pct", "regime"],
                index=pd.DatetimeIndex([], tz="UTC"),
            )

        sma_long = close.rolling(self._params.benchmark_trend_sma).mean()
        sma_short = close.rolling(self._params.strong_bull_sma).mean()
        vol_20 = close.pct_change().rolling(20).std() * math.sqrt(252.0)

        strong_sword = max(base_sword, min(self._params.strong_bull_sword_pct, 1.0))
        strong_shield = max(0.0, 1.0 - strong_sword)

        shield_vals = np.full(len(close), base_shield, dtype=float)
        sword_vals = np.full(len(close), base_sword, dtype=float)
        regimes = np.full(len(close), "cautious_bull", dtype=object)

        sma_long_ready = sma_long.notna().to_numpy(dtype=bool)
        is_bear = sma_long_ready & (close <= sma_long).to_numpy(dtype=bool)
        shield_vals[is_bear] = max(base_shield, 0.995)
        sword_vals[is_bear] = 0.0
        regimes[is_bear] = "bear"

        if self._params.dynamic_allocation and strong_sword > base_sword:
            vol_ok = vol_20.isna() | (vol_20 <= self._params.strong_bull_max_vol)
            is_strong_bull = (
                sma_long_ready
                & sma_short.notna().to_numpy(dtype=bool)
                & (close > sma_long).to_numpy(dtype=bool)
                & (close > sma_short).to_numpy(dtype=bool)
                & vol_ok.to_numpy(dtype=bool)
            )
            shield_vals[is_strong_bull] = strong_shield
            sword_vals[is_strong_bull] = strong_sword
            regimes[is_strong_bull] = "strong_bull"

        return pd.DataFrame(
            {
                "shield_pct": shield_vals,
                "sword_pct": sword_vals,
                "regime": regimes,
            },
            index=close.index,
        )

    def current_allocation(
        self, benchmark: pd.DataFrame | None = None
    ) -> tuple[float, float, str]:
        """Retourne ``(shield_pct, sword_pct, regime)`` pour la dernière barre achevée."""
        schedule = self.allocation_schedule(benchmark)
        if schedule.empty:
            return (
                self._params.shield_allocation_pct,
                self._params.sword_allocation_pct,
                "cautious_bull",
            )
        last = schedule.iloc[-1]
        return (
            float(last["shield_pct"]),
            float(last["sword_pct"]),
            str(last["regime"]),
        )

    @property
    def warmup_bars(self) -> int:
        """Barres nécessaires pour stabiliser SMA(100), momentum 120j et SPY SMA(200)."""
        return (
            max(
                self._params.benchmark_trend_sma,
                self._params.sword_trend_sma,
                self._params.slow_mom + 1,
                self._params.vol_length + 2,
                self._params.atr_length + 1,
            )
            + 1
        )

    @property
    def rebalance_period_months(self) -> int:
        """Nombre de mois entre deux rebalancements, dérivé de ``sword_rebalance_days``.

        Le rebalancement est ancré sur le calendrier (premier jour de bourse du
        mois) et non sur la fenêtre de barres fournie : c'est la seule façon
        qu'une même date soit un rebalancement en backtest **et** en live, où la
        fenêtre glisse à chaque cycle. ``sword_rebalance_days`` (20 séances par
        défaut, soit un mois) est converti en mois ; en dessous d'un mois, la
        périodicité retombe sur mensuel.
        """
        return max(1, round(self._params.sword_rebalance_days / _SESSIONS_PER_MONTH))

    def next_rebalance_date(self, current_date: date) -> date:
        """Calcule la date du prochain rebalancement (premier jour ouvré du mois cible)."""
        year, month = current_date.year, current_date.month

        def first_bday_of_month(y: int, m: int) -> date:
            cand = date(y, m, 1)
            if cand.weekday() == 5:
                return date(y, m, 3)
            if cand.weekday() == 6:
                return date(y, m, 2)
            return cand

        period = self.rebalance_period_months
        current_month_index = year * 12 + month
        if current_month_index % period == 0:
            first_bday = first_bday_of_month(year, month)
            if first_bday > current_date:
                return first_bday

        while True:
            month += 1
            if month > 12:
                year += 1
                month = 1
            month_index = year * 12 + month
            if month_index % period == 0:
                return first_bday_of_month(year, month)

    def days_to_next_rebalance(
        self, as_of: date | datetime | pd.Timestamp
    ) -> tuple[int, int]:
        """Retourne (jours_calendaires, séances_ouvrées) d'ici le prochain rebalancement."""
        cur_date = (
            as_of.date() if isinstance(as_of, (datetime, pd.Timestamp)) else as_of
        )
        target = self.next_rebalance_date(cur_date)
        cal_days = max(0, (target - cur_date).days)
        b_days = sum(
            1
            for i in range(1, cal_days + 1)
            if (cur_date + timedelta(days=i)).weekday() < 5
        )
        return cal_days, b_days

    def _rebalance_mask(self, index: pd.DatetimeIndex) -> np.ndarray:
        """Vrai pour le premier jour de bourse d'un mois de rebalancement.

        Le premier point de l'index n'est jamais retenu : sans barre
        précédente, rien ne prouve qu'il ouvre un mois (une fenêtre glissante
        peut commencer en milieu de mois).
        """
        months = np.asarray(index.year) * 12 + np.asarray(index.month)
        mask = np.zeros(len(index), dtype=bool)
        if len(index) > 1:
            mask[1:] = months[1:] != months[:-1]
        period = self.rebalance_period_months
        if period > 1:
            mask &= months % period == 0
        return mask

    @staticmethod
    def _is_eligible(
        close: float,
        sma: float,
        benchmark_bull: bool,
        ret_fast: float,
        composite: float,
    ) -> bool:
        """Tendance haussière, momentum supérieur au taux sans risque et marché porteur."""
        if not benchmark_bull:
            return False
        if not (
            pd.notna(close) and pd.notna(sma) and pd.notna(ret_fast) and pd.notna(composite)
        ):
            return False
        return bool(close > sma and ret_fast > _MIN_FAST_RETURN and composite > 0.0)

    def set_start_date(self, start_date: datetime | date | str | None) -> None:
        """Fixe la date de début de simulation pour aligner les rebalancements."""
        if start_date is not None:
            ts = pd.Timestamp(start_date)
            self._start_date = (
                ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            )
        else:
            self._start_date = None
        if self._universe:
            self._precompute_rankings()

    def set_benchmark(self, bars: pd.DataFrame) -> None:
        """Injecte les barres du benchmark (contrat identique aux barres symbole)."""
        if bars is None or bars.empty:
            raise StrategyError("benchmark vide")
        if "close" not in bars.columns:
            raise StrategyError("benchmark sans colonne 'close'")
        index = bars.index
        if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
            raise StrategyError("l'index du benchmark doit être timezone-aware (UTC)")
        if not index.is_monotonic_increasing or index.has_duplicates:
            raise StrategyError("l'index du benchmark doit être trié et sans doublons")
        close = bars["close"].astype(float)
        if not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
            raise StrategyError("clôtures du benchmark invalides")
        self._benchmark_close = close.copy()
        if self._universe:
            self._precompute_rankings()

    def set_universe(self, universe: Mapping[str, pd.DataFrame]) -> None:
        """Enregistre l'ensemble des données de l'univers pour le classement transversal."""
        self._universe = {k: v.copy() for k, v in universe.items()}
        self._precompute_rankings()

    def _precompute_rankings(self) -> None:
        """Précalcule le classement transversal Top N sur chaque date de rebalancement."""
        if not self._universe:
            self._top_by_date = {}
            self._rebalance_dates = set()
            return

        scores: dict[str, pd.Series] = {}
        smas: dict[str, pd.Series] = {}
        closes: dict[str, pd.Series] = {}
        ret60s: dict[str, pd.Series] = {}

        shield_set = set(self._params.shield_symbols)
        for sym, df in self._universe.items():
            if sym in shield_set or sym == self.benchmark_symbol:
                continue
            if "close" not in df.columns or len(df) <= self.warmup_bars:
                continue
            c = df["close"].astype(float)
            closes[sym] = c
            smas[sym] = c.rolling(self._params.sword_trend_sma).mean()
            r60 = (c - c.shift(self._params.fast_mom)) / c.shift(self._params.fast_mom)
            z_fast, z_slow = momentum_zscores(
                c,
                fast_length=self._params.fast_mom,
                slow_length=self._params.slow_mom,
                vol_length=self._params.vol_length,
            )
            scores[sym] = 0.6 * z_fast + 0.4 * z_slow
            ret60s[sym] = r60

        if not scores:
            self._top_by_date = {}
            self._rebalance_dates = set()
            return

        bench_bull: dict[pd.Timestamp, bool] = {}
        if (
            self._benchmark_close is not None
            and len(self._benchmark_close) >= self._params.benchmark_trend_sma
        ):
            bench_sma = self._benchmark_close.rolling(
                self._params.benchmark_trend_sma
            ).mean()
            b_bull = self._benchmark_close > bench_sma
            bench_bull = b_bull.to_dict()

        ref_index = pd.DatetimeIndex(
            self._benchmark_close.index
            if self._benchmark_close is not None
            else sorted(set().union(*(s.index for s in scores.values())))
        )

        if len(ref_index) <= self.warmup_bars:
            self._top_by_date = {}
            self._rebalance_dates = set()
            return

        # Dates de rebalancement : ancrées sur le calendrier, donc identiques
        # quelle que soit la profondeur de la fenêtre fournie (live compris).
        start_ts = self._start_date
        rebal_dates_list = [
            stamp
            for stamp, is_rebalance in zip(
                ref_index, self._rebalance_mask(ref_index), strict=True
            )
            if is_rebalance and (start_ts is None or stamp >= start_ts)
        ]

        rebal_dates = set(rebal_dates_list)
        self._top_by_date = {}

        for dt in rebal_dates_list:
            # Marché baissier sur SPY : zéro action offensive éligible (100 % Bouclier)
            if bench_bull and not bench_bull.get(dt, False):
                self._top_by_date[dt] = set()
                continue

            candidates: list[tuple[float, str]] = []
            for sym, sc in scores.items():
                if dt not in sc.index:
                    continue
                if self._is_eligible(
                    float(closes[sym].loc[dt]),
                    float(smas[sym].loc[dt]),
                    True,
                    float(ret60s[sym].loc[dt]),
                    float(sc.loc[dt]),
                ):
                    candidates.append((float(sc.loc[dt]), sym))

            candidates.sort(key=lambda item: item[0], reverse=True)
            top_syms = {item[1] for item in candidates[: self._params.sword_top_n]}
            self._top_by_date[dt] = top_syms

        self._rebalance_dates = rebal_dates

    def prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Calcule SMA(100), score momentum composite, ATR et stop catastrophe."""
        out = bars.copy()
        close = out["close"].astype(float)
        out["sma_100"] = close.rolling(self._params.sword_trend_sma).mean()
        r60 = (close - close.shift(self._params.fast_mom)) / close.shift(
            self._params.fast_mom
        )
        z_fast, z_slow = momentum_zscores(
            close,
            fast_length=self._params.fast_mom,
            slow_length=self._params.slow_mom,
            vol_length=self._params.vol_length,
        )
        out["composite_mom"] = 0.6 * z_fast + 0.4 * z_slow
        out["ret_60"] = r60
        atr = compute_atr(bars, length=self._params.atr_length)
        out["atr"] = atr

        stop_atr = close - self._params.sword_stop_atr_multiplier * atr
        stop_loss = close * (1.0 - self._params.sword_max_loss_pct)
        out["proposed_stop"] = np.maximum(stop_atr, stop_loss)

        if (
            self._benchmark_close is not None
            and len(self._benchmark_close) >= self._params.benchmark_trend_sma
        ):
            bench_c = self._benchmark_close.reindex(out.index, method="ffill")
            bench_sma = bench_c.rolling(self._params.benchmark_trend_sma).mean()
            out["benchmark_bull"] = (bench_c > bench_sma).fillna(False)
            out["benchmark_bear_break"] = (
                bench_c < bench_sma * _MIDMONTH_BEAR_BREAK_RATIO
            ).fillna(False)
        else:
            out["benchmark_bull"] = True
            out["benchmark_bear_break"] = False

        warmup_idx = out.index[: self.warmup_bars]
        out.loc[warmup_idx, list(self.indicator_columns)] = np.nan
        return out

    def generate_signals(self, bars: pd.DataFrame, *, symbol: str = "") -> pd.DataFrame:
        """Mémorise le symbole actif avant d'exécuter la génération vectorisée."""
        self._current_symbol = symbol or str(bars.attrs.get("symbol", ""))
        return super().generate_signals(bars, symbol=symbol)

    def compute_signals(self, prepared: pd.DataFrame) -> pd.Series:
        """Génère BUY / SELL / HOLD selon le calendrier de rebalancement.

        La règle est **sans état** : à chaque date de rebalancement, un actif
        retenu dans le Top N reçoit BUY, les autres SELL. Supprimer un BUY au
        motif qu'on détenait déjà la ligne ferait diverger le live du backtest :
        le portefeuille réel peut très bien ne pas la détenir (cycle manqué,
        position vendue par un stop, bot démarré plus tard). En backtest comme
        en live, le moteur de risque rejette un BUY sur une position déjà
        ouverte — c'est lui qui garantit l'absence de doublon, pas la stratégie.
        """
        sym = self._current_symbol
        signals = pd.Series(SignalType.HOLD, index=prepared.index, dtype=object)

        # Si le symbole fait partie du Bouclier (Safe Haven / SGOV), la stratégie offensive ne le trade pas
        if sym and (
            sym in self._params.shield_symbols or sym == self._params.shield_symbol
        ):
            return signals

        close = prepared["close"].astype(float)
        sma = prepared["sma_100"]
        bench_bull = prepared.get("benchmark_bull")
        if bench_bull is None:
            bench_bull = pd.Series(True, index=prepared.index)
        composite = prepared["composite_mom"]
        ret_fast = prepared.get("ret_60", pd.Series(1.0, index=prepared.index))

        for position in np.flatnonzero(self._rebalance_mask(prepared.index)):
            if position < self.warmup_bars:
                continue
            stamp = prepared.index[position]
            if self._top_by_date:
                selected = sym in self._top_by_date.get(stamp, set())
            else:
                # Mode isolé (un seul ticker, pas de classement transversal) :
                # mêmes critères d'éligibilité que le classement Top N.
                selected = self._is_eligible(
                    float(close.iloc[position]),
                    float(sma.iloc[position]),
                    bool(bench_bull.iloc[position]),
                    float(ret_fast.iloc[position]),
                    float(composite.iloc[position]),
                )
            signals.iloc[position] = SignalType.BUY if selected else SignalType.SELL

        # Repli défensif anticipé en cours de mois si le benchmark casse
        # franchement sous sa SMA(200) (-3 %) : évite d'attendre 3 semaines
        # lors d'un krach soudain tout en ignorant les simples contacts.
        bear_break = prepared.get("benchmark_bear_break")
        if bear_break is not None:
            for position in np.flatnonzero(bear_break.to_numpy(dtype=bool)):
                if position >= self.warmup_bars:
                    signals.iloc[position] = SignalType.SELL

        return signals

    def conviction(self, prepared: pd.DataFrame, action: SignalType) -> float:
        """Conviction à 1 si BUY, 0 sinon."""
        return 1.0 if action is SignalType.BUY else 0.0

    def explain(self, prepared: pd.DataFrame, action: SignalType) -> str:
        """Explication lisible du signal produit."""
        sym = self._current_symbol
        if sym and (
            sym in self._params.shield_symbols or sym == self._params.shield_symbol
        ):
            return (
                f"Bouclier : {sym} actif défensif, financé par le cycle "
                "(sans stop, sans écrémage)"
            )
        top_n = self._params.sword_top_n
        sma_p = self._params.sword_trend_sma
        if action is SignalType.BUY:
            return (
                f"Bouclier+Épée : {sym} sélectionné dans le Top {top_n} "
                f"au rebalancement (tendance > SMA{sma_p}, r60j > 0 et SPY haussier)"
            )
        if action is SignalType.SELL:
            return (
                f"Bouclier+Épée : sortie de {sym} "
                f"(sorti du Top {top_n} lors du rebalancement mensuel)"
            )
        cal_days, b_days = self.days_to_next_rebalance(
            prepared.index[-1] if not prepared.empty else date.today()
        )
        if cal_days == 0:
            rebal_str = "rebalancement aujourd'hui"
        elif cal_days == 1:
            rebal_str = "rebalancement demain"
        else:
            rebal_str = f"prochain rebalancement dans {cal_days} jours ({b_days} séances)"
        return (
            f"Bouclier+Épée : {sym} maintenu (conservation stricte, {rebal_str})"
        )

    def describe(self) -> dict[str, str]:
        """Description journalisable des paramètres de la stratégie."""
        return {
            "strategy": self.name,
            "shield_allocation": f"{self._params.shield_allocation_pct:.0%}",
            "sword_allocation": f"{self._params.sword_allocation_pct:.0%}",
            "dynamic_allocation": str(self._params.dynamic_allocation),
            "strong_bull_sword": f"{self._params.strong_bull_sword_pct:.0%}",
            "sword_top_n": str(self._params.sword_top_n),
            "rebalance_days": str(self._params.sword_rebalance_days),
            "trend_sma": str(self._params.sword_trend_sma),
            "benchmark_trend_sma": str(self._params.benchmark_trend_sma),
            "stop_atr_multiplier": str(self._params.sword_stop_atr_multiplier),
            "max_loss_pct": f"{self._params.sword_max_loss_pct:.0%}",
            "warmup_bars": str(self.warmup_bars),
        }


__all__ = ["ShieldSwordParams", "ShieldSwordStrategy"]
