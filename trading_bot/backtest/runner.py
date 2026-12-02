"""Moteur de backtest déterministe, sans lookahead.

Modèle d'exécution :

* les signaux sont calculés de façon **vectorisée** sur les clôtures ;
* un signal issu de la barre ``t`` n'est exécuté qu'à l'ouverture de la barre
  ``t + execution_delay_bars`` (1 par défaut) ;
* chaque exécution paie un slippage et une commission (0,1 % par défaut,
  paramétrables) ;
* les stops sont vérifiés sur le ``low`` de la barre suivante, avec exécution au
  prix du stop (ou à l'ouverture en cas de gap défavorable) ;
* le trailing stop n'est relevé qu'après la clôture, donc jamais appliqué
  rétroactivement à la barre qui l'a déclenché.

Le dimensionnement passe par le même :class:`~trading_bot.risk.engine.RiskEngine`
que le live : un backtest ne peut pas exécuter une taille que le risque
refuserait en production. Aucun aléa n'est utilisé : deux exécutions sur les
mêmes données produisent le même résultat au centime près.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Final
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from trading_bot.config import BacktestConfig, RiskConfig
from trading_bot.data.loader import (
    BarFrame,
    DataError,
    compute_atr,
    momentum_zscores,
    trend_regime,
)
from trading_bot.risk.engine import (
    AccountState,
    HaltEvent,
    NewsSignal,
    Position,
    RiskDecision,
    RiskEngine,
)
from trading_bot.strategies.base import SignalType, Strategy, StrategyError

_EPSILON: Final[float] = 1e-9


class BacktestError(RuntimeError):
    """Données ou configuration incompatibles avec le moteur de backtest."""


@dataclass(frozen=True, slots=True)
class Trade:
    """Aller-retour complet d'une position, frais inclus."""

    symbol: str
    qty: float
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    fees: float
    pnl: float
    return_pct: float
    exit_reason: str
    bars_held: int

    @property
    def is_win(self) -> bool:
        """``True`` si l'aller-retour est profitable après frais."""
        return self.pnl > 0.0


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Résultat complet et sérialisable d'un backtest."""

    equity_curve: pd.DataFrame
    trades: tuple[Trade, ...]
    metrics: Mapping[str, float | int | None]
    halts: tuple[HaltEvent, ...]
    initial_equity: float
    symbols: tuple[str, ...]
    strategy_name: str
    final_positions: Mapping[str, float] = field(default_factory=dict)

    def trades_frame(self) -> pd.DataFrame:
        """Retourne les trades sous forme de DataFrame (une ligne par trade)."""
        columns = [
            "symbol",
            "qty",
            "entry_time",
            "entry_price",
            "exit_time",
            "exit_price",
            "fees",
            "pnl",
            "return_pct",
            "exit_reason",
            "bars_held",
        ]
        if not self.trades:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([self._trade_row(trade) for trade in self.trades])[columns]

    @staticmethod
    def _trade_row(trade: Trade) -> dict[str, object]:
        """Convertit un trade en dictionnaire plat."""
        return {
            "symbol": trade.symbol,
            "qty": trade.qty,
            "entry_time": trade.entry_time,
            "entry_price": trade.entry_price,
            "exit_time": trade.exit_time,
            "exit_price": trade.exit_price,
            "fees": trade.fees,
            "pnl": trade.pnl,
            "return_pct": trade.return_pct,
            "exit_reason": trade.exit_reason,
            "bars_held": trade.bars_held,
        }

    def to_dict(self) -> dict[str, object]:
        """Représentation JSON-compatible (``NaN``/``inf`` deviennent ``None``)."""
        return {
            "strategy": self.strategy_name,
            "symbols": list(self.symbols),
            "initial_equity": self.initial_equity,
            "final_positions": dict(self.final_positions),
            "metrics": {key: _json_number(value) for key, value in self.metrics.items()},
            "trades": [
                {
                    "symbol": trade.symbol,
                    "qty": trade.qty,
                    "entry_time": trade.entry_time.isoformat(),
                    "entry_price": trade.entry_price,
                    "exit_time": trade.exit_time.isoformat(),
                    "exit_price": trade.exit_price,
                    "fees": trade.fees,
                    "pnl": trade.pnl,
                    "return_pct": trade.return_pct,
                    "exit_reason": trade.exit_reason,
                    "bars_held": trade.bars_held,
                }
                for trade in self.trades
            ],
            "halts": [
                {
                    "scope": halt.scope.value,
                    "reason": halt.reason,
                    "session_date": halt.session_date.isoformat(),
                    "equity": halt.equity,
                    "daily_pnl_pct": halt.daily_pnl_pct,
                    "drawdown_pct": halt.drawdown_pct,
                }
                for halt in self.halts
            ],
            "equity_curve": [
                {
                    "timestamp": index.isoformat(),
                    **{
                        column: _json_number(value)
                        for column, value in row.items()
                        if column != "timestamp"
                    },
                }
                for index, row in self.equity_curve.iterrows()
            ],
        }


@dataclass(slots=True)
class _OpenTrade:
    """Métadonnées internes d'une position encore ouverte."""

    entry_time: pd.Timestamp
    entry_price: float
    qty: float
    entry_fee: float
    bars_held: int = 1


@dataclass
class _Simulation:
    """État mutable d'une exécution de backtest (jamais partagé entre runs)."""

    config: BacktestConfig
    risk: RiskEngine
    account: AccountState
    trades: list[Trade] = field(default_factory=list)
    open_trades: dict[str, _OpenTrade] = field(default_factory=dict)
    marks: dict[str, float] = field(default_factory=dict)
    atrs: dict[str, float] = field(default_factory=dict)
    halts: list[HaltEvent] = field(default_factory=list)
    equity_rows: list[dict[str, object]] = field(default_factory=list)
    entry_candidates: int = 0
    entry_rejections: int = 0
    cash_skips: int = 0
    exit_count: int = 0
    is_shield_sword: bool = False
    shield_dynamic_allocation: bool = False
    shield_symbol: str = "SGOV"
    shield_allocation_pct: float = 0.70
    sword_target_weight: float = 0.10
    sword_top_n: int = 3
    shield_regime: str = "cautious_bull"
    sword_stop_atr_multiplier: float = 5.0
    sword_max_loss_pct: float = 0.12
    cash_yield_pct: float = 0.0
    news_hook: Callable[[str, pd.Timestamp], NewsSignal | None] | None = None

    def process_exits(
        self,
        symbol: str,
        timestamp: pd.Timestamp,
        row: pd.Series,
        signal_prev: SignalType,
    ) -> bool:
        """Traite les sorties (panique news, SELL stratégie, stop) avant toute entrée."""
        session_date = _session_date(timestamp, self.config.market_timezone)
        self.risk.start_session(self.account, session_date=session_date)

        position = self.account.positions.get(symbol)
        if position is None:
            return False
        exited = False
        now = timestamp.to_pydatetime()
        # Sortie d'urgence sur actualité critique : même primauté qu'en
        # live, où elle passe avant le stop (sur un krach, le stop glisse).
        news = self.news_hook(symbol, timestamp) if self.news_hook is not None else None
        panic = self.risk.evaluate_news_panic_exit(
            position, news=news, price=float(row["open"]), now=now
        )
        if panic is not None:
            self._execute_sell(panic, timestamp, float(row["open"]))
            exited = True
        elif signal_prev is SignalType.SELL:
            self._exit_at(symbol, timestamp, float(row["open"]), "strategy_exit")
            exited = True
        elif position.stop_price is not None:
            # Le stop s'applique à toute position qui en porte un : en live,
            # la vigie contrôle aussi les safe havens. Le Bouclier, lui,
            # n'a pas de stop (le moteur de risque le lui refuse).
            stop = position.stop_price
            trailing = (
                position.initial_stop_price is not None
                and stop > position.initial_stop_price
            )
            label = "trailing_stop" if trailing else "stop_loss"
            if float(row["open"]) <= stop:
                self._exit_at(symbol, timestamp, float(row["open"]), "stop_gap")
                exited = True
            elif float(row["low"]) <= stop:
                self._exit_at(symbol, timestamp, stop, label)
                exited = True

        if exited:
            self._recompute_equity()
        return exited

    def process_entry_and_mark(
        self,
        symbol: str,
        timestamp: pd.Timestamp,
        row: pd.Series,
        signal_prev: SignalType,
        atr_prev: float,
        *,
        exited_this_bar: bool = False,
    ) -> None:
        """Traite l'entrée éventuelle, le trailing stop et le mark-to-market."""
        session_date = _session_date(timestamp, self.config.market_timezone)
        self.risk.start_session(self.account, session_date=session_date)

        if (
            signal_prev is SignalType.BUY
            and symbol not in self.account.positions
            and not exited_this_bar
            and ((math.isfinite(atr_prev) and atr_prev > 0.0) or self.is_shield_sword)
        ):
            self._enter(symbol, timestamp, row, atr_prev, session_date)

        position = self.account.positions.get(symbol)
        if position is not None:
            meta = self.open_trades.get(symbol)
            if meta is not None and meta.entry_time != timestamp:
                meta.bars_held += 1
            # Le trailing est proposé pour toutes les positions : c'est le
            # moteur de risque qui l'interdit au Bouclier, pas le backtest.
            # Sur Bouclier+Épée, le trailing conserve le multiple large (5xATR)
            # afin de ne pas éjecter les gagnants sur le bruit journalier.
            trailing_update = self.risk.update_trailing_stop(
                position,
                price=float(row["close"]),
                atr=float(row["atr"]) if math.isfinite(float(row["atr"])) else 0.0,
                trailing_atr_multiple=(
                    self.sword_stop_atr_multiplier if self.is_shield_sword else None
                ),
            )
            if trailing_update is not None:
                self.risk.apply_trailing_stop(self.account, trailing_update)

        self.marks[symbol] = float(row["close"])
        self.atrs[symbol] = float(row["atr"]) if math.isfinite(float(row["atr"])) else 0.0
        self.risk.mark_to_market(self.account, self.marks)
        self._recompute_equity()

    def process_bar(
        self,
        symbol: str,
        timestamp: pd.Timestamp,
        row: pd.Series,
        signal_prev: SignalType,
        atr_prev: float,
    ) -> None:
        """Traite une barre pour un symbole : sorties, entrée, trailing."""
        exited = self.process_exits(symbol, timestamp, row, signal_prev)
        self.process_entry_and_mark(
            symbol, timestamp, row, signal_prev, atr_prev, exited_this_bar=exited
        )

    def close_bar(self, timestamp: pd.Timestamp) -> None:
        """Contrôle les circuit breakers, liquide si nécessaire, prend un snapshot."""
        session_date = _session_date(timestamp, self.config.market_timezone)
        event = self.risk.update_risk_state(self.account, session_date=session_date)
        if event is not None:
            self.halts.append(event)
            for symbol in sorted(list(self.account.positions)):
                reference = self.marks.get(
                    symbol, self.account.positions[symbol].current_price
                )
                self._exit_at(symbol, timestamp, reference, "circuit_breaker")
            self._recompute_equity()

        # Gestion de portefeuille de fin de barre : exactement les mêmes
        # appels au moteur de risque que le cycle live, sur les prix de clôture.
        self._portfolio_actions(timestamp, session_date)

        if self.cash_yield_pct > 0.0 and self.account.cash > 0.0:
            # Opt-in explicite : le compte paper Alpaca ne rémunère pas le cash,
            # donc 0 par défaut (sinon le backtest invente du rendement).
            daily_rate = self.cash_yield_pct / self.config.annualization_factor
            self.account.cash *= 1.0 + daily_rate
            self.account.buying_power = self.account.cash
            self._recompute_equity()

        drawdown = self.account.drawdown_pct

        self.equity_rows.append(
            {
                "timestamp": timestamp,
                "equity": self.account.equity,
                "cash": self.account.cash,
                "gross_exposure": self.account.gross_exposure,
                "positions": len(self.account.positions),
                "drawdown_pct": drawdown,
                "halted": self.account.halted,
            }
        )

    def _enter(
        self,
        symbol: str,
        timestamp: pd.Timestamp,
        row: pd.Series,
        atr: float,
        session_date: date,
    ) -> None:
        """Demande l'approbation du risque puis simule le fill à l'ouverture."""
        self.entry_candidates += 1
        open_price = float(row["open"])
        decision_price = open_price * (1.0 + self.config.slippage_pct)
        news = self.news_hook(symbol, timestamp) if self.news_hook is not None else None
        is_shield_asset = self.is_shield_sword and (
            symbol == self.shield_symbol or symbol in self.risk.config.safe_haven_symbols
        )
        # Auto-unwind de la poche de repli (ou du Bouclier en reprise haussière)
        # avant une entrée offensive si le cash libre ne suffit pas.
        can_unwind = self.risk.config.safe_haven_enabled or self.is_shield_sword
        if (
            not is_shield_asset
            and can_unwind
            and not self.risk.bear_market
            and not (news is not None and self.risk.news_vetoes_entry(news))
            and self.account.equity > 0.0
        ):
            if self.is_shield_sword:
                target_notional = self.account.equity * self.sword_target_weight
            else:
                stop_distance = atr * self.risk.config.atr_stop_multiple
                risk_budget = self.account.equity * self.risk.config.risk_per_trade_pct
                qty_by_risk = risk_budget / stop_distance if stop_distance > 0 else 0.0
                gross_rem = max(
                    0.0,
                    self.account.equity * self.risk.effective_gross_cap_pct()
                    - self.account.gross_exposure,
                )
                notional_cap = min(
                    self.account.equity * self.risk.effective_position_cap_pct(),
                    gross_rem,
                )
                target_notional = min(qty_by_risk * decision_price, notional_cap)
            needed = self.risk.compute_unwind_needed(
                self.account,
                target_notional=target_notional,
                shield_mode=self.is_shield_sword,
            )
            if needed > 0.0:
                extra = (self.shield_symbol,) if self.is_shield_sword else ()
                for unwind_dec in self.risk.evaluate_safe_haven_unwind(
                    self.account,
                    needed,
                    self.marks,
                    now=timestamp.to_pydatetime(),
                    extra_symbols=extra,
                ):
                    if unwind_dec.intent is None:
                        continue
                    unwind_price = self.marks.get(unwind_dec.intent.symbol, 0.0)
                    if unwind_price > 0.0:
                        self._execute_sell(unwind_dec, timestamp, unwind_price)
                self._recompute_equity()

        if self.is_shield_sword:
            decision = self.risk.evaluate_entry(
                symbol=symbol,
                price=decision_price,
                atr=atr,
                account=self.account,
                now=timestamp.to_pydatetime(),
                session_date=session_date,
                news=news,
                target_weight=(
                    self.sword_target_weight
                    if not is_shield_asset
                    else self.shield_allocation_pct
                ),
                atr_stop_multiple=self.sword_stop_atr_multiplier
                if not is_shield_asset
                else None,
                max_loss_pct=self.sword_max_loss_pct if not is_shield_asset else None,
                is_shield=is_shield_asset,
                shield_mode=True,
            )
        else:
            decision = self.risk.evaluate_entry(
                symbol=symbol,
                price=decision_price,
                atr=atr,
                account=self.account,
                now=timestamp.to_pydatetime(),
                session_date=session_date,
                news=news,
            )
        if not decision.approved or decision.intent is None:
            self.entry_rejections += 1
            return

        intent = decision.intent
        stop_price = intent.stop_price
        if stop_price is None and not is_shield_asset:
            raise BacktestError("entrée approuvée sans stop : invariant violé")

        # Exécution mutualisée avec le Bouclier et le cash sweep : mêmes frais,
        # même slippage, même contrôle de liquidités pour tous les achats.
        if not self._execute_buy(decision, timestamp, open_price):
            return

        # Un stop peut être touché dès la barre d'entrée : on le simule.
        if stop_price is not None and float(row["low"]) <= stop_price:
            self._exit_at(symbol, timestamp, stop_price, "stop_loss")

    def _exit_at(
        self,
        symbol: str,
        timestamp: pd.Timestamp,
        reference_price: float,
        reason: str,
    ) -> None:
        """Sortie au marché simulée, via une décision du moteur de risque."""
        position = self.account.positions.get(symbol)
        if position is None or position.qty <= 0:
            return
        if not math.isfinite(reference_price) or reference_price <= 0:
            raise BacktestError(
                f"prix de sortie invalide pour {symbol}: {reference_price!r}"
            )
        decision = self.risk.evaluate_exit(
            position=position,
            price=reference_price,
            now=timestamp.to_pydatetime(),
            reason=reason,
        )
        if not decision.approved or decision.intent is None:
            raise BacktestError(f"sortie refusée par le risque: {decision.reason}")
        self._execute_sell(decision, timestamp, reference_price)

    def _execute_buy(
        self,
        decision: RiskDecision,
        timestamp: pd.Timestamp,
        price: float,
    ) -> bool:
        """Exécute une décision d'achat approuvée (entrée, Bouclier, sweep).

        Args:
            decision: Décision approuvée portant l'``OrderIntent``.
            timestamp: Barre d'exécution.
            price: Prix de référence (l'ouverture ou la clôture de la barre).

        Returns:
            ``True`` si la position a été ouverte, ``False`` si les liquidités
            ne couvrent pas le notionnel plus les frais.
        """
        if decision.intent is None or not decision.approved:
            return False
        intent = decision.intent
        qty = intent.qty
        fill = price * (1.0 + self.config.slippage_pct)
        notional = qty * fill
        fee = notional * self.config.commission_pct
        cost = notional + fee
        if cost > self.account.cash + _EPSILON:
            # Le plafond de liquidités du risque ne tient pas compte des frais.
            self.cash_skips += 1
            return False

        self.account.cash -= cost
        self.account.buying_power = self.account.cash

        existing = self.account.positions.get(intent.symbol)
        if existing is not None:
            # Renforcement (réajustement du Bouclier, sweep) : on ajoute à la
            # ligne existante. Remplacer la position effacerait les titres déjà
            # détenus sans créditer la trésorerie — la même règle qu'en live,
            # où ``_apply_fill`` moyenne à l'entrée.
            new_qty = existing.qty + qty
            existing.avg_entry_price = (
                existing.avg_entry_price * existing.qty + fill * qty
            ) / new_qty
            existing.qty = new_qty
            existing.current_price = fill
            existing.highest_price = max(existing.highest_price, fill)
            if intent.stop_price is not None:
                existing.stop_price = intent.stop_price
                existing.initial_stop_price = intent.stop_price
            meta = self.open_trades.get(intent.symbol)
            if meta is not None:
                meta.qty = new_qty
                meta.entry_price = existing.avg_entry_price
                meta.entry_fee += fee
            return True

        self.account.positions[intent.symbol] = Position(
            symbol=intent.symbol,
            qty=qty,
            avg_entry_price=fill,
            current_price=fill,
            stop_price=intent.stop_price,
            initial_stop_price=intent.stop_price,
            highest_price=fill,
            opened_at=timestamp.to_pydatetime(),
        )
        self.open_trades[intent.symbol] = _OpenTrade(
            entry_time=timestamp,
            entry_price=fill,
            qty=qty,
            entry_fee=fee,
            bars_held=1,
        )
        return True

    def _execute_sell(
        self,
        decision: RiskDecision,
        timestamp: pd.Timestamp,
        reference_price: float,
    ) -> None:
        """Exécute une décision de vente approuvée, totale ou partielle.

        Une vente partielle (prise de profit, écrémage, complément de plancher)
        laisse la position ouverte et ne clôt qu'une fraction du trade : frais
        d'entrée et P&L sont répartis au prorata des titres vendus.
        """
        if decision.intent is None or not decision.approved:
            return
        intent = decision.intent
        symbol = intent.symbol
        position = self.account.positions.get(symbol)
        if position is None or position.qty <= 0:
            return
        if not math.isfinite(reference_price) or reference_price <= 0:
            raise BacktestError(
                f"prix de sortie invalide pour {symbol}: {reference_price!r}"
            )

        qty = min(intent.qty, position.qty)
        fill = reference_price * (1.0 - self.config.slippage_pct)
        proceeds = qty * fill
        exit_fee = proceeds * self.config.commission_pct
        self.account.cash += proceeds - exit_fee
        self.account.buying_power = self.account.cash

        meta = self.open_trades.get(symbol)
        if meta is None:
            raise BacktestError(f"métadonnées de trade absentes pour {symbol}")
        entry_fee_share = meta.entry_fee * (qty / meta.qty)
        entry_notional = meta.entry_price * qty
        pnl = (fill - meta.entry_price) * qty - entry_fee_share - exit_fee
        self.trades.append(
            Trade(
                symbol=symbol,
                qty=qty,
                entry_time=meta.entry_time,
                entry_price=meta.entry_price,
                exit_time=timestamp,
                exit_price=fill,
                fees=entry_fee_share + exit_fee,
                pnl=pnl,
                return_pct=0.0 if entry_notional <= 0 else pnl / entry_notional,
                exit_reason=intent.reason,
                bars_held=meta.bars_held,
            )
        )
        self.exit_count += 1

        if qty >= position.qty - _EPSILON:
            del self.account.positions[symbol]
            self.open_trades.pop(symbol, None)
        else:
            position.qty -= qty
            meta.qty -= qty
            meta.entry_fee -= entry_fee_share
            if intent.reason == "partial_take_profit":
                position.partial_tp_taken = True
                position.stop_price = max(
                    position.stop_price or 0.0, position.avg_entry_price
                )

    def _portfolio_actions(self, timestamp: pd.Timestamp, session_date: date) -> None:
        """Gestion de portefeuille de fin de barre, identique au cycle live.

        Ordre des appels : prises de profit et écrémage, reconstitution du
        plancher de cash, financement du Bouclier, puis cash sweep. C'est celui
        du cycle ``live`` ; seul le prix de référence diffère (clôture de barre).
        """
        now = timestamp.to_pydatetime()

        # 1. Prises de profit partielles et écrémage des lignes surpondérées.
        # Sur Bouclier+Épée, chaque ligne offensive ne pèse déjà que ~10 % :
        # couper un gagnant en deux à +20 % amputerait l'Épée sans recomplétion.
        for symbol in sorted(self.account.positions):
            position = self.account.positions.get(symbol)
            if position is None:
                continue
            price = self.marks.get(symbol, position.current_price)
            decision = (
                None
                if self.is_shield_sword
                else self.risk.evaluate_partial_take_profit(
                    position, price=price, now=now
                )
            )
            if decision is None:
                decision = self.risk.evaluate_overweight_trim(
                    position, price=price, account=self.account, now=now
                )
            if decision is not None:
                self._execute_sell(decision, timestamp, price)
        self._recompute_equity()

        # 2. Reconstitution du plancher de cash retirable.
        for decision in self.risk.evaluate_safe_haven_cash_floor_reconstitution(
            self.account, self.marks, now=now
        ):
            symbol = decision.intent.symbol if decision.intent is not None else ""
            price = self.marks.get(symbol, 0.0)
            if price > 0.0:
                self._execute_sell(decision, timestamp, price)

        # 3. Bouclier : financement du poids cible (pas de stop, pas de signal).
        # En marché baissier (SPY <= SMA200), le Bouclier absorbe tout le
        # capital disponible au-delà du micro-coussin (99,5 %).
        if self.is_shield_sword and self.shield_allocation_pct > 0.0:
            price = self.marks.get(self.shield_symbol, 0.0)
            if price > 0.0:
                full_defensive = self.risk.bear_market
                shield_weight = (
                    max(self.shield_allocation_pct, 0.995)
                    if full_defensive
                    else self.shield_allocation_pct
                )
                allocation = self.risk.evaluate_shield_allocation(
                    self.account,
                    symbol=self.shield_symbol,
                    price=price,
                    target_weight=shield_weight,
                    now=now,
                    allow_full_defensive=full_defensive,
                    shield_mode=True,
                )
                if allocation is not None:
                    self._execute_buy(allocation, timestamp, price)

        # 4. Cash sweep vers la poche de repli (désactivé sur Bouclier+Épée,
        # qui dispose déjà de son propre Bouclier sans risque).
        if not self.is_shield_sword:
            for decision in self.risk.evaluate_cash_sweep(
                self.account, self.marks, now=now, atrs=self.atrs
            ):
                if decision.intent is None:
                    continue
                price = self.marks.get(decision.intent.symbol, 0.0)
                if price > 0.0:
                    self._execute_buy(decision, timestamp, price)

        self._recompute_equity()

    def _recompute_equity(self) -> None:
        """Équity = liquidités + valeur de marché des positions."""
        self.account.equity = self.account.cash + sum(
            position.market_value for position in self.account.positions.values()
        )
        self.account.buying_power = self.account.cash


class BacktestRunner:
    """Exécute une stratégie sur un ou plusieurs symboles.

    Args:
        strategy: Stratégie d'analyse (même code qu'en live).
        config: Hypothèses d'exécution et de frais.
        risk_config: Profil de risque (dimensionnement, stops, breakers).
    """

    def __init__(
        self,
        strategy: Strategy,
        *,
        config: BacktestConfig | None = None,
        risk_config: RiskConfig | None = None,
    ) -> None:
        self._strategy = strategy
        self._config = config or BacktestConfig()
        self._risk_config = risk_config or RiskConfig()

    @property
    def config(self) -> BacktestConfig:
        """Hypothèses d'exécution effectives."""
        return self._config

    def run(
        self,
        data: Mapping[str, BarFrame],
        *,
        benchmark: BarFrame | None = None,
        start_date: datetime | date | str | None = None,
        news_hook: Callable[[str, pd.Timestamp], NewsSignal | None] | None = None,
        initial_positions: Mapping[str, Position] | None = None,
        initial_cash: float | None = None,
    ) -> BacktestResult:
        """Backteste ``data`` (un DataFrame OHLCV normalisé par symbole).

        Args:
            data: Barres par symbole à trader (peut inclure une période de
                warm-up antérieure à ``start_date``).
            benchmark: Barres du benchmark (SPY), jamais tradées : elles
                pilotent le régime de marché (SMA longue) qui desserre les
                plafonds d'exposition. Sans benchmark, le régime est
                systématiquement prudent.
            start_date: Début effectif de la simulation. Si spécifié, les
                barres antérieures servent de warm-up pour stabiliser la
                SMA(200) et les indicateurs sans déclencher d'ordres.
            news_hook: Note d'actualités par symbole et par barre, pour le
                chemin de sortie d'urgence. ``None`` (défaut) laisse ce chemin
                inactif — l'équivalent exact de ``NEWS_FILTER_ENABLED=false``
                en live, le backtest étant hors ligne par construction.

        Raises:
            BacktestError: données vides, index incohérents ou stratégie en
                erreur.
        """
        if not data:
            raise BacktestError("aucune donnée fournie au backtest")
        if hasattr(self._strategy, "set_start_date"):
            self._strategy.set_start_date(start_date)
        if hasattr(self._strategy, "set_benchmark") and benchmark is not None:
            self._strategy.set_benchmark(benchmark)
        if hasattr(self._strategy, "set_universe"):
            self._strategy.set_universe(data)
        symbols = sorted(data)
        is_shield_sword = getattr(self._strategy, "name", "") == "shield_sword"
        params = getattr(self._strategy, "params", None)
        shield_symbol = str(getattr(params, "shield_symbol", self._risk_config.shield_symbol))
        defensive_only: set[str] = set()
        if is_shield_sword and shield_symbol:
            defensive_only.add(shield_symbol)
        if self._risk_config.safe_haven_enabled:
            defensive_only.update(self._risk_config.safe_haven_symbols)

        prepared: dict[str, BarFrame] = {}
        for symbol in symbols:
            bars = data[symbol]
            if bars.empty:
                raise BacktestError(f"{symbol}: données vides")
            if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
                raise BacktestError(f"{symbol}: index UTC requis")
            if symbol in defensive_only:
                # Les actifs défensifs (Bouclier, poche de repli) ne reçoivent
                # pas de signaux offensifs BUY/SELL et peuvent démarrer en cours
                # de fenêtre (ex. SGOV créé en mai 2020 sur un backtest 2000+).
                enriched = bars.copy()
                try:
                    enriched["atr"] = compute_atr(enriched, length=14)
                except DataError:
                    enriched["atr"] = np.nan
                enriched["signal"] = pd.Series(
                    SignalType.HOLD, index=enriched.index, dtype=object
                )
            else:
                try:
                    enriched = self._strategy.generate_signals(bars, symbol=symbol)
                except (StrategyError, DataError) as exc:
                    raise BacktestError(f"{symbol}: {exc}") from exc
            prepared[symbol] = self._execution_frame(enriched)

        index = pd.DatetimeIndex(
            sorted(set().union(*(frame.index for frame in prepared.values())))
        )
        if len(index) < 2:
            raise BacktestError("au moins deux barres sont nécessaires")

        start_ts: pd.Timestamp | None = None
        if start_date is not None:
            start_ts = pd.Timestamp(start_date)
            if start_ts.tzinfo is None:
                start_ts = start_ts.tz_localize("UTC")
            else:
                start_ts = start_ts.tz_convert("UTC")

        sim_index = (
            pd.DatetimeIndex([ts for ts in index if ts >= start_ts])
            if start_ts is not None
            else index
        )
        if len(sim_index) < 2:
            sim_index = index

        risk = RiskEngine(self._risk_config)
        cloned_positions: dict[str, Position] = {}
        seeded_open_trades: dict[str, _OpenTrade] = {}
        seeded_marks: dict[str, float] = {}
        if initial_positions:
            for sym, pos in initial_positions.items():
                if pos.qty <= 0 or sym not in prepared:
                    continue
                cloned = Position(
                    symbol=pos.symbol,
                    qty=pos.qty,
                    avg_entry_price=pos.avg_entry_price,
                    current_price=pos.current_price,
                    stop_price=pos.stop_price,
                    initial_stop_price=pos.initial_stop_price,
                    highest_price=pos.highest_price,
                    opened_at=pos.opened_at,
                    partial_tp_taken=pos.partial_tp_taken,
                )
                cloned_positions[sym] = cloned
                seeded_open_trades[sym] = _OpenTrade(
                    entry_time=sim_index[0],
                    entry_price=cloned.avg_entry_price,
                    qty=cloned.qty,
                    entry_fee=0.0,
                    bars_held=1,
                )
                seeded_marks[sym] = cloned.current_price

        positions_value = sum(p.market_value for p in cloned_positions.values())
        if initial_cash is not None:
            start_cash = max(0.0, float(initial_cash))
            start_equity = start_cash + positions_value
        else:
            start_cash = max(0.0, self._config.initial_equity - positions_value)
            start_equity = start_cash + positions_value

        # Les poids et le Bouclier viennent de la stratégie (donc du .env via
        # build_strategy) : le backtest ne recode pas les défauts.
        sword_top_n = max(1, int(getattr(params, "sword_top_n", 3)))
        base_shield_pct = float(getattr(params, "shield_allocation_pct", 0.70))
        base_sword_pct = float(getattr(params, "sword_allocation_pct", 0.30))
        simulation = _Simulation(
            config=self._config,
            risk=risk,
            account=AccountState(
                equity=start_equity,
                cash=start_cash,
                buying_power=start_cash,
                positions=cloned_positions,
            ),
            open_trades=seeded_open_trades,
            marks=seeded_marks,
            is_shield_sword=is_shield_sword,
            shield_dynamic_allocation=bool(getattr(params, "dynamic_allocation", False)),
            shield_symbol=shield_symbol,
            shield_allocation_pct=base_shield_pct,
            sword_target_weight=base_sword_pct / sword_top_n,
            sword_top_n=sword_top_n,
            sword_stop_atr_multiplier=float(
                getattr(params, "sword_stop_atr_multiplier", 5.0)
            ),
            sword_max_loss_pct=float(getattr(params, "sword_max_loss_pct", 0.12)),
            cash_yield_pct=self._config.cash_yield_pct,
            news_hook=news_hook,
        )

        # Allocation dynamique Bouclier/Épée par séance (décalée de execution_delay_bars
        # pour garantir l'absence totale de lookahead, identique au live).
        shield_alloc_by_date: dict[pd.Timestamp, tuple[float, float, str]] = {}
        if (
            is_shield_sword
            and hasattr(self._strategy, "allocation_schedule")
            and benchmark is not None
            and not benchmark.empty
        ):
            sched = self._strategy.allocation_schedule(benchmark)
            if not sched.empty:
                shifted_sh = sched["shield_pct"].shift(self._config.execution_delay_bars)
                shifted_sw = sched["sword_pct"].shift(self._config.execution_delay_bars)
                shifted_rg = sched["regime"].shift(self._config.execution_delay_bars)
                for ts in sched.index:
                    sh_val = shifted_sh.get(ts)
                    sw_val = shifted_sw.get(ts)
                    rg_val = shifted_rg.get(ts)
                    if pd.notna(sh_val) and pd.notna(sw_val) and isinstance(rg_val, str):
                        shield_alloc_by_date[ts] = (float(sh_val), float(sw_val), rg_val)

        # Régime de marché par séance : benchmark au-dessus de sa SMA longue.
        # La valeur utilisée à la barre t est celle de la barre de signal
        # (t - execution_delay_bars), comme pour les signaux eux-mêmes.
        regime_by_date: dict[pd.Timestamp, tuple[bool, bool]] = {}
        if benchmark is not None and not benchmark.empty and "close" in benchmark.columns:
            sma_period = self._risk_config.regime_sma_period
            if len(benchmark) >= sma_period:
                raw_bull = trend_regime(benchmark, sma_length=sma_period)
                sma_ready = benchmark["close"].astype(float).rolling(sma_period).mean().notna()
                bull = raw_bull.shift(self._config.execution_delay_bars)
                bear = ((~raw_bull) & sma_ready).shift(self._config.execution_delay_bars)
                for ts in benchmark.index:
                    regime_by_date[ts] = (
                        bool(bull.get(ts, False)),
                        bool(bear.get(ts, False)),
                    )

        # Score de classement par symbole (z-score de momentum, même mesure que
        # le live) : à chaque barre d'exécution, le budget va d'abord au plus
        # vigoureux.
        scores_by_symbol: dict[str, pd.Series] = {}
        for symbol in symbols:
            z_fast, z_slow = momentum_zscores(data[symbol]["close"])
            scores_by_symbol[symbol] = (z_fast + z_slow).shift(
                self._config.execution_delay_bars
            )

        for timestamp in sim_index:
            bull_market, bear_market = regime_by_date.get(timestamp, (False, False))
            risk.set_market_regime(bull_market=bull_market, bear_market=bear_market)
            if is_shield_sword and timestamp in shield_alloc_by_date:
                dyn_sh, dyn_sw, dyn_rg = shield_alloc_by_date[timestamp]
                simulation.shield_allocation_pct = dyn_sh
                simulation.sword_target_weight = dyn_sw / simulation.sword_top_n
                simulation.shield_regime = dyn_rg
            scores = {
                symbol: float(scores_by_symbol[symbol].get(timestamp, float("nan")))
                for symbol in symbols
                if timestamp in prepared[symbol].index
            }
            ranked_symbols = risk.rank_candidates(scores)
            # Phase 1 : toutes les sorties (SELL, stops, panique news) passent
            # avant les entrées, exactement comme en live : le cash et les
            # emplacements libérés financent directement la rotation du jour
            # sans vendre/racheter inutilement le Bouclier SGOV.
            exited_this_bar: set[str] = set()
            for symbol in sorted(list(simulation.account.positions)):
                frame = prepared.get(symbol)
                if frame is None or timestamp not in frame.index:
                    continue
                row = frame.loc[timestamp]
                signal_prev = row["signal_prev"]
                if not isinstance(signal_prev, SignalType):
                    signal_prev = SignalType.HOLD
                if simulation.process_exits(symbol, timestamp, row, signal_prev):
                    exited_this_bar.add(symbol)
            # Phase 2 : entrées classées par momentum décroissant, trailing et MTM.
            for symbol in ranked_symbols:
                frame = prepared[symbol]
                if timestamp not in frame.index:
                    continue
                row = frame.loc[timestamp]
                signal_prev = row["signal_prev"]
                if not isinstance(signal_prev, SignalType):
                    signal_prev = SignalType.HOLD
                atr_prev = float(row["atr_prev"])
                simulation.process_entry_and_mark(
                    symbol,
                    timestamp,
                    row,
                    signal_prev,
                    atr_prev,
                    exited_this_bar=symbol in exited_this_bar,
                )
            simulation.close_bar(timestamp)

        curve = pd.DataFrame(simulation.equity_rows).set_index("timestamp")
        curve.index = pd.DatetimeIndex(curve.index)
        curve = curve.astype(
            {
                "equity": float,
                "cash": float,
                "gross_exposure": float,
                "positions": int,
                "drawdown_pct": float,
                "halted": bool,
            }
        )

        metrics = self._metrics(
            curve=curve,
            trades=simulation.trades,
            prepared=prepared,
            simulation=simulation,
            benchmark=benchmark,
            initial_equity=start_equity,
        )
        return BacktestResult(
            equity_curve=curve,
            trades=tuple(sorted(simulation.trades, key=lambda t: (t.exit_time, t.symbol))),
            metrics=metrics,
            halts=tuple(simulation.halts),
            initial_equity=start_equity,
            symbols=tuple(symbols),
            strategy_name=self._strategy.name,
            final_positions={
                symbol: position.qty
                for symbol, position in simulation.account.positions.items()
            },
        )

    def _execution_frame(self, enriched: BarFrame) -> BarFrame:
        """Ajoute les colonnes exécutables décalées (signal et ATR de t-1)."""
        frame = enriched.copy()
        delay = self._config.execution_delay_bars
        shifted_signal = frame["signal"].shift(delay)
        frame["signal_prev"] = shifted_signal.where(shifted_signal.notna(), SignalType.HOLD)
        frame["atr_prev"] = frame["atr"].shift(delay)
        return frame

    def _metrics(
        self,
        *,
        curve: pd.DataFrame,
        trades: list[Trade],
        prepared: Mapping[str, BarFrame],
        simulation: _Simulation,
        benchmark: BarFrame | None = None,
        initial_equity: float | None = None,
    ) -> dict[str, float | int | None]:
        """Calcule les métriques de performance et de risque.

        Args:
            curve: Courbe d'équity du backtest.
            trades: Allers-retours clôturés.
            prepared: Barres enrichies par symbole tradé.
            simulation: État interne de la simulation.
            benchmark: Barres du benchmark (SPY), pour la référence de marché.
            initial_equity: Capital de départ effectif (par défaut ``config.initial_equity``).
        """
        equity = curve["equity"].astype(float)
        initial = self._config.initial_equity if initial_equity is None else initial_equity
        final = float(equity.iloc[-1])
        total_return = final / initial - 1.0 if initial > 0 else None

        timestamps = curve.index
        days = max((timestamps[-1] - timestamps[0]).total_seconds() / 86_400.0, 0.0)
        years = days / 365.25
        if years > 0 and final > 0 and initial > 0:
            cagr = (final / initial) ** (1.0 / years) - 1.0
        else:
            cagr = None

        returns = equity.pct_change().dropna()
        periods = self._config.annualization_factor
        risk_free_per_period = self._config.risk_free_rate / periods
        sharpe: float | None = None
        sortino: float | None = None
        if len(returns) >= 2:
            excess = returns - risk_free_per_period
            std = float(excess.std(ddof=1))
            if std > 0 and math.isfinite(std):
                sharpe = float(excess.mean() / std * math.sqrt(periods))
            downside = excess[excess < 0.0]
            if len(downside) >= 2:
                downside_std = float(downside.std(ddof=1))
                if downside_std > 0 and math.isfinite(downside_std):
                    sortino = float(excess.mean() / downside_std * math.sqrt(periods))

        running_max = equity.cummax()
        drawdown = equity / running_max - 1.0
        max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0
        calmar: float | None = None
        if cagr is not None and max_drawdown < 0:
            calmar = cagr / abs(max_drawdown)

        wins = [trade for trade in trades if trade.pnl > 0]
        losses = [trade for trade in trades if trade.pnl < 0]
        gross_profit = sum(trade.pnl for trade in wins)
        gross_loss = -sum(trade.pnl for trade in losses)
        profit_factor: float | None = None
        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = None  # aucun perdant : ratio non défini, pas infini

        total_fees = sum(trade.fees for trade in trades)
        expectancy = sum(trade.pnl for trade in trades) / len(trades) if trades else None
        avg_bars = (
            sum(trade.bars_held for trade in trades) / len(trades) if trades else None
        )

        # Panier équipondéré et référence de marché : mesurés STRICTEMENT sur
        # la fenêtre simulée (curve.index[0]..fin), jamais sur le warm-up.
        sim_start = curve.index[0]
        basket_returns = []
        for frame in prepared.values():
            sliced = frame.loc[frame.index >= sim_start]
            if len(sliced) > 1:
                basket_returns.append(
                    float(sliced["close"].iloc[-1] / sliced["close"].iloc[0] - 1.0)
                )
        basket_buy_hold = (
            sum(basket_returns) / len(basket_returns) if basket_returns else None
        )
        # Référence : performance de l'indice (SPY) sur la même fenêtre. C'est
        # la seule comparaison qui dise si la stratégie a battu le marché.
        bench_slice = (
            benchmark.loc[benchmark.index >= sim_start]
            if benchmark is not None
            else None
        )
        benchmark_buy_hold = _buy_and_hold(bench_slice)

        return {
            "initial_equity": initial,
            "final_equity": final,
            "total_return": total_return,
            "cagr": cagr,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_drawdown": max_drawdown,
            "calmar": calmar,
            "trades": len(trades),
            "win_rate": (len(wins) / len(trades)) if trades else None,
            "profit_factor": profit_factor,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "expectancy": expectancy,
            "avg_bars_held": avg_bars,
            "total_fees": total_fees,
            "exposure_pct": float((curve["gross_exposure"] > 0).mean()),
            "halt_events": len(simulation.halts),
            "entry_candidates": simulation.entry_candidates,
            "entry_rejections": simulation.entry_rejections,
            "cash_skips": simulation.cash_skips,
            "open_positions_at_end": len(simulation.account.positions),
            "benchmark_buy_hold": benchmark_buy_hold,
            "basket_buy_hold": basket_buy_hold,
        }


def _buy_and_hold(frame: BarFrame | None) -> float | None:
    """Performance « acheter puis ne plus toucher » sur une fenêtre de barres.

    Args:
        frame: Barres OHLCV du benchmark, ou ``None``.

    Returns:
        Le rendement total sur la fenêtre couverte par les barres, ou ``None``
        si la fenêtre est trop courte pour être exploitable.
    """
    if frame is None or len(frame) < 2:
        return None
    first = float(frame["close"].iloc[0])
    if not math.isfinite(first) or first <= 0:
        return None
    return float(frame["close"].iloc[-1] / first - 1.0)


def _session_date(timestamp: pd.Timestamp, market_timezone: str) -> date:
    """Date de séance d'une barre (gère les labels journaliers à minuit UTC)."""
    if timestamp.hour == 0 and timestamp.minute == 0 and timestamp.second == 0:
        return date(timestamp.year, timestamp.month, timestamp.day)
    local = timestamp.tz_convert(ZoneInfo(market_timezone))
    return date(local.year, local.month, local.day)


def _json_number(value: object) -> float | int | bool | None:
    """Convertit un scalaire numpy/pandas en type JSON, ``NaN``/``inf`` -> None."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


__all__ = ["BacktestError", "BacktestResult", "BacktestRunner", "Trade"]
