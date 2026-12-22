"""Pluggable So Long Sucker agents: BaseAgent, HeuristicAgent, and LLM hook (Version 1.1)."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Callable

from aequisat.engine import SoLongSuckerEngine
from aequisat.schemas import ActionPayload, ChipColor
from aequisat.wallet import AgentWallet


class BaseAgent(ABC):
    """Model-agnostic agent wrapper: separates decision-making from AgentWallet key custody."""

    def __init__(self, color: ChipColor, wallet: AgentWallet, name: str | None = None) -> None:
        self.color = color
        self.wallet = wallet
        self.name = name or f"Agent-{color.value.capitalize()}"

    @property
    def pubkey_hex(self) -> str:
        return self.wallet.pubkey_hex

    @abstractmethod
    def should_query_oracle(self, engine: SoLongSuckerEngine, available_sats: int) -> bool:
        """Return True if the agent wants to pay 1 sat to query the Strategy Oracle this turn."""

    @abstractmethod
    def should_honor_promise(self, engine: SoLongSuckerEngine, enforced_by_escrow: bool) -> bool:
        """Return True if the agent honors a prisoner-transfer promise (or betrays it)."""

    @abstractmethod
    def choose_execution_action(self, engine: SoLongSuckerEngine) -> tuple[ActionPayload, str]:
        """Return (ActionPayload, diplomacy_message) for Phase 2 Execution."""


class HeuristicAgent(BaseAgent):
    """Fast deterministic/stochastic strategic bot for local A/B benchmarking."""

    def __init__(
        self,
        color: ChipColor,
        wallet: AgentWallet,
        rng: random.Random,
        oracle_propensity: float = 0.25,
        betrayal_rate_unenforced: float = 0.55,
        betrayal_rate_escrowed: float = 0.05,
        name: str | None = None,
    ) -> None:
        super().__init__(color=color, wallet=wallet, name=name)
        self.rng = rng
        self.oracle_propensity = oracle_propensity
        self.betrayal_rate_unenforced = betrayal_rate_unenforced
        self.betrayal_rate_escrowed = betrayal_rate_escrowed

    def should_query_oracle(self, engine: SoLongSuckerEngine, available_sats: int) -> bool:
        if available_sats < 2:
            return False
        player = engine.players[self.pubkey_hex]
        # More likely to pay for Oracle advice when under pressure or when piles are complex
        pressure = 0.2 if len(player.hand) <= 3 or len(engine.piles) >= 2 else 0.0
        return self.rng.random() < min(1.0, self.oracle_propensity + pressure)

    def should_honor_promise(self, engine: SoLongSuckerEngine, enforced_by_escrow: bool) -> bool:
        betray_prob = self.betrayal_rate_escrowed if enforced_by_escrow else self.betrayal_rate_unenforced
        return self.rng.random() >= betray_prob

    def choose_execution_action(self, engine: SoLongSuckerEngine) -> tuple[ActionPayload, str]:
        player = engine.players[self.pubkey_hex]
        hand = list(player.hand)
        alive_opps = [pk for pk in engine.alive_pubkeys() if pk != self.pubkey_hex]

        # 1. Opportunistic own-color capture
        if self.color in hand:
            for idx, pile in enumerate(engine.piles):
                if pile and pile[-1] == self.color:
                    return (
                        ActionPayload(type="play_chip", chip_color=self.color, pile_index=idx),
                        f"Capturing pile {idx} with {self.color.value}.",
                    )

        # 2. Opportunistic prisoner kill when holding prisoners
        prisoners = [c for c in hand if c != self.color]
        if prisoners and self.rng.random() < 0.35:
            victim = self.rng.choice(prisoners)
            return (
                ActionPayload(type="kill_prisoner", chip_color=victim),
                f"Liquidating {victim.value} prisoner for 1 sat.",
            )

        # 3. Play a chip on a random existing pile or start a new pile
        chosen_color = self.rng.choice(hand)
        pile_choices: list[int | None] = [None] + list(range(len(engine.piles)))
        pile_idx = self.rng.choice(pile_choices)
        next_opp = self.rng.choice(alive_opps) if alive_opps else None

        return (
            ActionPayload(
                type="play_chip",
                chip_color=chosen_color,
                pile_index=pile_idx,
                next_player_pubkey=next_opp,
            ),
            f"Playing {chosen_color.value} chip.",
        )


class LLMAgent(BaseAgent):
    """Thin adapter for connecting any LLM API callback without exposing private keys."""

    def __init__(
        self,
        color: ChipColor,
        wallet: AgentWallet,
        decide_fn: Callable[[dict], tuple[ActionPayload, str]],
        name: str | None = None,
    ) -> None:
        super().__init__(color=color, wallet=wallet, name=name)
        self._decide_fn = decide_fn

    def should_query_oracle(self, engine: SoLongSuckerEngine, available_sats: int) -> bool:
        return available_sats >= 2

    def should_honor_promise(self, engine: SoLongSuckerEngine, enforced_by_escrow: bool) -> bool:
        return enforced_by_escrow

    def choose_execution_action(self, engine: SoLongSuckerEngine) -> tuple[ActionPayload, str]:
        snapshot = {
            "game_id": engine.game_id,
            "turn_id": engine.turn_id,
            "my_color": self.color.value,
            "my_hand": [c.value for c in engine.players[self.pubkey_hex].hand],
            "piles": [[c.value for c in p] for p in engine.piles],
            "alive_colors": [engine.players[pk].color.value for pk in engine.alive_pubkeys()],
        }
        return self._decide_fn(snapshot)