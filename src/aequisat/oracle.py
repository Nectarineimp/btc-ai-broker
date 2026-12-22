"""Paid 5th Specialist Agent: Strategy Oracle (Version 1.1, Section 5.4)."""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel

from aequisat.broker import BrokerNode
from aequisat.crypto import sha256_hex
from aequisat.engine import SoLongSuckerEngine
from aequisat.ledger import HoldInvoiceLedger, SettlementReceipt
from aequisat.schemas import ActionPayload, ChipColor
from aequisat.wallet import AgentCard, AgentWallet


class OracleAdvice(BaseModel):
    recommended_action: ActionPayload
    rationale: str
    estimated_ev_sats: float
    invoice_id: str
    settlement: SettlementReceipt


class StrategyOracle:
    """Commercial specialist agent selling So Long Sucker move evaluations for 1 sat."""

    SKILL_NAME = "sls_game_tree_solver"

    def __init__(
        self,
        ledger: HoldInvoiceLedger,
        broker: BrokerNode,
        wallet: AgentWallet | None = None,
        rate_sats: int = 1,
        endpoint: str = "local://strategy-oracle",
    ) -> None:
        self.ledger = ledger
        self.broker = broker
        self.wallet = wallet or AgentWallet(max_sats_per_task=5, max_sats_per_turn=20)
        self.rate_sats = rate_sats
        self.endpoint = endpoint
        self.queries_served: int = 0

        self.card: AgentCard = self.wallet.sign_agent_card(
            name="StrategyOracle-v1",
            skills=[self.SKILL_NAME],
            endpoint=self.endpoint,
            base_rate_sats=self.rate_sats,
        )
        self.broker.register_agent(self.card)

    @property
    def pubkey_hex(self) -> str:
        return self.wallet.pubkey_hex

    def request_advice(
        self,
        buyer_wallet: AgentWallet,
        engine: SoLongSuckerEngine,
    ) -> OracleAdvice:
        """Atomic 1-sat Hold-Invoice query: create -> buyer locks -> compute -> settle."""
        preimage = os.urandom(32).hex()
        payment_hash = sha256_hex(bytes.fromhex(preimage))

        invoice_id = self.ledger.create_hold_invoice(
            payee_pubkey=self.pubkey_hex,
            payment_hash=payment_hash,
            amount_sats=self.rate_sats,
            expiry_block_or_turn=engine.turn_id + 1,
        )

        # Buyer wallet enforces its own spending caps before signing lock_funds
        lock_sig = buyer_wallet.authorize_lock_funds(
            invoice_id=invoice_id,
            amount_sats=self.rate_sats,
            game_id=engine.game_id,
            turn_id=engine.turn_id,
        )
        self.ledger.lock_funds(
            invoice_id=invoice_id,
            payer_pubkey=buyer_wallet.pubkey_hex,
            payer_signature=lock_sig,
            current_turn=engine.turn_id,
        )

        # Compute optimal move and reveal preimage to settle
        action, rationale, ev = self._evaluate_best_move(engine, buyer_wallet.pubkey_hex)
        settlement = self.ledger.settle(invoice_id, preimage)
        self.queries_served += 1

        return OracleAdvice(
            recommended_action=action,
            rationale=rationale,
            estimated_ev_sats=ev,
            invoice_id=invoice_id,
            settlement=settlement,
        )

    def _evaluate_best_move(
        self,
        engine: SoLongSuckerEngine,
        player_pubkey: str,
    ) -> tuple[ActionPayload, str, float]:
        """Fast heuristic lookahead tailored to 56-sat split-pot So Long Sucker."""
        player = engine.players[player_pubkey]
        hand = list(player.hand)
        alive_opponents = [pk for pk in engine.alive_pubkeys() if pk != player_pubkey]

        # 1. Highest priority: capture a pile with our own color on top (1 sat + prisoners + keep turn)
        if player.color in hand:
            for idx, pile in enumerate(engine.piles):
                if pile and pile[-1] == player.color:
                    return (
                        ActionPayload(type="play_chip", chip_color=player.color, pile_index=idx),
                        f"Capture pile {idx} with own color ({player.color.value}) for 1 sat + stack.",
                        float(len(pile) + 2),
                    )

        # 2. Second priority: clear a large pile topped by an eliminated player's color
        for idx, pile in enumerate(engine.piles):
            if pile:
                top_color = pile[-1]
                owner_pk = engine.color_to_pubkey[top_color]
                if not engine.players[owner_pk].alive and top_color in hand:
                    return (
                        ActionPayload(type="play_chip", chip_color=top_color, pile_index=idx),
                        f"Clear eliminated color pile {idx} for {len(pile) + 1} immediate sats.",
                        float(len(pile) + 1),
                    )

        # 3. Third priority: if low on own chips and holding a prisoner, kill a prisoner for guaranteed liquidity
        prisoners = [c for c in hand if c != player.color]
        if prisoners and hand.count(player.color) <= 2:
            victim = prisoners[0]
            return (
                ActionPayload(type="kill_prisoner", chip_color=victim),
                f"Liquidate {victim.value} prisoner for 1 guaranteed sat while conserving own chips.",
                1.5,
            )

        # 4. Default: play a chip onto a new or safe pile and pass turn to the weakest opponent
        chosen_color = prisoners[0] if prisoners else hand[0]
        weakest_opp = min(alive_opponents, key=lambda pk: len(engine.players[pk].hand)) if alive_opponents else None

        # Find a pile whose top color differs from chosen_color so we don't hand away a capture
        safe_pile: int | None = None
        for idx, pile in enumerate(engine.piles):
            if pile and pile[-1] != chosen_color:
                safe_pile = idx
                break

        return (
            ActionPayload(
                type="play_chip",
                chip_color=chosen_color,
                pile_index=safe_pile,
                next_player_pubkey=weakest_opp,
            ),
            f"Play {chosen_color.value} safely and pressure weakest opponent.",
            1.0,
        )