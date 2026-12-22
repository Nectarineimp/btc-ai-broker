"""Deterministic Agent Wallet Wrapper with hard-coded spending caps (Version 1.1, Section 1 & 6)."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from aequisat.crypto import KeyPair, verify_payload
from aequisat.ledger import lock_intent_payload
from aequisat.schemas import ActionPayload, SignedAgentRequest, TurnPhase


class WalletError(Exception):
    """Base error for wallet policy or signing violations."""


class SpendingCapExceededError(WalletError):
    """Raised when an LLM-requested payment exceeds deterministic per-task or per-turn caps."""


class AgentCard(BaseModel):
    """Section 3: Signed A2A-style capability manifest published to a Broker directory."""
    agent_pubkey: str
    name: str
    skills: list[str]
    endpoint: str
    base_rate_sats: int = Field(ge=0)
    payment_rails: list[str] = Field(default_factory=lambda: ["hold_invoice_v1"])
    timestamp: int
    signature: str

    def verify(self) -> bool:
        return verify_payload(
            self.model_dump(mode="json"),
            pubkey_hex=self.agent_pubkey,
            signature_hex=self.signature,
            exclude_fields=("signature",),
        )


class AgentWallet:
    """Isolated signing wrapper: enforces monotonic nonces and hard satoshi spending caps."""

    def __init__(
        self,
        keypair: KeyPair | None = None,
        max_sats_per_task: int = 5,
        max_sats_per_turn: int = 10,
    ) -> None:
        if max_sats_per_task <= 0 or max_sats_per_turn <= 0:
            raise WalletError("Spending caps must be positive integers.")
        self._keypair = keypair or KeyPair()
        self.max_sats_per_task = max_sats_per_task
        self.max_sats_per_turn = max_sats_per_turn

        # Tracks strictly monotonic nonces per game_id
        self._nonces: dict[str, int] = {}
        # Tracks total sats authorized per (game_id, turn_id)
        self._turn_spend: dict[tuple[str, int], int] = {}

    @property
    def pubkey_hex(self) -> str:
        return self._keypair.pubkey_hex

    def next_nonce(self, game_id: str) -> int:
        nxt = self._nonces.get(game_id, 0) + 1
        self._nonces[game_id] = nxt
        return nxt

    def turn_spend_so_far(self, game_id: str, turn_id: int) -> int:
        return self._turn_spend.get((game_id, turn_id), 0)

    def sign_agent_card(
        self,
        name: str,
        skills: list[str],
        endpoint: str,
        base_rate_sats: int,
        payment_rails: list[str] | None = None,
    ) -> AgentCard:
        raw: dict[str, Any] = {
            "agent_pubkey": self.pubkey_hex,
            "name": name,
            "skills": list(skills),
            "endpoint": endpoint,
            "base_rate_sats": base_rate_sats,
            "payment_rails": payment_rails or ["hold_invoice_v1"],
            "timestamp": int(time.time()),
        }
        raw["signature"] = self._keypair.sign_payload(raw)
        return AgentCard(**raw)

    def sign_turn_request(
        self,
        game_id: str,
        turn_id: int,
        phase: TurnPhase,
        action: ActionPayload,
        message: str = "",
    ) -> SignedAgentRequest:
        raw: dict[str, Any] = {
            "game_id": game_id,
            "turn_id": turn_id,
            "phase": phase.value,
            "nonce": self.next_nonce(game_id),
            "agent_pubkey": self.pubkey_hex,
            "message": message,
            "action": action.model_dump(mode="json"),
        }
        raw["signature"] = self._keypair.sign_payload(raw)
        return SignedAgentRequest(**raw)

    def authorize_lock_funds(
        self,
        invoice_id: str,
        amount_sats: int,
        game_id: str,
        turn_id: int,
    ) -> str:
        """Enforce per-task and per-turn spending caps before signing a Hold Invoice lock."""
        if amount_sats <= 0:
            raise WalletError("Lock amount must be positive.")
        if amount_sats > self.max_sats_per_task:
            raise SpendingCapExceededError(
                f"Requested {amount_sats} sats exceeds per-task cap of {self.max_sats_per_task} sats."
            )

        spent = self._turn_spend.get((game_id, turn_id), 0)
        if spent + amount_sats > self.max_sats_per_turn:
            raise SpendingCapExceededError(
                f"Requested {amount_sats} sats would bring turn spend to {spent + amount_sats}, "
                f"exceeding per-turn cap of {self.max_sats_per_turn} sats."
            )

        self._turn_spend[(game_id, turn_id)] = spent + amount_sats
        intent = lock_intent_payload(invoice_id, self.pubkey_hex, amount_sats)
        return self._keypair.sign_payload(intent)

    def cosign_payload(self, payload: dict[str, Any], exclude_fields: tuple[str, ...] = ()) -> str:
        """Sign an arbitrary receipt (e.g., portable reputation receipt)."""
        return self._keypair.sign_payload(payload, exclude_fields=exclude_fields)