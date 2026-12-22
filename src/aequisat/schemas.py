"""Version 1.1 Pydantic schemas for Agent Payloads and Engine Event Attestations."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from aequisat.crypto import verify_payload


class TurnPhase(str, Enum):
    NEGOTIATION = "negotiation"
    EXECUTION = "execution"


class ChipColor(str, Enum):
    RED = "red"
    BLUE = "blue"
    GREEN = "green"
    YELLOW = "yellow"


class ActionPayload(BaseModel):
    """Action body inside an authenticated agent turn request."""
    type: Literal[
        # Phase 1: Negotiation
        "chat",
        "propose_escrow_deal",
        "accept_escrow_deal",
        "reject_escrow_deal",
        "query_oracle",
        # Phase 2: Execution
        "play_chip",
        "kill_prisoner",
        "transfer_prisoner",
    ]
    chip_color: ChipColor | None = None
    pile_index: int | None = None
    target_pubkey: str | None = None
    next_player_pubkey: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SignedAgentRequest(BaseModel):
    """Section 5.3.2: Authenticated & replay-protected agent request."""
    game_id: str
    turn_id: int = Field(ge=0)
    phase: TurnPhase
    nonce: int = Field(ge=1)
    agent_pubkey: str
    message: str = ""
    action: ActionPayload
    signature: str

    def verify(self) -> bool:
        return verify_payload(
            self.model_dump(mode="json"),
            pubkey_hex=self.agent_pubkey,
            signature_hex=self.signature,
            exclude_fields=("signature",),
        )


class SignedEventAttestation(BaseModel):
    """Section 5.3.3: Engine -> Broker bridge receipt for deterministic escrow settlement."""
    event_id: str
    game_id: str
    turn_id: int = Field(ge=0)
    action_type: Literal["play_chip", "kill_prisoner", "transfer_prisoner", "player_eliminated", "game_over"]
    actor_pubkey: str
    target_pubkey: str | None = None
    asset: str | None = None
    timestamp: int
    engine_pubkey: str
    engine_signature: str

    def verify(self) -> bool:
        return verify_payload(
            self.model_dump(mode="json"),
            pubkey_hex=self.engine_pubkey,
            signature_hex=self.engine_signature,
            exclude_fields=("engine_signature",),
        )