"""Non-custodial Broker Node: Agent Directory, Escrow Coordination & Portable Reputation (Version 1.1, Section 4)."""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from aequisat.crypto import KeyPair, canonical_bytes, sha256_hex, verify_payload
from aequisat.ledger import HoldInvoiceLedger, RefundReceipt, SettlementReceipt
from aequisat.schemas import SignedEventAttestation
from aequisat.wallet import AgentCard


class BrokerError(Exception):
    """Base error for Broker Node validation or escrow failures."""


class EscrowStatus(str, Enum):
    OPEN = "OPEN"
    LOCKED = "LOCKED"
    SETTLED = "SETTLED"
    CANCELLED = "CANCELLED"


class EscrowCondition(BaseModel):
    """Deterministic board-event condition that must be attested by the Game Engine."""
    game_id: str
    action_type: str
    actor_pubkey: str
    target_pubkey: str | None = None
    asset: str | None = None

    def matches(self, att: SignedEventAttestation) -> bool:
        if att.game_id != self.game_id:
            return False
        if att.action_type != self.action_type:
            return False
        if att.actor_pubkey != self.actor_pubkey:
            return False
        if self.target_pubkey is not None and att.target_pubkey != self.target_pubkey:
            return False
        if self.asset is not None and att.asset != self.asset:
            return False
        return True


class EscrowDeal(BaseModel):
    deal_id: str
    invoice_id: str
    payer_pubkey: str
    payee_pubkey: str
    amount_sats: int = Field(gt=0)
    fee_sats: int = Field(ge=0)
    condition: EscrowCondition
    expiry_turn: int = Field(ge=0)
    status: EscrowStatus
    created_at: int


class ReputationReceipt(BaseModel):
    """Section 4.1: Portable cryptographic receipt co-signed by Broker and counterparties."""
    receipt_id: str
    deal_id: str
    payer_pubkey: str
    payee_pubkey: str
    amount_sats: int
    outcome: str  # "settled" | "cancelled"
    timestamp: int
    broker_pubkey: str
    broker_signature: str
    payer_signature: str | None = None
    payee_signature: str | None = None

    def verify_broker(self) -> bool:
        return verify_payload(
            self.model_dump(mode="json"),
            pubkey_hex=self.broker_pubkey,
            signature_hex=self.broker_signature,
            exclude_fields=("broker_signature", "payer_signature", "payee_signature"),
        )

    def verify_counterparties(self) -> bool:
        if not self.payer_signature or not self.payee_signature:
            return False
        data = self.model_dump(mode="json")
        excluded = ("payer_signature", "payee_signature")
        payer_ok = verify_payload(data, self.payer_pubkey, self.payer_signature, exclude_fields=excluded)
        payee_ok = verify_payload(data, self.payee_pubkey, self.payee_signature, exclude_fields=excluded)
        return payer_ok and payee_ok


class BrokerNode:
    """Competitive, non-custodial Broker Node coordinating directory, escrow, and reputation."""

    def __init__(
        self,
        ledger: HoldInvoiceLedger,
        trusted_engine_pubkey: str,
        broker_keypair: KeyPair | None = None,
        flat_fee_sats: int = 1,
    ) -> None:
        self.ledger = ledger
        self.trusted_engine_pubkey = trusted_engine_pubkey
        self.keypair = broker_keypair or KeyPair()
        self.flat_fee_sats = flat_fee_sats

        self._directory: dict[str, AgentCard] = {}
        self._deals: dict[str, EscrowDeal] = {}
        self._receipts: dict[str, ReputationReceipt] = {}
        # Boundary ledger net-flow tracking (settled inflows - outflows)
        self._net_flows: dict[str, int] = {}

    @property
    def broker_pubkey(self) -> str:
        return self.keypair.pubkey_hex

    # --- 1. Matchmaker & Agent Card Directory ---

    def register_agent(self, card: AgentCard) -> None:
        """Verify signature and index an AgentCard in the live directory."""
        if not card.verify():
            raise BrokerError("Invalid signature on AgentCard.")
        self._directory[card.agent_pubkey] = card

    def discover_agents(
        self,
        skill: str | None = None,
        max_base_rate_sats: int | None = None,
    ) -> list[AgentCard]:
        """Query indexed AgentCards by optional skill and price ceiling."""
        results: list[AgentCard] = []
        for card in self._directory.values():
            if skill is not None and skill not in card.skills:
                continue
            if max_base_rate_sats is not None and card.base_rate_sats > max_base_rate_sats:
                continue
            results.append(card)
        return sorted(results, key=lambda c: c.base_rate_sats)

    # --- 2. Non-Custodial Escrow Coordination ---

    def create_escrow(
        self,
        payer_pubkey: str,
        payee_pubkey: str,
        amount_sats: int,
        condition: EscrowCondition,
        expiry_turn: int,
    ) -> EscrowDeal:
        """Create an OPEN escrow deal backed by a Hold Invoice on the settlement ledger."""
        if payer_pubkey == payee_pubkey:
            raise BrokerError("Payer and payee must be distinct.")
        if amount_sats <= 0:
            raise BrokerError("Escrow amount must be positive.")

        deal_id = f"deal-{uuid.uuid4().hex[:10]}"
        cond_hash = sha256_hex(canonical_bytes(condition.model_dump(mode="json")))
        invoice_id = self.ledger.create_hold_invoice(
            payee_pubkey=payee_pubkey,
            payment_hash=cond_hash,
            amount_sats=amount_sats,
            expiry_block_or_turn=expiry_turn,
        )
        deal = EscrowDeal(
            deal_id=deal_id,
            invoice_id=invoice_id,
            payer_pubkey=payer_pubkey,
            payee_pubkey=payee_pubkey,
            amount_sats=amount_sats,
            fee_sats=self.flat_fee_sats,
            condition=condition,
            expiry_turn=expiry_turn,
            status=EscrowStatus.OPEN,
            created_at=int(time.time()),
        )
        self._deals[deal_id] = deal
        return deal

    def lock_escrow(
        self,
        deal_id: str,
        payer_signature: str,
        current_turn: int,
    ) -> EscrowDeal:
        """Lock payer funds into the deal's underlying Hold Invoice."""
        deal = self._get_deal(deal_id)
        if deal.status != EscrowStatus.OPEN:
            raise BrokerError(f"Cannot lock deal in state {deal.status.value}.")

        self.ledger.lock_funds(
            invoice_id=deal.invoice_id,
            payer_pubkey=deal.payer_pubkey,
            payer_signature=payer_signature,
            current_turn=current_turn,
        )
        deal.status = EscrowStatus.LOCKED
        return deal

    def settle_with_attestation(
        self,
        deal_id: str,
        attestation: SignedEventAttestation,
    ) -> tuple[SettlementReceipt, ReputationReceipt]:
        """Verify Engine attestation against deal condition, settle Hold Invoice, and issue receipt."""
        deal = self._get_deal(deal_id)
        if deal.status != EscrowStatus.LOCKED:
            raise BrokerError(f"Cannot settle deal in state {deal.status.value}.")
        if attestation.engine_pubkey != self.trusted_engine_pubkey:
            raise BrokerError("Attestation signed by untrusted engine_pubkey.")
        if not attestation.verify():
            raise BrokerError("Invalid engine_signature on SignedEventAttestation.")
        if not deal.condition.matches(attestation):
            raise BrokerError("Attestation does not satisfy escrow condition.")

        settlement = self.ledger.settle(
            invoice_id=deal.invoice_id,
            preimage_or_attestation=attestation,
            trusted_engine_pubkey=self.trusted_engine_pubkey,
        )
        deal.status = EscrowStatus.SETTLED

        self._net_flows[deal.payer_pubkey] = self._net_flows.get(deal.payer_pubkey, 0) - deal.amount_sats
        self._net_flows[deal.payee_pubkey] = self._net_flows.get(deal.payee_pubkey, 0) + deal.amount_sats

        rep_receipt = self._issue_reputation_receipt(deal, outcome="settled")
        return settlement, rep_receipt

    def cancel_escrow(
        self,
        deal_id: str,
        reason: str = "expired_or_defaulted",
    ) -> tuple[RefundReceipt, ReputationReceipt]:
        """Cancel an OPEN or LOCKED escrow deal and refund locked satoshis."""
        deal = self._get_deal(deal_id)
        if deal.status not in (EscrowStatus.OPEN, EscrowStatus.LOCKED):
            raise BrokerError(f"Cannot cancel deal in state {deal.status.value}.")

        refund = self.ledger.cancel(deal.invoice_id, reason=reason)
        deal.status = EscrowStatus.CANCELLED
        rep_receipt = self._issue_reputation_receipt(deal, outcome="cancelled")
        return refund, rep_receipt

    # --- 3. Portable Reputation & Boundary Ledger ---

    def _issue_reputation_receipt(self, deal: EscrowDeal, outcome: str) -> ReputationReceipt:
        raw: dict[str, Any] = {
            "receipt_id": f"rep-{uuid.uuid4().hex[:10]}",
            "deal_id": deal.deal_id,
            "payer_pubkey": deal.payer_pubkey,
            "payee_pubkey": deal.payee_pubkey,
            "amount_sats": deal.amount_sats,
            "outcome": outcome,
            "timestamp": int(time.time()),
            "broker_pubkey": self.broker_pubkey,
        }
        raw["broker_signature"] = self.keypair.sign_payload(
            raw, exclude_fields=("broker_signature", "payer_signature", "payee_signature")
        )
        receipt = ReputationReceipt(**raw)
        self._receipts[receipt.receipt_id] = receipt
        return receipt

    def attach_counterparty_signatures(
        self,
        receipt_id: str,
        payer_signature: str,
        payee_signature: str,
    ) -> ReputationReceipt:
        """Attach and verify counterparty co-signatures on a portable reputation receipt."""
        if receipt_id not in self._receipts:
            raise BrokerError(f"Unknown receipt_id: {receipt_id}")
        updated = self._receipts[receipt_id].model_copy(
            update={"payer_signature": payer_signature, "payee_signature": payee_signature}
        )
        if not updated.verify_counterparties():
            raise BrokerError("Invalid counterparty co-signature on ReputationReceipt.")
        self._receipts[receipt_id] = updated
        return updated

    def export_boundary_summary(self) -> dict[str, int]:
        """Return net settled satoshi flow per pubkey for perimeter accounting."""
        return dict(self._net_flows)

    def _get_deal(self, deal_id: str) -> EscrowDeal:
        if deal_id not in self._deals:
            raise BrokerError(f"Unknown deal_id: {deal_id}")
        return self._deals[deal_id]