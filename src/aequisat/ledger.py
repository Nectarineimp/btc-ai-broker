"""Hold-Invoice-compatible local SQLite settlement ledger (Version 1.1, Section 3.1)."""

from __future__ import annotations

import sqlite3
import time
import uuid
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from aequisat.crypto import sha256_hex, verify_payload
from aequisat.schemas import SignedEventAttestation


class LedgerError(Exception):
    """Base error for ledger rule violations."""


class InsufficientFundsError(LedgerError):
    """Raised when an account lacks available satoshis to lock."""


class InvalidInvoiceStateError(LedgerError):
    """Raised when an operation is invalid for the invoice's current state."""


class VerificationError(LedgerError):
    """Raised when a signature, preimage, or attestation fails verification."""


class InvoiceStatus(str, Enum):
    OPEN = "OPEN"
    LOCKED = "LOCKED"
    SETTLED = "SETTLED"
    CANCELLED = "CANCELLED"


class HoldInvoice(BaseModel):
    invoice_id: str
    payee_pubkey: str
    payer_pubkey: str | None = None
    payment_hash: str
    amount_sats: int = Field(gt=0)
    expiry_turn: int = Field(ge=0)
    status: InvoiceStatus
    created_at: int


class LockReceipt(BaseModel):
    invoice_id: str
    payer_pubkey: str
    amount_sats: int
    status: Literal["LOCKED"] = "LOCKED"
    locked_at: int


class SettlementReceipt(BaseModel):
    invoice_id: str
    payer_pubkey: str
    payee_pubkey: str
    amount_sats: int
    proof_type: Literal["preimage", "attestation"]
    proof_ref: str
    status: Literal["SETTLED"] = "SETTLED"
    settled_at: int


class RefundReceipt(BaseModel):
    invoice_id: str
    payer_pubkey: str | None
    amount_sats: int
    reason: str
    status: Literal["CANCELLED"] = "CANCELLED"
    cancelled_at: int


def lock_intent_payload(invoice_id: str, payer_pubkey: str, amount_sats: int) -> dict[str, object]:
    """Canonical payload a payer must sign to lock funds into a Hold Invoice."""
    return {
        "action": "lock_funds",
        "invoice_id": invoice_id,
        "payer_pubkey": payer_pubkey,
        "amount_sats": amount_sats,
    }


class HoldInvoiceLedger:
    """SQLite-backed Hold-Invoice settlement ledger with strict satoshi conservation."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS accounts (
                    pubkey TEXT PRIMARY KEY,
                    available_sats INTEGER NOT NULL CHECK (available_sats >= 0),
                    locked_sats INTEGER NOT NULL CHECK (locked_sats >= 0)
                );

                CREATE TABLE IF NOT EXISTS hold_invoices (
                    invoice_id TEXT PRIMARY KEY,
                    payee_pubkey TEXT NOT NULL,
                    payer_pubkey TEXT,
                    payment_hash TEXT NOT NULL,
                    amount_sats INTEGER NOT NULL CHECK (amount_sats > 0),
                    expiry_turn INTEGER NOT NULL CHECK (expiry_turn >= 0),
                    status TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                """
            )

    def close(self) -> None:
        self._conn.close()

    # --- Account & Conservation Helpers ---

    def credit_account(self, pubkey: str, amount_sats: int) -> None:
        """Fund an account (used for initial test deposits / table setup)."""
        if amount_sats <= 0:
            raise LedgerError("Deposit amount must be positive.")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO accounts (pubkey, available_sats, locked_sats)
                VALUES (?, ?, 0)
                ON CONFLICT(pubkey) DO UPDATE SET available_sats = available_sats + excluded.available_sats
                """,
                (pubkey, amount_sats),
            )

    def get_balance(self, pubkey: str) -> tuple[int, int]:
        """Return (available_sats, locked_sats) for a pubkey."""
        row = self._conn.execute(
            "SELECT available_sats, locked_sats FROM accounts WHERE pubkey = ?",
            (pubkey,),
        ).fetchone()
        if row is None:
            return (0, 0)
        return (int(row["available_sats"]), int(row["locked_sats"]))

    def total_supply(self) -> int:
        """Total satoshis across all accounts (available + locked)."""
        row = self._conn.execute(
            "SELECT COALESCE(SUM(available_sats + locked_sats), 0) AS total FROM accounts"
        ).fetchone()
        return int(row["total"])

    def get_invoice(self, invoice_id: str) -> HoldInvoice:
        row = self._conn.execute(
            "SELECT * FROM hold_invoices WHERE invoice_id = ?",
            (invoice_id,),
        ).fetchone()
        if row is None:
            raise LedgerError(f"Unknown invoice_id: {invoice_id}")
        return HoldInvoice(
            invoice_id=row["invoice_id"],
            payee_pubkey=row["payee_pubkey"],
            payer_pubkey=row["payer_pubkey"],
            payment_hash=row["payment_hash"],
            amount_sats=int(row["amount_sats"]),
            expiry_turn=int(row["expiry_turn"]),
            status=InvoiceStatus(row["status"]),
            created_at=int(row["created_at"]),
        )

    # --- Section 3.1 Hold-Invoice Interface ---

    def create_hold_invoice(
        self,
        payee_pubkey: str,
        payment_hash: str,
        amount_sats: int,
        expiry_block_or_turn: int,
    ) -> str:
        """Create an OPEN Hold Invoice awaiting payer lock."""
        if amount_sats <= 0:
            raise LedgerError("Invoice amount must be positive.")
        invoice_id = f"inv-{uuid.uuid4().hex[:12]}"
        now = int(time.time())
        with self._conn:
            # Ensure payee row exists
            self._conn.execute(
                "INSERT OR IGNORE INTO accounts (pubkey, available_sats, locked_sats) VALUES (?, 0, 0)",
                (payee_pubkey,),
            )
            self._conn.execute(
                """
                INSERT INTO hold_invoices (
                    invoice_id, payee_pubkey, payer_pubkey, payment_hash,
                    amount_sats, expiry_turn, status, created_at, updated_at
                ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    invoice_id,
                    payee_pubkey,
                    payment_hash,
                    amount_sats,
                    expiry_block_or_turn,
                    InvoiceStatus.OPEN.value,
                    now,
                    now,
                ),
            )
        return invoice_id

    def lock_funds(
        self,
        invoice_id: str,
        payer_pubkey: str,
        payer_signature: str,
        current_turn: int = 0,
    ) -> LockReceipt:
        """Verify payer signature and lock satoshis from available -> locked."""
        inv = self.get_invoice(invoice_id)
        if inv.status != InvoiceStatus.OPEN:
            raise InvalidInvoiceStateError(f"Cannot lock invoice in state {inv.status.value}.")
        if current_turn > inv.expiry_turn:
            raise InvalidInvoiceStateError("Invoice has expired.")

        intent = lock_intent_payload(invoice_id, payer_pubkey, inv.amount_sats)
        if not verify_payload(intent, pubkey_hex=payer_pubkey, signature_hex=payer_signature):
            raise VerificationError("Invalid payer signature for lock_funds.")

        available, _ = self.get_balance(payer_pubkey)
        if available < inv.amount_sats:
            raise InsufficientFundsError(
                f"Payer has {available} available sats; needs {inv.amount_sats}."
            )

        now = int(time.time())
        with self._conn:
            self._conn.execute(
                """
                UPDATE accounts
                SET available_sats = available_sats - ?, locked_sats = locked_sats + ?
                WHERE pubkey = ?
                """,
                (inv.amount_sats, inv.amount_sats, payer_pubkey),
            )
            self._conn.execute(
                """
                UPDATE hold_invoices
                SET payer_pubkey = ?, status = ?, updated_at = ?
                WHERE invoice_id = ?
                """,
                (payer_pubkey, InvoiceStatus.LOCKED.value, now, invoice_id),
            )

        return LockReceipt(
            invoice_id=invoice_id,
            payer_pubkey=payer_pubkey,
            amount_sats=inv.amount_sats,
            locked_at=now,
        )

    def settle(
        self,
        invoice_id: str,
        preimage_or_attestation: str | SignedEventAttestation,
        trusted_engine_pubkey: str | None = None,
    ) -> SettlementReceipt:
        """Release locked satoshis to payee upon valid preimage or SignedEventAttestation."""
        inv = self.get_invoice(invoice_id)
        if inv.status != InvoiceStatus.LOCKED or inv.payer_pubkey is None:
            raise InvalidInvoiceStateError(f"Cannot settle invoice in state {inv.status.value}.")

        if isinstance(preimage_or_attestation, str):
            try:
                digest = sha256_hex(bytes.fromhex(preimage_or_attestation))
            except ValueError as exc:
                raise VerificationError("Preimage must be valid hex.") from exc
            if digest != inv.payment_hash:
                raise VerificationError("Preimage does not match invoice payment_hash.")
            proof_type: Literal["preimage", "attestation"] = "preimage"
            proof_ref = digest
        else:
            att = preimage_or_attestation
            if trusted_engine_pubkey and att.engine_pubkey != trusted_engine_pubkey:
                raise VerificationError("Attestation signed by untrusted engine_pubkey.")
            if not att.verify():
                raise VerificationError("Invalid engine_signature on SignedEventAttestation.")
            proof_type = "attestation"
            proof_ref = att.event_id

        now = int(time.time())
        with self._conn:
            self._conn.execute(
                "UPDATE accounts SET locked_sats = locked_sats - ? WHERE pubkey = ?",
                (inv.amount_sats, inv.payer_pubkey),
            )
            self._conn.execute(
                "UPDATE accounts SET available_sats = available_sats + ? WHERE pubkey = ?",
                (inv.amount_sats, inv.payee_pubkey),
            )
            self._conn.execute(
                "UPDATE hold_invoices SET status = ?, updated_at = ? WHERE invoice_id = ?",
                (InvoiceStatus.SETTLED.value, now, invoice_id),
            )

        return SettlementReceipt(
            invoice_id=invoice_id,
            payer_pubkey=inv.payer_pubkey,
            payee_pubkey=inv.payee_pubkey,
            amount_sats=inv.amount_sats,
            proof_type=proof_type,
            proof_ref=proof_ref,
            settled_at=now,
        )

    def cancel(self, invoice_id: str, reason: str = "cancelled") -> RefundReceipt:
        """Cancel an OPEN or LOCKED Hold Invoice, refunding locked sats to payer if any."""
        inv = self.get_invoice(invoice_id)
        if inv.status not in (InvoiceStatus.OPEN, InvoiceStatus.LOCKED):
            raise InvalidInvoiceStateError(f"Cannot cancel invoice in state {inv.status.value}.")

        now = int(time.time())
        with self._conn:
            if inv.status == InvoiceStatus.LOCKED and inv.payer_pubkey is not None:
                self._conn.execute(
                    """
                    UPDATE accounts
                    SET locked_sats = locked_sats - ?, available_sats = available_sats + ?
                    WHERE pubkey = ?
                    """,
                    (inv.amount_sats, inv.amount_sats, inv.payer_pubkey),
                )
            self._conn.execute(
                "UPDATE hold_invoices SET status = ?, updated_at = ? WHERE invoice_id = ?",
                (InvoiceStatus.CANCELLED.value, now, invoice_id),
            )

        return RefundReceipt(
            invoice_id=invoice_id,
            payer_pubkey=inv.payer_pubkey,
            amount_sats=inv.amount_sats,
            reason=reason,
            cancelled_at=now,
        )