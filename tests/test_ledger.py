import os
import time
import pytest

from aequisat.crypto import KeyPair, sha256_hex
from aequisat.ledger import (
    HoldInvoiceLedger,
    InsufficientFundsError,
    InvalidInvoiceStateError,
    VerificationError,
    lock_intent_payload,
)
from aequisat.schemas import SignedEventAttestation


def test_hold_invoice_preimage_settle_and_conservation():
    ledger = HoldInvoiceLedger()
    payer = KeyPair()
    payee = KeyPair()
    ledger.credit_account(payer.pubkey_hex, 20)
    assert ledger.total_supply() == 20

    preimage = os.urandom(32).hex()
    payment_hash = sha256_hex(bytes.fromhex(preimage))
    inv_id = ledger.create_hold_invoice(
        payee_pubkey=payee.pubkey_hex,
        payment_hash=payment_hash,
        amount_sats=5,
        expiry_block_or_turn=10,
    )

    sig = payer.sign_payload(lock_intent_payload(inv_id, payer.pubkey_hex, 5))
    lock_rcpt = ledger.lock_funds(inv_id, payer.pubkey_hex, sig, current_turn=1)
    assert lock_rcpt.status == "LOCKED"
    assert ledger.get_balance(payer.pubkey_hex) == (15, 5)
    assert ledger.total_supply() == 20

    # Wrong preimage must fail
    with pytest.raises(VerificationError):
        ledger.settle(inv_id, os.urandom(32).hex())

    # Correct preimage settles
    settle_rcpt = ledger.settle(inv_id, preimage)
    assert settle_rcpt.status == "SETTLED"
    assert ledger.get_balance(payer.pubkey_hex) == (15, 0)
    assert ledger.get_balance(payee.pubkey_hex) == (5, 0)
    assert ledger.total_supply() == 20


def test_hold_invoice_attestation_settle():
    ledger = HoldInvoiceLedger()
    payer = KeyPair()
    payee = KeyPair()
    engine = KeyPair()
    ledger.credit_account(payer.pubkey_hex, 14)

    inv_id = ledger.create_hold_invoice(
        payee_pubkey=payee.pubkey_hex,
        payment_hash=sha256_hex(b"escrow-condition-1"),
        amount_sats=2,
        expiry_block_or_turn=20,
    )
    sig = payer.sign_payload(lock_intent_payload(inv_id, payer.pubkey_hex, 2))
    ledger.lock_funds(inv_id, payer.pubkey_hex, sig, current_turn=5)

    raw_att = {
        "event_id": "evt-0001-05-01",
        "game_id": "sls-2026-0001",
        "turn_id": 5,
        "action_type": "transfer_prisoner",
        "actor_pubkey": payee.pubkey_hex,
        "target_pubkey": payer.pubkey_hex,
        "asset": "chip_red",
        "timestamp": int(time.time()),
        "engine_pubkey": engine.pubkey_hex,
    }
    raw_att["engine_signature"] = engine.sign_payload(raw_att)
    att = SignedEventAttestation(**raw_att)

    rcpt = ledger.settle(inv_id, att, trusted_engine_pubkey=engine.pubkey_hex)
    assert rcpt.proof_type == "attestation"
    assert ledger.get_balance(payer.pubkey_hex) == (12, 0)
    assert ledger.get_balance(payee.pubkey_hex) == (2, 0)
    assert ledger.total_supply() == 14


def test_hold_invoice_cancel_refunds_locked_sats():
    ledger = HoldInvoiceLedger()
    payer = KeyPair()
    payee = KeyPair()
    ledger.credit_account(payer.pubkey_hex, 10)

    inv_id = ledger.create_hold_invoice(payee.pubkey_hex, sha256_hex(b"x"), 4, 10)
    sig = payer.sign_payload(lock_intent_payload(inv_id, payer.pubkey_hex, 4))
    ledger.lock_funds(inv_id, payer.pubkey_hex, sig)
    assert ledger.get_balance(payer.pubkey_hex) == (6, 4)

    refund = ledger.cancel(inv_id, reason="counterparty_defaulted")
    assert refund.status == "CANCELLED"
    assert ledger.get_balance(payer.pubkey_hex) == (10, 0)
    assert ledger.total_supply() == 10

    # Double-cancel must fail
    with pytest.raises(InvalidInvoiceStateError):
        ledger.cancel(inv_id)


def test_insufficient_funds_rejected():
    ledger = HoldInvoiceLedger()
    payer = KeyPair()
    payee = KeyPair()
    ledger.credit_account(payer.pubkey_hex, 3)

    inv_id = ledger.create_hold_invoice(payee.pubkey_hex, sha256_hex(b"y"), 5, 10)
    sig = payer.sign_payload(lock_intent_payload(inv_id, payer.pubkey_hex, 5))
    with pytest.raises(InsufficientFundsError):
        ledger.lock_funds(inv_id, payer.pubkey_hex, sig)