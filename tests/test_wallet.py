import pytest

from aequisat.crypto import sha256_hex
from aequisat.ledger import HoldInvoiceLedger
from aequisat.schemas import ActionPayload, TurnPhase
from aequisat.wallet import AgentWallet, SpendingCapExceededError


def test_wallet_signs_agent_card_and_monotonic_turn_requests():
    wallet = AgentWallet(max_sats_per_task=4, max_sats_per_turn=6)
    card = wallet.sign_agent_card(
        name="StrategyOracle-v1",
        skills=["sls_game_tree_solver"],
        endpoint="http://127.0.0.1:8001/oracle",
        base_rate_sats=1,
    )
    assert card.verify() is True

    req1 = wallet.sign_turn_request("sls-01", 1, TurnPhase.NEGOTIATION, ActionPayload(type="chat"), "Hi")
    req2 = wallet.sign_turn_request("sls-01", 1, TurnPhase.NEGOTIATION, ActionPayload(type="chat"), "Deal?")
    assert req1.verify() is True
    assert req2.verify() is True
    assert req1.nonce == 1
    assert req2.nonce == 2


def test_wallet_enforces_per_task_and_per_turn_caps():
    wallet = AgentWallet(max_sats_per_task=3, max_sats_per_turn=5)
    payee = AgentWallet()
    ledger = HoldInvoiceLedger()
    ledger.credit_account(wallet.pubkey_hex, 50)

    # Exceeds per-task cap (4 > 3) -> blocked before signing
    inv_big = ledger.create_hold_invoice(payee.pubkey_hex, sha256_hex(b"big"), 4, 10)
    with pytest.raises(SpendingCapExceededError):
        wallet.authorize_lock_funds(inv_big, 4, game_id="sls-01", turn_id=1)

    # Valid 3-sat lock succeeds
    inv1 = ledger.create_hold_invoice(payee.pubkey_hex, sha256_hex(b"ok1"), 3, 10)
    sig1 = wallet.authorize_lock_funds(inv1, 3, game_id="sls-01", turn_id=1)
    ledger.lock_funds(inv1, wallet.pubkey_hex, sig1, current_turn=1)
    assert wallet.turn_spend_so_far("sls-01", 1) == 3

    # Second 3-sat lock on same turn exceeds per-turn cap (3 + 3 = 6 > 5)
    inv2 = ledger.create_hold_invoice(payee.pubkey_hex, sha256_hex(b"ok2"), 3, 10)
    with pytest.raises(SpendingCapExceededError):
        wallet.authorize_lock_funds(inv2, 3, game_id="sls-01", turn_id=1)

    # Next turn resets per-turn cap cleanly
    sig2 = wallet.authorize_lock_funds(inv2, 3, game_id="sls-01", turn_id=2)
    ledger.lock_funds(inv2, wallet.pubkey_hex, sig2, current_turn=2)
    assert ledger.get_balance(wallet.pubkey_hex) == (44, 6)