import pytest

from aequisat.crypto import KeyPair, sha256_hex
from aequisat.engine import AuthError, IllegalMoveError, SoLongSuckerEngine, TOTAL_POT_SATS
from aequisat.ledger import HoldInvoiceLedger, lock_intent_payload
from aequisat.schemas import ActionPayload, ChipColor, SignedAgentRequest, TurnPhase


def make_signed_request(
    kp: KeyPair,
    game_id: str,
    turn_id: int,
    phase: TurnPhase,
    nonce: int,
    action: ActionPayload,
    message: str = "",
) -> SignedAgentRequest:
    raw = {
        "game_id": game_id,
        "turn_id": turn_id,
        "phase": phase.value,
        "nonce": nonce,
        "agent_pubkey": kp.pubkey_hex,
        "message": message,
        "action": action.model_dump(mode="json"),
    }
    raw["signature"] = kp.sign_payload(raw)
    return SignedAgentRequest(**raw)


def setup_game():
    keys = {c: KeyPair() for c in ChipColor}
    pubkeys = {c: kp.pubkey_hex for c, kp in keys.items()}
    engine = SoLongSuckerEngine("sls-test-01", pubkeys)
    return engine, keys


def test_two_phase_loop_replay_protection_and_capture():
    engine, keys = setup_game()
    red, blue = keys[ChipColor.RED], keys[ChipColor.BLUE]
    assert engine.total_accounted_sats() == TOTAL_POT_SATS

    # Phase 1: Negotiation
    chat_req = make_signed_request(
        red, "sls-test-01", 1, TurnPhase.NEGOTIATION, 1, ActionPayload(type="chat"), "Truce, Blue?"
    )
    assert engine.submit_request(chat_req) == []

    # Replay with same nonce must fail
    with pytest.raises(AuthError):
        engine.submit_request(chat_req)

    # Phase 2: Execution (Red plays RED chip on new pile, passes turn to Blue)
    engine.close_negotiation()
    play_req = make_signed_request(
        red,
        "sls-test-01",
        1,
        TurnPhase.EXECUTION,
        2,
        ActionPayload(
            type="play_chip",
            chip_color=ChipColor.RED,
            pile_index=None,
            next_player_pubkey=blue.pubkey_hex,
        ),
    )
    attestations = engine.submit_request(play_req)
    assert len(attestations) == 1
    assert attestations[0].verify() is True
    assert engine.active_player_pubkey == blue.pubkey_hex
    assert engine.turn_id == 2
    assert engine.phase == TurnPhase.NEGOTIATION
    assert engine.total_accounted_sats() == TOTAL_POT_SATS


def test_transfer_prisoner_settles_hold_invoice_end_to_end():
    """End-to-end Milestone 1 bridge: Engine emits SignedEventAttestation -> Ledger settles Hold Invoice."""
    engine, keys = setup_game()
    red, blue = keys[ChipColor.RED], keys[ChipColor.BLUE]

    # Give Red a BLUE prisoner to transfer
    engine.players[red.pubkey_hex].hand.append(ChipColor.BLUE)

    # Blue locks a 2-sat Hold Invoice payable to Red
    ledger = HoldInvoiceLedger()
    ledger.credit_account(blue.pubkey_hex, 14)
    inv_id = ledger.create_hold_invoice(
        payee_pubkey=red.pubkey_hex,
        payment_hash=sha256_hex(b"transfer_blue_prisoner"),
        amount_sats=2,
        expiry_block_or_turn=5,
    )
    lock_sig = blue.sign_payload(lock_intent_payload(inv_id, blue.pubkey_hex, 2))
    ledger.lock_funds(inv_id, blue.pubkey_hex, lock_sig, current_turn=1)

    # Red executes transfer_prisoner in Phase 2
    engine.close_negotiation()
    xfer_req = make_signed_request(
        red,
        "sls-test-01",
        1,
        TurnPhase.EXECUTION,
        1,
        ActionPayload(
            type="transfer_prisoner",
            chip_color=ChipColor.BLUE,
            target_pubkey=blue.pubkey_hex,
        ),
    )
    attestations = engine.submit_request(xfer_req)
    assert len(attestations) == 1
    att = attestations[0]
    assert att.action_type == "transfer_prisoner"

    # Settle Hold Invoice using the Engine's SignedEventAttestation
    rcpt = ledger.settle(inv_id, att, trusted_engine_pubkey=engine.engine_pubkey)
    assert rcpt.status == "SETTLED"
    assert ledger.get_balance(blue.pubkey_hex) == (12, 0)
    assert ledger.get_balance(red.pubkey_hex) == (2, 0)


def test_kill_prisoner_and_full_game_conservation():
    engine, keys = setup_game()
    red, blue, green, yellow = (
        keys[ChipColor.RED],
        keys[ChipColor.BLUE],
        keys[ChipColor.GREEN],
        keys[ChipColor.YELLOW],
    )

    # Give Red a BLUE prisoner and kill it for 1 sat immediate payout
    engine.players[red.pubkey_hex].hand.append(ChipColor.BLUE)
    engine.players[blue.pubkey_hex].hand.pop()  # keep total chip count at 28
    engine.close_negotiation()
    kill_req = make_signed_request(
        red,
        "sls-test-01",
        1,
        TurnPhase.EXECUTION,
        1,
        ActionPayload(type="kill_prisoner", chip_color=ChipColor.BLUE),
    )
    engine.submit_request(kill_req)
    assert engine.players[red.pubkey_hex].payout_sats == 1
    assert engine.chip_reserve_sats == 27
    assert engine.total_accounted_sats() == TOTAL_POT_SATS

    # Empty hands of Blue, Green, Yellow so they eliminate on turn advance -> Red wins
    engine.players[blue.pubkey_hex].hand.clear()
    engine.players[green.pubkey_hex].hand.clear()
    engine.players[yellow.pubkey_hex].hand.clear()

    # Force turn advancement from Blue
    emitted = []
    engine._advance_turn(blue.pubkey_hex, emitted)
    assert engine.game_over is True
    assert engine.winner_pubkey == red.pubkey_hex
    assert engine.chip_reserve_sats == 0
    assert engine.survivor_pool_sats == 0
    assert engine.players[red.pubkey_hex].payout_sats == TOTAL_POT_SATS
    assert engine.total_accounted_sats() == TOTAL_POT_SATS