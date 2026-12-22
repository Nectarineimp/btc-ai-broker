import pytest

from aequisat.broker import BrokerError, BrokerNode, EscrowCondition, EscrowStatus
from aequisat.engine import SoLongSuckerEngine
from aequisat.ledger import HoldInvoiceLedger
from aequisat.schemas import ActionPayload, ChipColor, TurnPhase
from aequisat.wallet import AgentWallet


def test_broker_agent_card_directory_and_discovery():
    ledger = HoldInvoiceLedger()
    engine_wallet = AgentWallet()
    broker = BrokerNode(ledger=ledger, trusted_engine_pubkey=engine_wallet.pubkey_hex)

    oracle = AgentWallet()
    oracle_card = oracle.sign_agent_card(
        name="StrategyOracle",
        skills=["sls_game_tree_solver", "ev_calc"],
        endpoint="http://127.0.0.1:8001/oracle",
        base_rate_sats=1,
    )
    broker.register_agent(oracle_card)

    matches = broker.discover_agents(skill="sls_game_tree_solver", max_base_rate_sats=2)
    assert len(matches) == 1
    assert matches[0].agent_pubkey == oracle.pubkey_hex
    assert broker.discover_agents(skill="nonexistent") == []


def test_broker_end_to_end_escrow_settlement_and_portable_reputation():
    """Full Milestone 2 loop: Wallet -> Broker Escrow -> Engine Attestation -> Settlement -> Co-signed Receipt."""
    wallets = {c: AgentWallet(max_sats_per_task=5, max_sats_per_turn=10) for c in ChipColor}
    pubkeys = {c: w.pubkey_hex for c, w in wallets.items()}
    engine = SoLongSuckerEngine("sls-broker-01", pubkeys)

    ledger = HoldInvoiceLedger()
    red_w, blue_w = wallets[ChipColor.RED], wallets[ChipColor.BLUE]
    ledger.credit_account(blue_w.pubkey_hex, 14)

    broker = BrokerNode(ledger=ledger, trusted_engine_pubkey=engine.engine_pubkey)

    # Give Red a BLUE prisoner to transfer
    engine.players[red_w.pubkey_hex].hand.append(ChipColor.BLUE)

    # 1. Create & lock escrow: Blue pays Red 2 sats if Red transfers chip_blue to Blue
    condition = EscrowCondition(
        game_id="sls-broker-01",
        action_type="transfer_prisoner",
        actor_pubkey=red_w.pubkey_hex,
        target_pubkey=blue_w.pubkey_hex,
        asset="chip_blue",
    )
    deal = broker.create_escrow(
        payer_pubkey=blue_w.pubkey_hex,
        payee_pubkey=red_w.pubkey_hex,
        amount_sats=2,
        condition=condition,
        expiry_turn=5,
    )
    lock_sig = blue_w.authorize_lock_funds(deal.invoice_id, 2, game_id="sls-broker-01", turn_id=1)
    broker.lock_escrow(deal.deal_id, payer_signature=lock_sig, current_turn=1)
    assert deal.status == EscrowStatus.LOCKED

    # 2. Red executes transfer_prisoner on Engine -> Engine emits SignedEventAttestation
    engine.close_negotiation()
    xfer_req = red_w.sign_turn_request(
        game_id="sls-broker-01",
        turn_id=1,
        phase=TurnPhase.EXECUTION,
        action=ActionPayload(
            type="transfer_prisoner",
            chip_color=ChipColor.BLUE,
            target_pubkey=blue_w.pubkey_hex,
        ),
    )
    attestations = engine.submit_request(xfer_req)
    assert len(attestations) == 1

    # 3. Broker settles Hold Invoice with attestation & issues portable ReputationReceipt
    settlement, receipt = broker.settle_with_attestation(deal.deal_id, attestations[0])
    assert settlement.status == "SETTLED"
    assert receipt.verify_broker() is True
    assert ledger.get_balance(blue_w.pubkey_hex) == (12, 0)
    assert ledger.get_balance(red_w.pubkey_hex) == (2, 0)
    assert broker.export_boundary_summary() == {blue_w.pubkey_hex: -2, red_w.pubkey_hex: 2}

    # 4. Both counterparties co-sign the portable receipt
    receipt_data = receipt.model_dump(mode="json")
    excluded = ("payer_signature", "payee_signature")
    payer_sig = blue_w.cosign_payload(receipt_data, exclude_fields=excluded)
    payee_sig = red_w.cosign_payload(receipt_data, exclude_fields=excluded)
    cosigned = broker.attach_counterparty_signatures(receipt.receipt_id, payer_sig, payee_sig)
    assert cosigned.verify_counterparties() is True


def test_broker_rejects_mismatched_attestation_and_allows_cancel():
    wallets = {c: AgentWallet() for c in ChipColor}
    pubkeys = {c: w.pubkey_hex for c, w in wallets.items()}
    engine = SoLongSuckerEngine("sls-broker-02", pubkeys)
    ledger = HoldInvoiceLedger()
    red_w, blue_w = wallets[ChipColor.RED], wallets[ChipColor.BLUE]
    ledger.credit_account(blue_w.pubkey_hex, 14)

    broker = BrokerNode(ledger=ledger, trusted_engine_pubkey=engine.engine_pubkey)
    condition = EscrowCondition(
        game_id="sls-broker-02",
        action_type="transfer_prisoner",
        actor_pubkey=red_w.pubkey_hex,
        target_pubkey=blue_w.pubkey_hex,
        asset="chip_blue",
    )
    deal = broker.create_escrow(blue_w.pubkey_hex, red_w.pubkey_hex, 2, condition, expiry_turn=5)
    lock_sig = blue_w.authorize_lock_funds(deal.invoice_id, 2, game_id="sls-broker-02", turn_id=1)
    broker.lock_escrow(deal.deal_id, lock_sig, current_turn=1)

    # Red betrays the deal and plays a chip instead of transferring
    engine.close_negotiation()
    play_req = red_w.sign_turn_request(
        "sls-broker-02", 1, TurnPhase.EXECUTION, ActionPayload(type="play_chip", chip_color=ChipColor.RED)
    )
    attestations = engine.submit_request(play_req)

    with pytest.raises(BrokerError):
        broker.settle_with_attestation(deal.deal_id, attestations[0])

    # Cancel refunds Blue's 2 sats cleanly
    refund, rep = broker.cancel_escrow(deal.deal_id, reason="counterparty_betrayed")
    assert refund.status == "CANCELLED"
    assert rep.outcome == "cancelled"
    assert ledger.get_balance(blue_w.pubkey_hex) == (14, 0)