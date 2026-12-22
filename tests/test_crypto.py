import time
from aequisat.crypto import KeyPair
from aequisat.schemas import (
    ActionPayload,
    ChipColor,
    SignedAgentRequest,
    SignedEventAttestation,
    TurnPhase,
)


def test_signed_agent_request_roundtrip_and_tamper_detection():
    agent = KeyPair()
    raw = {
        "game_id": "sls-2026-0001",
        "turn_id": 1,
        "phase": TurnPhase.EXECUTION.value,
        "nonce": 1,
        "agent_pubkey": agent.pubkey_hex,
        "message": "Transferring Red prisoner as agreed.",
        "action": {
            "type": "transfer_prisoner",
            "chip_color": ChipColor.RED.value,
            "target_pubkey": KeyPair().pubkey_hex,
            "pile_index": None,
            "next_player_pubkey": None,
            "metadata": {},
        },
    }
    raw["signature"] = agent.sign_payload(raw)
    req = SignedAgentRequest(**raw)
    assert req.verify() is True

    # Tampering with nonce or message must fail verification
    tampered = req.model_copy(update={"nonce": 2})
    assert tampered.verify() is False


def test_signed_event_attestation_verification():
    engine = KeyPair()
    actor = KeyPair()
    target = KeyPair()
    raw = {
        "event_id": "evt-0001-01-01",
        "game_id": "sls-2026-0001",
        "turn_id": 1,
        "action_type": "transfer_prisoner",
        "actor_pubkey": actor.pubkey_hex,
        "target_pubkey": target.pubkey_hex,
        "asset": "chip_red",
        "timestamp": int(time.time()),
        "engine_pubkey": engine.pubkey_hex,
    }
    raw["engine_signature"] = engine.sign_payload(raw)
    attestation = SignedEventAttestation(**raw)
    assert attestation.verify() is True