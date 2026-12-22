from aequisat.broker import BrokerNode
from aequisat.engine import SoLongSuckerEngine
from aequisat.ledger import HoldInvoiceLedger
from aequisat.oracle import StrategyOracle
from aequisat.schemas import ChipColor
from aequisat.wallet import AgentWallet


def test_strategy_oracle_discovery_payment_and_capture_advice():
    wallets = {c: AgentWallet(max_sats_per_task=5, max_sats_per_turn=10) for c in ChipColor}
    pubkeys = {c: w.pubkey_hex for c, w in wallets.items()}
    engine = SoLongSuckerEngine("sls-oracle-01", pubkeys)

    ledger = HoldInvoiceLedger()
    red_w = wallets[ChipColor.RED]
    ledger.credit_account(red_w.pubkey_hex, 14)

    broker = BrokerNode(ledger=ledger, trusted_engine_pubkey=engine.engine_pubkey)
    oracle = StrategyOracle(ledger=ledger, broker=broker, rate_sats=1)

    # 1. Red discovers the Oracle via Broker directory
    found = broker.discover_agents(skill=StrategyOracle.SKILL_NAME, max_base_rate_sats=2)
    assert len(found) == 1
    assert found[0].agent_pubkey == oracle.pubkey_hex

    # 2. Place a RED chip on pile 0 so Red has an immediate capture opportunity
    engine.piles.append([ChipColor.BLUE, ChipColor.RED])

    # 3. Red pays 1 sat via Hold Invoice to query the Oracle
    advice = oracle.request_advice(buyer_wallet=red_w, engine=engine)
    assert advice.settlement.status == "SETTLED"
    assert advice.recommended_action.type == "play_chip"
    assert advice.recommended_action.chip_color == ChipColor.RED
    assert advice.recommended_action.pile_index == 0
    assert oracle.queries_served == 1
    assert ledger.get_balance(red_w.pubkey_hex) == (13, 0)
    assert ledger.get_balance(oracle.pubkey_hex) == (1, 0)