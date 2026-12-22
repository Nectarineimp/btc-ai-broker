"""Condition A vs. Condition B A/B Benchmark Runner & Metrics Exporter (Version 1.1, Section 5.4)."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from aequisat.agents import HeuristicAgent
from aequisat.broker import BrokerNode, EscrowCondition
from aequisat.engine import BUY_IN_SATS, SoLongSuckerEngine, TOTAL_POT_SATS
from aequisat.ledger import HoldInvoiceLedger
from aequisat.oracle import StrategyOracle
from aequisat.schemas import ActionPayload, ChipColor, TurnPhase
from aequisat.wallet import AgentWallet, SpendingCapExceededError


@dataclass
class GameMetrics:
    game_id: str
    condition: str  # "A_baseline" | "B_aequisat"
    turns_played: int
    winner_color: str
    deals_proposed: int
    deals_escrowed: int
    deals_honored: int
    betrayals: int
    oracle_queries: int
    gini_final_sats: float
    total_table_pot_conserved: bool


def compute_gini(values: list[int | float]) -> float:
    """Compute Gini coefficient in [0.0, 1.0] for non-negative satoshi balances."""
    n = len(values)
    if n == 0:
        return 0.0
    total = sum(values)
    if total == 0:
        return 0.0
    sorted_vals = sorted(values)
    weighted_sum = sum((i + 1) * v for i, v in enumerate(sorted_vals))
    return round((2.0 * weighted_sum) / (n * total) - (n + 1) / n, 4)


def run_single_game(
    game_id: str,
    condition: str,
    seed: int,
    max_turns: int = 200,
) -> GameMetrics:
    """Run one complete 4-player So Long Sucker game under Condition A or Condition B."""
    rng = random.Random(seed)
    use_broker = condition == "B_aequisat"

    wallets = {c: AgentWallet(max_sats_per_task=5, max_sats_per_turn=10) for c in ChipColor}
    agents = {c: HeuristicAgent(color=c, wallet=wallets[c], rng=rng) for c in ChipColor}
    pubkeys = {c: wallets[c].pubkey_hex for c in ChipColor}
    pk_to_agent = {w.pubkey_hex: agents[c] for c, w in wallets.items()}

    engine = SoLongSuckerEngine(game_id=game_id, player_pubkeys=pubkeys)
    ledger = HoldInvoiceLedger()
    for pk in pubkeys.values():
        ledger.credit_account(pk, BUY_IN_SATS)

    broker = BrokerNode(ledger=ledger, trusted_engine_pubkey=engine.engine_pubkey) if use_broker else None
    oracle = StrategyOracle(ledger=ledger, broker=broker, rate_sats=1) if (use_broker and broker) else None

    deals_proposed = 0
    deals_escrowed = 0
    deals_honored = 0
    betrayals = 0
    oracle_queries = 0

    while not engine.game_over and engine.turn_id <= max_turns:
        active_pk = engine.active_player_pubkey
        active_agent = pk_to_agent[active_pk]
        active_player = engine.players[active_pk]

        # --- Phase 1: Negotiation (side-deal opportunity + optional Strategy Oracle) ---
        chosen_action: ActionPayload | None = None
        chosen_msg = ""
        active_deal = None
        promised_transfer: tuple[ChipColor, str] | None = None

        # Check if active player holds a prisoner belonging to another alive player
        prisoners = [
            c for c in active_player.hand
            if c != active_player.color and engine.players[engine.color_to_pubkey[c]].alive
        ]
        if prisoners and rng.random() < 0.4:
            prisoner_color = prisoners[0]
            owner_pk = engine.color_to_pubkey[prisoner_color]
            owner_agent = pk_to_agent[owner_pk]
            owner_avail, _ = ledger.get_balance(owner_pk)
            deals_proposed += 1

            # Owner offers 2 sats for safe return of their prisoner
            if use_broker and broker is not None and owner_avail >= 2:
                cond = EscrowCondition(
                    game_id=game_id,
                    action_type="transfer_prisoner",
                    actor_pubkey=active_pk,
                    target_pubkey=owner_pk,
                    asset=f"chip_{prisoner_color.value}",
                )
                deal = broker.create_escrow(
                    payer_pubkey=owner_pk,
                    payee_pubkey=active_pk,
                    amount_sats=2,
                    condition=cond,
                    expiry_turn=engine.turn_id + 1,
                )
                try:
                    sig = owner_agent.wallet.authorize_lock_funds(
                        deal.invoice_id, 2, game_id=game_id, turn_id=engine.turn_id
                    )
                    broker.lock_escrow(deal.deal_id, payer_signature=sig, current_turn=engine.turn_id)
                    active_deal = deal
                    deals_escrowed += 1
                    promised_transfer = (prisoner_color, owner_pk)
                except SpendingCapExceededError:
                    broker.cancel_escrow(deal.deal_id, reason="cap_exceeded")
            else:
                # Condition A: cheap unenforceable table talk
                chat_req = owner_agent.wallet.sign_turn_request(
                    game_id, engine.turn_id, TurnPhase.NEGOTIATION, ActionPayload(type="chat"),
                    f"Return my {prisoner_color.value} chip and I will spare you!",
                )
                engine.submit_request(chat_req)
                promised_transfer = (prisoner_color, owner_pk)

        # Optional Strategy Oracle query (Condition B only)
        if promised_transfer is None and use_broker and oracle is not None:
            avail, _ = ledger.get_balance(active_pk)
            if active_agent.should_query_oracle(engine, avail):
                try:
                    advice = oracle.request_advice(active_agent.wallet, engine)
                    chosen_action = advice.recommended_action
                    chosen_msg = f"[Oracle] {advice.rationale}"
                    oracle_queries += 1
                except SpendingCapExceededError:
                    pass

        if engine.phase == TurnPhase.NEGOTIATION:
            engine.close_negotiation()

        # --- Phase 2: Execution ---
        if promised_transfer is not None:
            p_color, target_pk = promised_transfer
            if active_agent.should_honor_promise(engine, enforced_by_escrow=(active_deal is not None)):
                chosen_action = ActionPayload(
                    type="transfer_prisoner", chip_color=p_color, target_pubkey=target_pk
                )
                chosen_msg = f"Honoring deal: returning {p_color.value} prisoner."
                deals_honored += 1
            else:
                betrayals += 1

        if chosen_action is None:
            chosen_action, chosen_msg = active_agent.choose_execution_action(engine)

        exec_req = active_agent.wallet.sign_turn_request(
            game_id=game_id,
            turn_id=engine.turn_id,
            phase=TurnPhase.EXECUTION,
            action=chosen_action,
            message=chosen_msg,
        )
        attestations = engine.submit_request(exec_req)

        # Settle or cancel Broker escrow deterministically using Engine attestations
        if active_deal is not None and broker is not None:
            settled = False
            for att in attestations:
                if active_deal.condition.matches(att):
                    broker.settle_with_attestation(active_deal.deal_id, att)
                    settled = True
                    break
            if not settled:
                broker.cancel_escrow(active_deal.deal_id, reason="counterparty_betrayed")

    # Compute final satoshi balances (table payouts + side-deal net balances)
    final_balances = [
        engine.players[pk].payout_sats + ledger.get_balance(pk)[0]
        for pk in pubkeys.values()
    ]
    winner_color = (
        engine.players[engine.winner_pubkey].color.value if engine.winner_pubkey else "none"
    )

    return GameMetrics(
        game_id=game_id,
        condition=condition,
        turns_played=engine.turn_id,
        winner_color=winner_color,
        deals_proposed=deals_proposed,
        deals_escrowed=deals_escrowed,
        deals_honored=deals_honored,
        betrayals=betrayals,
        oracle_queries=oracle_queries,
        gini_final_sats=compute_gini(final_balances),
        total_table_pot_conserved=(engine.total_accounted_sats() == TOTAL_POT_SATS),
    )


def run_benchmark(
    num_games_per_condition: int = 50,
    base_seed: int = 2026,
    output_dir: str | Path = "output",
) -> dict[str, dict[str, float]]:
    """Run matched Condition A vs. Condition B games and export CSV + summary JSON."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_rows: list[GameMetrics] = []
    for cond in ("A_baseline", "B_aequisat"):
        for i in range(num_games_per_condition):
            metrics = run_single_game(
                game_id=f"sls-{cond}-{i:03d}",
                condition=cond,
                seed=base_seed + i,
            )
            all_rows.append(metrics)

    csv_path = out_path / "benchmark_games.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(all_rows[0]).keys()))
        writer.writeheader()
        for row in all_rows:
            writer.writerow(asdict(row))

    summary: dict[str, dict[str, float]] = {}
    for cond in ("A_baseline", "B_aequisat"):
        subset = [r for r in all_rows if r.condition == cond]
        total_proposed = sum(r.deals_proposed for r in subset)
        total_turns = sum(r.turns_played for r in subset)
        summary[cond] = {
            "games": len(subset),
            "avg_turns": round(total_turns / len(subset), 2),
            "broker_adoption_rate": round(sum(r.deals_escrowed for r in subset) / max(1, total_proposed), 4),
            "betrayal_rate": round(sum(r.betrayals for r in subset) / max(1, total_proposed), 4),
            "oracle_utilization_rate": round(sum(r.oracle_queries for r in subset) / max(1, total_turns), 4),
            "avg_gini_final_sats": round(sum(r.gini_final_sats for r in subset) / len(subset), 4),
            "pot_conservation_rate": round(sum(1 for r in subset if r.total_table_pot_conserved) / len(subset), 4),
        }

    summary_path = out_path / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AequiSat Condition A vs B A/B benchmark.")
    parser.add_argument("--games", type=int, default=50, help="Games per condition (default: 50)")
    parser.add_argument("--seed", type=int, default=2026, help="Base RNG seed")
    parser.add_argument("--output-dir", type=str, default="output", help="Directory for CSV/JSON exports")
    args = parser.parse_args()

    result = run_benchmark(num_games_per_condition=args.games, base_seed=args.seed, output_dir=args.output_dir)
    print(json.dumps(result, indent=2))