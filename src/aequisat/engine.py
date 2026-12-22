"""Deterministic So Long Sucker rules engine with 56-sat split-pot accounting (Version 1.1)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from aequisat.crypto import KeyPair
from aequisat.schemas import (
    ChipColor,
    SignedAgentRequest,
    SignedEventAttestation,
    TurnPhase,
)

CHIPS_PER_PLAYER = 7
CHIP_VALUE_SATS = 1
SURVIVOR_CONTRIBUTION_SATS = 7
BUY_IN_SATS = CHIPS_PER_PLAYER * CHIP_VALUE_SATS + SURVIVOR_CONTRIBUTION_SATS  # 14 sats
TOTAL_POT_SATS = BUY_IN_SATS * 4  # 56 sats

NEGOTIATION_ACTIONS = frozenset(
    {"chat", "propose_escrow_deal", "accept_escrow_deal", "reject_escrow_deal", "query_oracle"}
)
EXECUTION_ACTIONS = frozenset({"play_chip", "kill_prisoner", "transfer_prisoner"})


class EngineError(Exception):
    """Base error for illegal moves, auth failures, or phase violations."""


class AuthError(EngineError):
    """Raised on invalid signature, wrong game_id/turn_id, or replayed nonce."""


class IllegalMoveError(EngineError):
    """Raised when a board action violates So Long Sucker rules."""


@dataclass
class PlayerState:
    pubkey: str
    color: ChipColor
    hand: list[ChipColor] = field(default_factory=list)
    alive: bool = True
    payout_sats: int = 0
    last_nonce: int = 0


class SoLongSuckerEngine:
    """Deterministic 4-player So Long Sucker engine with Signed Event Attestations."""

    def __init__(
        self,
        game_id: str,
        player_pubkeys: dict[ChipColor, str],
        engine_keypair: KeyPair | None = None,
        max_negotiation_rounds: int = 8,
    ) -> None:
        if set(player_pubkeys.keys()) != set(ChipColor):
            raise EngineError("Exactly 4 players (RED, BLUE, GREEN, YELLOW) are required.")
        if len(set(player_pubkeys.values())) != 4:
            raise EngineError("All 4 players must have distinct public keys.")

        self.game_id = game_id
        self.engine_keypair = engine_keypair or KeyPair()
        self.max_negotiation_rounds = max_negotiation_rounds

        self.turn_order: list[str] = [
            player_pubkeys[ChipColor.RED],
            player_pubkeys[ChipColor.BLUE],
            player_pubkeys[ChipColor.GREEN],
            player_pubkeys[ChipColor.YELLOW],
        ]
        self.players: dict[str, PlayerState] = {
            pubkey: PlayerState(
                pubkey=pubkey,
                color=color,
                hand=[color] * CHIPS_PER_PLAYER,
            )
            for color, pubkey in player_pubkeys.items()
        }
        self.color_to_pubkey: dict[ChipColor, str] = dict(player_pubkeys)

        # Board & pot state
        self.piles: list[list[ChipColor]] = []
        self.chip_reserve_sats: int = 4 * CHIPS_PER_PLAYER * CHIP_VALUE_SATS  # 28 sats
        self.survivor_pool_sats: int = 4 * SURVIVOR_CONTRIBUTION_SATS  # 28 sats

        # Turn state machine
        self.turn_id: int = 1
        self.phase: TurnPhase = TurnPhase.NEGOTIATION
        self.negotiation_count: int = 0
        self.active_player_pubkey: str = self.turn_order[0]
        self.game_over: bool = False
        self.winner_pubkey: str | None = None

        self.negotiation_log: list[SignedAgentRequest] = []
        self.attestations: list[SignedEventAttestation] = []
        self._event_seq: int = 0

    # --- Inspection & Conservation Helpers ---

    @property
    def engine_pubkey(self) -> str:
        return self.engine_keypair.pubkey_hex

    def alive_pubkeys(self) -> list[str]:
        return [pk for pk in self.turn_order if self.players[pk].alive]

    def total_accounted_sats(self) -> int:
        """Must always equal TOTAL_POT_SATS (56)."""
        paid_out = sum(p.payout_sats for p in self.players.values())
        return self.chip_reserve_sats + self.survivor_pool_sats + paid_out

    def close_negotiation(self) -> None:
        """Advance current turn from NEGOTIATION to EXECUTION."""
        if self.game_over:
            raise EngineError("Game is already over.")
        if self.phase != TurnPhase.NEGOTIATION:
            raise EngineError("Turn is already in EXECUTION phase.")
        self.phase = TurnPhase.EXECUTION

    # --- Core Authenticated Entrypoint ---

    def submit_request(self, req: SignedAgentRequest) -> list[SignedEventAttestation]:
        """Validate signature/nonce and process a Phase 1 or Phase 2 agent request."""
        if self.game_over:
            raise EngineError("Game is already over.")
        if req.game_id != self.game_id:
            raise AuthError(f"Wrong game_id: expected {self.game_id}, got {req.game_id}.")
        if req.turn_id != self.turn_id:
            raise AuthError(f"Wrong turn_id: expected {self.turn_id}, got {req.turn_id}.")
        if req.phase != self.phase:
            raise EngineError(f"Wrong phase: expected {self.phase.value}, got {req.phase.value}.")
        if req.agent_pubkey not in self.players:
            raise AuthError("Unknown agent_pubkey.")

        player = self.players[req.agent_pubkey]
        if not player.alive:
            raise IllegalMoveError("Eliminated players cannot submit actions.")
        if req.nonce <= player.last_nonce:
            raise AuthError(f"Replay detected: nonce {req.nonce} <= last_nonce {player.last_nonce}.")
        if not req.verify():
            raise AuthError("Invalid secp256k1 signature on SignedAgentRequest.")

        player.last_nonce = req.nonce

        if self.phase == TurnPhase.NEGOTIATION:
            if req.action.type not in NEGOTIATION_ACTIONS:
                raise IllegalMoveError(f"Action '{req.action.type}' not allowed in NEGOTIATION phase.")
            self.negotiation_log.append(req)
            self.negotiation_count += 1
            if self.negotiation_count >= self.max_negotiation_rounds:
                self.phase = TurnPhase.EXECUTION
            return []

        # Phase 2: EXECUTION
        if req.agent_pubkey != self.active_player_pubkey:
            raise IllegalMoveError("Only the active player may submit an EXECUTION move.")
        if req.action.type not in EXECUTION_ACTIONS:
            raise IllegalMoveError(f"Action '{req.action.type}' not allowed in EXECUTION phase.")

        emitted: list[SignedEventAttestation] = []
        if req.action.type == "play_chip":
            next_pk = self._execute_play_chip(player, req, emitted)
        elif req.action.type == "kill_prisoner":
            self._execute_kill_prisoner(player, req, emitted)
            next_pk = self._default_next_player(player.pubkey)
        else:  # transfer_prisoner
            self._execute_transfer_prisoner(player, req, emitted)
            next_pk = self._default_next_player(player.pubkey)

        self._advance_turn(next_pk, emitted)
        self.attestations.extend(emitted)
        return emitted

    # --- Phase 2 Execution Rules ---

    def _execute_play_chip(
        self,
        player: PlayerState,
        req: SignedAgentRequest,
        emitted: list[SignedEventAttestation],
    ) -> str:
        color = req.action.chip_color
        if color is None or color not in player.hand:
            raise IllegalMoveError("Active player does not hold the specified chip_color.")

        pile_idx = req.action.pile_index
        if pile_idx is None:
            self.piles.append([])
            pile_idx = len(self.piles) - 1
        elif pile_idx < 0 or pile_idx >= len(self.piles):
            raise IllegalMoveError(f"Invalid pile_index: {pile_idx}.")

        player.hand.remove(color)
        pile = self.piles[pile_idx]
        pile.append(color)

        emitted.append(
            self._emit_attestation(
                action_type="play_chip",
                actor_pubkey=player.pubkey,
                target_pubkey=None,
                asset=f"chip_{color.value}",
            )
        )

        # Capture check: two consecutive chips of the same color on top of the pile
        if len(pile) >= 2 and pile[-1] == pile[-2]:
            matched_color = pile[-1]
            owner_pk = self.color_to_pubkey[matched_color]
            owner = self.players[owner_pk]
            captured_pile = self.piles.pop(pile_idx)

            if owner.alive:
                # Owner kills 1 chip (paid 1 sat immediately) and takes the rest as hand/prisoners
                captured_pile.pop()
                self._pay_from_chip_reserve(owner, CHIP_VALUE_SATS)
                owner.hand.extend(captured_pile)
                return owner.pubkey

            # Eliminated player's color: entire stack is cleared; active player gets 1 sat per chip
            self._pay_from_chip_reserve(player, len(captured_pile) * CHIP_VALUE_SATS)
            return self._default_next_player(player.pubkey)

        # Normal next-player selection
        alive_colors = {self.players[pk].color for pk in self.alive_pubkeys()}
        pile_colors = set(pile)
        missing_colors = alive_colors - pile_colors

        if missing_colors:
            requested_next = req.action.next_player_pubkey
            if requested_next and requested_next in self.players:
                cand = self.players[requested_next]
                if cand.alive and cand.color in missing_colors:
                    return cand.pubkey
            for pk in self.alive_pubkeys():
                if self.players[pk].color in missing_colors:
                    return pk

        # All alive colors are in the pile: deepest (first from bottom) alive color goes next
        for c in pile:
            pk = self.color_to_pubkey[c]
            if self.players[pk].alive:
                return pk
        return self._default_next_player(player.pubkey)

    def _execute_kill_prisoner(
        self,
        player: PlayerState,
        req: SignedAgentRequest,
        emitted: list[SignedEventAttestation],
    ) -> None:
        color = req.action.chip_color
        if color is None or color not in player.hand:
            raise IllegalMoveError("Active player does not hold the specified chip_color.")
        if color == player.color:
            raise IllegalMoveError("Players cannot kill their own color chip.")

        player.hand.remove(color)
        self._pay_from_chip_reserve(player, CHIP_VALUE_SATS)
        emitted.append(
            self._emit_attestation(
                action_type="kill_prisoner",
                actor_pubkey=player.pubkey,
                target_pubkey=self.color_to_pubkey[color],
                asset=f"chip_{color.value}",
            )
        )

    def _execute_transfer_prisoner(
        self,
        player: PlayerState,
        req: SignedAgentRequest,
        emitted: list[SignedEventAttestation],
    ) -> None:
        color = req.action.chip_color
        target_pk = req.action.target_pubkey
        if color is None or color not in player.hand:
            raise IllegalMoveError("Active player does not hold the specified chip_color.")
        if target_pk is None or target_pk not in self.players or target_pk == player.pubkey:
            raise IllegalMoveError("Invalid target_pubkey for transfer_prisoner.")
        target = self.players[target_pk]
        if not target.alive:
            raise IllegalMoveError("Cannot transfer a chip to an eliminated player.")

        player.hand.remove(color)
        target.hand.append(color)
        emitted.append(
            self._emit_attestation(
                action_type="transfer_prisoner",
                actor_pubkey=player.pubkey,
                target_pubkey=target.pubkey,
                asset=f"chip_{color.value}",
            )
        )

    # --- Turn Advancement, Elimination & Settlement ---

    def _advance_turn(self, next_pk: str, emitted: list[SignedEventAttestation]) -> None:
        # Eliminate any player whose turn it is with 0 chips in hand
        candidate = next_pk
        while True:
            alive = self.alive_pubkeys()
            if len(alive) == 1:
                self._finalize_game(alive[0], emitted)
                return

            if not self.players[candidate].alive:
                candidate = self._default_next_player(candidate)
                continue

            if len(self.players[candidate].hand) == 0:
                self.players[candidate].alive = False
                emitted.append(
                    self._emit_attestation(
                        action_type="player_eliminated",
                        actor_pubkey=candidate,
                        target_pubkey=None,
                        asset=f"color_{self.players[candidate].color.value}",
                    )
                )
                candidate = self._default_next_player(candidate)
                continue

            break

        self.active_player_pubkey = candidate
        self.turn_id += 1
        self.phase = TurnPhase.NEGOTIATION
        self.negotiation_count = 0

    def _finalize_game(self, winner_pk: str, emitted: list[SignedEventAttestation]) -> None:
        winner = self.players[winner_pk]
        # Winner redeems all remaining surviving chips + the 28-sat Survivor Pool
        winner.payout_sats += self.chip_reserve_sats + self.survivor_pool_sats
        self.chip_reserve_sats = 0
        self.survivor_pool_sats = 0
        self.game_over = True
        self.winner_pubkey = winner_pk
        emitted.append(
            self._emit_attestation(
                action_type="game_over",
                actor_pubkey=winner_pk,
                target_pubkey=None,
                asset=f"payout_{winner.payout_sats}_sats",
            )
        )

    def _pay_from_chip_reserve(self, player: PlayerState, amount_sats: int) -> None:
        if amount_sats > self.chip_reserve_sats:
            raise EngineError("Chip reserve underflow.")
        self.chip_reserve_sats -= amount_sats
        player.payout_sats += amount_sats

    def _default_next_player(self, current_pk: str) -> str:
        idx = self.turn_order.index(current_pk)
        for offset in range(1, 5):
            cand = self.turn_order[(idx + offset) % 4]
            if self.players[cand].alive:
                return cand
        return current_pk

    def _emit_attestation(
        self,
        action_type: str,
        actor_pubkey: str,
        target_pubkey: str | None,
        asset: str | None,
    ) -> SignedEventAttestation:
        self._event_seq += 1
        raw = {
            "event_id": f"evt-{self.game_id}-{self.turn_id:02d}-{self._event_seq:02d}",
            "game_id": self.game_id,
            "turn_id": self.turn_id,
            "action_type": action_type,
            "actor_pubkey": actor_pubkey,
            "target_pubkey": target_pubkey,
            "asset": asset,
            "timestamp": int(time.time()),
            "engine_pubkey": self.engine_pubkey,
        }
        raw["engine_signature"] = self.engine_keypair.sign_payload(raw)
        return SignedEventAttestation(**raw)