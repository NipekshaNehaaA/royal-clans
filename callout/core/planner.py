"""Planner state machine: maps parsed Plans + GameState into Executor actions."""

from __future__ import annotations

import logging
import re
import time
from typing import Callable, Optional

from callout.arena.zones import ZoneMapper
from callout.control.executor import Executor
from callout.core.bus import EventBus
from callout.core.elixir_model import ElixirModel
from callout.core.metrics import LatencyTracker
from callout.core.models import Action, GameState, Plan, Play
from callout.core.queue import PlayQueue, QueuedPlay
from callout.core.veto import VetoWindow
from callout.nlp.confidence import is_low_confidence
from callout.nlp.parser import CommandParser, ControlCommand, ParseResult


logger = logging.getLogger("callout.planner")

CARD_COSTS: dict[str, int] = {
    "Hog Rider": 4,
    "Valkyrie": 4,
    "Fireball": 4,
    "The Log": 2,
    "Skeleton Army": 3,
    "Musketeer": 4,
    "Ice Spirit": 1,
    "Cannon": 3,
}

SPELL_CARDS: frozenset[str] = frozenset({"Fireball", "The Log"})


def _condition_met(condition: Optional[str], elixir: float) -> bool:
    """Evaluate a parsed condition string such as 'elixir>6' or 'elixir>=6'."""
    if not condition:
        return True
    m = re.match(r"^elixir(>=|>)(\d+(?:\.\d+)?)$", condition)
    if not m:
        return True
    op, val_str = m.group(1), m.group(2)
    threshold = float(val_str)
    if op == ">=":
        return elixir >= threshold
    return elixir > threshold


class Planner:
    """Executes player intent through a deterministic per-Play state machine."""

    def __init__(
        self,
        bus: EventBus,
        parser: CommandParser,
        mapper: ZoneMapper,
        executor: Executor,
        elixir_model: Optional[ElixirModel] = None,
        tracker: Optional[LatencyTracker] = None,
        veto_window_ms: int = 700,
        queue_expiry_s: float = 8.0,
        low_conf_threshold: float = 0.70,
        lexicon_checker: Optional[Callable[[str], tuple[bool, list[str]]]] = None,
    ) -> None:
        """Initialize the planner with bus, NLU, arena mapper, and executor."""
        self.bus = bus
        self.parser = parser
        self.mapper = mapper
        self.executor = executor
        self.elixir_model = elixir_model or ElixirModel()
        self.tracker = tracker or LatencyTracker(bus=bus)
        self.queue = PlayQueue(expiry_s=queue_expiry_s)
        self.veto = VetoWindow(window_ms=veto_window_ms)
        self.low_conf_threshold = low_conf_threshold
        self.lexicon_checker = lexicon_checker
        self.paused = False
        self.game_state = GameState()

    def update_game_state(
        self,
        state: GameState,
        now: Optional[float] = None,
    ) -> None:
        """Ingest the latest GameState and fuse elixir estimate."""
        self.game_state = state
        ts = now if now is not None else (state.t_frame if state.t_frame > 0 else None)
        self.elixir_model.update(
            vision_elixir=state.elixir,
            vision_confidence=state.elixir_confidence,
            now=ts,
        )

    def submit_text(
        self,
        text: str,
        stt_confidence: float = 1.0,
        now: Optional[float] = None,
    ) -> ParseResult:
        """Parse typed or transcribed text and enqueue plays or run controls."""
        ts = now if now is not None else time.perf_counter()
        result = self.parser.parse(text, stt_confidence=stt_confidence, t_speech_end=ts)

        if not result.ok:
            self.bus.publish(
                "warning",
                {"source": "nlp", "message": result.error or "Unrecognized command", "raw_text": text},
                t=ts,
            )
            return result

        if result.control is not None:
            self._handle_control(result.control, ts)
            return result

        assert result.plan is not None
        self._enqueue_plan(result.plan, ts)
        return result

    def _handle_control(self, cmd: ControlCommand, ts: float) -> None:
        if cmd.action == "cancel":
            cleared_q = self.queue.cancel_all()
            cleared_v = self.veto.veto_all()
            self.bus.publish(
                "planner.cancelled",
                {"count": len(cleared_q) + len(cleared_v)},
                t=ts,
            )
        elif cmd.action == "undo":
            removed = self.queue.undo_last()
            if removed is None:
                aborted = self.veto.veto_all()
                removed = aborted[-1] if aborted else None
            self.bus.publish(
                "planner.undone",
                {"play_id": removed.play_id if removed else None},
                t=ts,
            )
        elif cmd.action == "pause":
            self.paused = True
            self.bus.publish("planner.paused", {"paused": True}, t=ts)
        elif cmd.action == "resume":
            self.paused = False
            self.bus.publish("planner.paused", {"paused": False}, t=ts)
        elif cmd.action == "veto":
            aborted = self.veto.veto_all()
            self.bus.publish("planner.vetoed", {"count": len(aborted)}, t=ts)
        elif cmd.action == "add_alias":
            card = cmd.args["card"]
            alias = cmd.args["alias"]
            if self.lexicon_checker is not None:
                ok, oov = self.lexicon_checker(alias)
                if not ok:
                    self.bus.publish(
                        "warning",
                        {
                            "source": "nlp",
                            "message": f"Rejected alias '{alias}': not in Vosk lexicon ({', '.join(oov)})",
                        },
                        t=ts,
                    )
                    return
            self.parser.aliases.add_card_alias(alias, card, persist=True)
            self.bus.publish(
                "planner.alias_added",
                {"card": card, "alias": alias},
                t=ts,
            )

    def _enqueue_plan(self, plan: Plan, ts: float) -> None:
        self.tracker.stamp(plan.id, "parsed", t_perf=time.perf_counter())
        self.bus.publish(
            "command.created",
            {
                "plan_id": plan.id,
                "raw_text": plan.raw_text,
                "confidence": plan.confidence,
                "status": "parsed",
            },
            t=ts,
        )

        for idx, play in enumerate(plan.plays):
            item = QueuedPlay(
                play_id=f"{plan.id}-{idx}",
                plan_id=plan.id,
                play=play,
                created_at=ts,
                expires_at=ts + self.queue.expiry_s,
                t_speech_end=plan.t_speech_end,
            )
            if is_low_confidence(play.confidence, self.low_conf_threshold):
                self.veto.add(item, now=ts)
                self.bus.publish(
                    "planner.veto_window",
                    {"play_id": item.play_id, "card": play.card, "confidence": play.confidence},
                    t=ts,
                )
            else:
                item.state = "CHECK"
                self.queue.enqueue(item)

    def step(self, now: Optional[float] = None) -> list[Action]:
        """Advance the planner state machine once and return any fired Actions."""
        ts = now if now is not None else time.perf_counter()
        fired_actions: list[Action] = []

        for promoted in self.veto.pop_ready(now=ts):
            self.queue.enqueue(promoted)

        for exp in self.queue.prune_expired(now=ts):
            self.bus.publish(
                "command.status",
                {"plan_id": exp.plan_id, "play_id": exp.play_id, "status": "expired"},
                t=ts,
            )

        if self.paused:
            return fired_actions

        front = self.queue.peek()
        if front is None:
            return fired_actions

        play = front.play
        slot = self._find_hand_slot(play.card)
        if slot is None:
            if play.mode == "now_only":
                self.queue.pop_front()
                front.state = "FAILED"
                self.bus.publish(
                    "warning",
                    {"source": "planner", "message": f"{play.card} not in hand (now_only)"},
                    t=ts,
                )
                self.bus.publish(
                    "command.status",
                    {"plan_id": front.plan_id, "play_id": front.play_id, "status": "failed"},
                    t=ts,
                )
            else:
                front.state = "WAIT_FOR_CARD"
            return fired_actions

        cost = CARD_COSTS.get(play.card, 0)
        elixir = self.elixir_model.elixir
        if elixir < cost or not _condition_met(play.condition, elixir):
            if play.mode == "now_only":
                self.queue.pop_front()
                front.state = "FAILED"
                self.bus.publish(
                    "warning",
                    {
                        "source": "planner",
                        "message": f"Elixir/condition not met for {play.card} (now_only)",
                    },
                    t=ts,
                )
                self.bus.publish(
                    "command.status",
                    {"plan_id": front.plan_id, "play_id": front.play_id, "status": "failed"},
                    t=ts,
                )
            else:
                front.state = "WAIT_FOR_ELIXIR"
            return fired_actions

        self.tracker.stamp(front.plan_id, "checked", t_perf=ts)
        action = self._fire_play(front, slot, cost, ts)
        if action is not None:
            fired_actions.append(action)
        return fired_actions

    def _find_hand_slot(self, card_name: str) -> Optional[int]:
        for idx, slot_card in enumerate(self.game_state.hand):
            if slot_card == card_name:
                return idx
        return None

    def _fire_play(
        self,
        item: QueuedPlay,
        slot: int,
        cost: int,
        ts: float,
    ) -> Optional[Action]:
        item.state = "FIRE"
        is_spell = item.play.card in SPELL_CARDS
        try:
            item.state = "SELECT_CARD"
            self.executor.select_card(slot)
            px, py = self.mapper.zone_to_pixel(
                item.play.zone,
                offset=item.play.offset,
                is_spell=is_spell,
            )
            item.state = "TAP_ZONE"
            self.executor.tap(px, py)
        except Exception as exc:
            logger.warning("Tap failed for %s: %s", item.play_id, exc)
            if item.retries < 1:
                item.retries += 1
                return None
            self.queue.pop_front()
            item.state = "FAILED"
            self.bus.publish(
                "command.status",
                {"plan_id": item.plan_id, "play_id": item.play_id, "status": "failed"},
                t=ts,
            )
            return None

        self.queue.pop_front()
        item.state = "DONE"
        self.elixir_model.spend(cost)
        self.tracker.stamp(item.plan_id, "tapped", t_perf=time.perf_counter())

        action = Action(slot=slot, x=px, y=py, play_id=item.play_id)
        self.bus.publish(
            "planner.action",
            {"play_id": item.play_id, "slot": slot, "x": px, "y": py, "card": item.play.card},
            t=ts,
        )
        self.bus.publish(
            "command.status",
            {"plan_id": item.plan_id, "play_id": item.play_id, "status": "done"},
            t=ts,
        )
        return action
