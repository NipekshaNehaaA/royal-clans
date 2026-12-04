"""Deck cycle tracker for predicting the next card entering hand."""

from __future__ import annotations

from collections import deque
from typing import Optional


class CycleTracker:
    """Tracks an 8-card deck cycle to predict which card enters hand next."""

    def __init__(self, deck: list[str]) -> None:
        """Initialize with the 8-card deck list."""
        self.deck = list(deck)
        self._prev_hand: list[Optional[str]] = [None, None, None, None]
        self._offhand_queue: deque[str] = deque()

    def update(
        self,
        hand: list[Optional[str]],
        observed_next: Optional[str] = None,
    ) -> Optional[str]:
        """Update cycle state from current hand and return best next_card estimate."""
        in_hand = {c for c in hand if c is not None}
        if not self._offhand_queue and in_hand:
            remaining = [c for c in self.deck if c not in in_hand]
            if observed_next and observed_next in remaining:
                remaining.remove(observed_next)
                remaining.insert(0, observed_next)
            self._offhand_queue = deque(remaining)

        # Detect cards that just left hand (were played) and push to back of queue
        for prev_card in self._prev_hand:
            if prev_card is not None and prev_card not in in_hand:
                if prev_card in self._offhand_queue:
                    self._offhand_queue.remove(prev_card)
                self._offhand_queue.append(prev_card)

        # Remove cards that entered hand from the front/middle of off-hand queue
        for card in hand:
            if card is not None and card in self._offhand_queue:
                self._offhand_queue.remove(card)

        self._prev_hand = list(hand)

        if observed_next is not None:
            if observed_next in self._offhand_queue:
                self._offhand_queue.remove(observed_next)
            self._offhand_queue.appendleft(observed_next)
            return observed_next

        return self._offhand_queue[0] if self._offhand_queue else None
