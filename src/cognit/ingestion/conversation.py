"""Conversation capture: queue session turns for LoRA training.

The flow:

1. During a session, the agent / user records each ``(prompt, response)``
   exchange via ``ConversationCapture.add_turn``. Turns start with mark
   ``"neutral"`` — recorded but not training-worthy.
2. Marks promote turns to training:

   - ``"positive"``: the response was good — train on ``(prompt, response)``.
   - ``"correction"``: the response was wrong — train on
     ``(prompt, correction)`` where ``correction`` is the user-supplied
     right answer.
   - ``"negative"``: the response was bad but we have no correction —
     do not train, just keep the record.

3. Out-of-band (typically between sessions), call ``train_pending(tuner)``
   to flush the queue: every trainable turn becomes a ``train_on_pairs``
   call on the supplied ``OnlineFineTuner``, then its mark transitions
   to ``"trained"`` so it isn't trained on twice.

State persists to a JSONL file on disk, so captures survive process
restarts. Each ``ConversationCapture`` corresponds to one queue file —
typically one per namespace, alongside the SessionStore.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal


TurnMark = Literal["neutral", "positive", "correction", "negative", "trained"]
_TRAINABLE: frozenset[TurnMark] = frozenset({"positive", "correction"})
_VALID_MARKS: frozenset[TurnMark] = frozenset(
    {"neutral", "positive", "correction", "negative", "trained"}
)


@dataclass
class Turn:
    """One captured (prompt, response) exchange plus its training mark."""

    id: str
    timestamp: str
    prompt: str
    response: str
    mark: TurnMark = "neutral"
    correction: str | None = None

    @classmethod
    def new(
        cls,
        prompt: str,
        response: str,
        mark: TurnMark = "neutral",
        correction: str | None = None,
    ) -> "Turn":
        return cls(
            id=uuid.uuid4().hex[:12],
            timestamp=datetime.now(timezone.utc).isoformat(),
            prompt=prompt,
            response=response,
            mark=mark,
            correction=correction,
        )

    def training_pair(self) -> tuple[str, str] | None:
        """Return ``(prompt, target)`` if this turn should be trained on."""
        if self.mark == "positive":
            return (self.prompt, self.response)
        if self.mark == "correction" and self.correction is not None:
            return (self.prompt, self.correction)
        return None


class ConversationCapture:
    """JSONL-backed queue of captured turns, with a training trigger."""

    def __init__(self, queue_path: str | Path):
        self.queue_path = Path(queue_path)
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        self._turns: list[Turn] = []
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not self.queue_path.exists():
            return
        with open(self.queue_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self._turns.append(Turn(**json.loads(line)))

    def _save(self) -> None:
        # Atomic write: temp file + rename.
        tmp = self.queue_path.with_suffix(self.queue_path.suffix + ".tmp")
        with open(tmp, "w") as f:
            for t in self._turns:
                f.write(json.dumps(asdict(t)) + "\n")
        tmp.replace(self.queue_path)

    # ------------------------------------------------------------------
    # Recording turns
    # ------------------------------------------------------------------

    def add_turn(
        self,
        prompt: str,
        response: str,
        mark: TurnMark = "neutral",
        correction: str | None = None,
    ) -> Turn:
        """Record a new turn. Returns the created ``Turn``."""
        self._validate_mark(mark)
        turn = Turn.new(prompt=prompt, response=response, mark=mark, correction=correction)
        self._turns.append(turn)
        self._save()
        return turn

    def mark_last(self, mark: TurnMark) -> None:
        """Update the mark on the most-recently-added turn."""
        if not self._turns:
            raise RuntimeError("no turns to mark")
        self._validate_mark(mark)
        self._turns[-1].mark = mark
        self._save()

    def correct_last(self, corrected_response: str) -> None:
        """Attach a correction to the last turn and mark it for training."""
        if not self._turns:
            raise RuntimeError("no turns to correct")
        self._turns[-1].correction = corrected_response
        self._turns[-1].mark = "correction"
        self._save()

    @staticmethod
    def _validate_mark(mark: str) -> None:
        if mark not in _VALID_MARKS:
            raise ValueError(
                f"invalid mark {mark!r}; valid: {sorted(_VALID_MARKS)}"
            )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def pending(self) -> list[Turn]:
        """Turns eligible for training (positive / correction marks)."""
        return [t for t in self._turns if t.mark in _TRAINABLE]

    def all_turns(self) -> list[Turn]:
        return list(self._turns)

    def __len__(self) -> int:
        return len(self._turns)

    # ------------------------------------------------------------------
    # Training trigger
    # ------------------------------------------------------------------

    def train_pending(
        self,
        tuner,
        n_steps_per_pass: int = 1,
        replay_size: int = 0,
    ) -> dict:
        """Flush pending turns through ``tuner``, marking each as trained.

        ``replay_size`` (catastrophic-forgetting protection): if > 0, also
        sample that many already-trained turns from the queue and mix them
        in alongside new ones. Replayed turns are NOT re-marked — they
        stay as "trained" — so they remain eligible for future replay.

        Combined with ``FineTuneConfig.regularization_strength``, this is
        the v1 protection against the adapter forgetting earlier patterns
        as new ones are absorbed.
        """
        pending = self.pending()
        if not pending and replay_size <= 0:
            return {"trained": 0, "replayed": 0, "skipped": 0, "loss": 0.0, "tokens": 0}

        pairs: list[tuple[str, str]] = []
        usable: list[Turn] = []
        for t in pending:
            pair = t.training_pair()
            if pair is not None:
                pairs.append(pair)
                usable.append(t)

        replay_pairs: list[tuple[str, str]] = []
        if replay_size > 0:
            replay_pairs = self._sample_replay(replay_size)

        all_pairs = pairs + replay_pairs
        if not all_pairs:
            return {"trained": 0, "replayed": 0, "skipped": len(pending),
                    "loss": 0.0, "tokens": 0}

        metrics = tuner.train_on_pairs(all_pairs, n_steps=n_steps_per_pass)
        for t in usable:
            t.mark = "trained"
        self._save()
        return {
            "trained": len(usable),
            "replayed": len(replay_pairs),
            "skipped": len(pending) - len(usable),
            "loss": metrics["loss"],
            "tokens": metrics["tokens"],
        }

    def _sample_replay(self, n: int) -> list[tuple[str, str]]:
        """Sample up to ``n`` already-trained turns for replay.

        Pairs are reconstructed from the turn's stored fields: corrections
        take priority (that's what was actually trained on), otherwise the
        response. We can't fully recover the training mark history after
        the fact, so we rely on the presence of ``correction`` as the
        signal that this turn was trained as a (prompt, correction) pair.
        """
        import random
        trained = [t for t in self._turns if t.mark == "trained"]
        if not trained:
            return []
        sampled = random.sample(trained, min(n, len(trained)))
        pairs: list[tuple[str, str]] = []
        for t in sampled:
            if t.correction is not None:
                pairs.append((t.prompt, t.correction))
            elif t.response:
                pairs.append((t.prompt, t.response))
        return pairs

    def clear(self) -> None:
        """Wipe the queue (file + in-memory state)."""
        self._turns = []
        if self.queue_path.exists():
            self.queue_path.unlink()
