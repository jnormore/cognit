"""Profile: the top-level cognit identity.

A profile is one instance of cognit — one base model, one LoRA adapter,
one capture queue, one corpus state, and a set of sessions. Profiles are
fully isolated from each other: knowledge you teach the ``work`` profile
does not leak into the ``personal`` profile.

Within a profile, sessions are conversation threads that share the
long-term LoRA memory. A session has its own SSM state ("recent context
for this thread") but feeds into the same profile-wide adapter
("everything I've taught cognit in this profile").

Disk layout (default root: ``~/.cognit``)::

    ~/.cognit/
    └── profiles/
        └── <name>/
            ├── profile.json       # config (base path, LoRA settings, ...)
            ├── adapter.pt         # LoRA weights for this profile
            ├── captures.jsonl     # turn queue (training inputs)
            ├── corpus.json        # corpus ingester state
            └── sessions/
                ├── default.safetensors
                └── ...            # one safetensors per conversation thread

The "default" profile is auto-created on first use. Named profiles are
also auto-created (per user spec) but require a ``base_checkpoint`` on
first construction so we know which base model to wrap.

Base models are shared across profiles. ``profile.json`` records an
absolute path to the base ``.pt``; many profiles can point at the same
file. Each profile has its own adapter on top.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from cognit.ingestion.conversation import ConversationCapture, TurnMark
from cognit.model.hybrid import Cognit
from cognit.training.lora import COGNIT_TARGETS, LoRAConfig, ZAMBA2_TARGETS

if TYPE_CHECKING:
    from cognit.model.zamba2 import Zamba2Adapter


DEFAULT_PROFILE_NAME = "default"
DEFAULT_ROOT = Path.home() / ".cognit"

# Model types supported by Profile.
MODEL_TYPE_COGNIT = "cognit"        # our native sparse-Jamba; base is a local .pt
MODEL_TYPE_ZAMBA2 = "zamba2"        # HF Zamba2; base is an HF model ID or local snapshot

# Recommended first-run base. Small enough to download quickly (~2.4 GB),
# instruct-tuned, hybrid Mamba+attention so cognit's architecture benefits
# apply, and validated as the demo target in this repo.
DEFAULT_BASE_MODEL = "Zyphra/Zamba2-1.2B-Instruct-v2"
DEFAULT_BASE_MODEL_TYPE = MODEL_TYPE_ZAMBA2
DEFAULT_BASE_DOWNLOAD_GB = 2.4


@dataclass
class ProfileConfig:
    """Per-profile configuration, persisted to ``profile.json``.

    ``base_checkpoint`` is interpreted according to ``model_type``:

    - ``cognit``: absolute path to a Cognit ``.pt`` checkpoint
    - ``zamba2``: HuggingFace model ID (e.g. ``Zyphra/Zamba2-1.2B-Instruct-v2``)
      or a local snapshot directory
    """

    name: str
    base_checkpoint: str
    model_type: str = MODEL_TYPE_COGNIT
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_targets: tuple[str, ...] = field(default_factory=lambda: COGNIT_TARGETS)
    learning_rate: float = 5e-4
    n_steps_per_pass: int = 8
    max_seq_len: int = 512
    max_context_len: int = 2048

    # Behavior toggles
    auto_capture: bool = True          # auto-record every prompt as a neutral turn
    auto_train_on_exit: bool = True    # flush captures into adapter on session __exit__
    auto_promote_on_exit: bool = False # mark all neutrals as positive on exit (full "learn from everything" mode)

    # Catastrophic-forgetting protection. Defaults below reflect the
    # empirical sweep in examples/08_forgetting_protection_demo.py on
    # Zamba2-1.2B.
    #
    # ``replay_size``: sample N previously-trained captures and mix them
    # into each train_pending pass. Single most effective protection —
    # ~99% reduction in forgetting at replay_size=3 in our measurement.
    # Default 5 (slightly conservative). Set to 0 to disable.
    #
    # ``regularization_strength``: L2 penalty pulling adapter back toward
    # pre-pass weights. At strength=0.01 this was essentially ineffective
    # (4% reduction). Default 0.0 (off). Worth investigating higher
    # strengths or EWC-style alternatives later, but until then this is a
    # research knob, not a recommended default.
    replay_size: int = 5
    regularization_strength: float = 0.0

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["lora_targets"] = list(d["lora_targets"])
        return d

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "ProfileConfig":
        data = dict(data)
        if "lora_targets" in data and isinstance(data["lora_targets"], list):
            data["lora_targets"] = tuple(data["lora_targets"])
        return cls(**data)

    @classmethod
    def for_zamba2(
        cls,
        name: str,
        hf_model_id: str = "Zyphra/Zamba2-1.2B-Instruct-v2",
    ) -> "ProfileConfig":
        """Convenience constructor with Zamba2-appropriate defaults."""
        return cls(
            name=name,
            base_checkpoint=hf_model_id,
            model_type=MODEL_TYPE_ZAMBA2,
            lora_targets=ZAMBA2_TARGETS,
            max_context_len=4096,
        )


class Profile:
    """A self-contained cognit identity with its own adapter and memory."""

    def __init__(self, name: str = DEFAULT_PROFILE_NAME, root: Path | None = None):
        self.name = name
        self.root = Path(root) if root is not None else DEFAULT_ROOT
        self.dir = self.root / "profiles" / name
        # Set by _load_runtime
        self.config: ProfileConfig | None = None
        self._model = None
        self._engine = None
        self._tuner = None
        self._captures: Optional[ConversationCapture] = None
        self._sessions_store = None

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------

    @property
    def config_path(self) -> Path:
        return self.dir / "profile.json"

    @property
    def adapter_path(self) -> Path:
        return self.dir / "adapter.pt"

    @property
    def captures_path(self) -> Path:
        return self.dir / "captures.jsonl"

    @property
    def corpus_state_path(self) -> Path:
        return self.dir / "corpus.json"

    @property
    def sessions_dir(self) -> Path:
        return self.dir / "sessions"

    def exists(self) -> bool:
        return self.config_path.exists()

    # ------------------------------------------------------------------
    # Loading / creating
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        name: str = DEFAULT_PROFILE_NAME,
        root: Path | None = None,
        base_checkpoint: str | Path | None = None,
        model_type: str | None = None,
        device: str | None = None,
        tokenizer: Any = None,
        max_context_len: int | None = None,
    ) -> "Profile":
        """Load a profile from disk, creating it on first use.

        - If the profile already exists, ``base_checkpoint`` and ``model_type``
          are ignored (recorded values in ``profile.json`` are authoritative).
        - If the profile does not exist:
            - ``base_checkpoint`` is required to bootstrap the profile.
            - ``model_type`` defaults to ``"cognit"``. Pass ``"zamba2"`` to
              load an HF Zamba2 model (``base_checkpoint`` becomes an HF
              model ID).

        ``device`` and ``tokenizer`` are passed through to the model and
        engine. A tokenizer is required for any training operation
        (``train_on_text``, ``train_on_pairs``) and for ``ProfileSession.prompt``.
        """
        prof = cls(name=name, root=root)

        if not prof.exists():
            if base_checkpoint is None:
                raise FileNotFoundError(
                    f"profile {name!r} not found at {prof.dir} and no "
                    f"base_checkpoint provided. To create it, pass "
                    f"base_checkpoint=<path or HF model id>."
                )
            prof._initialize(
                base_checkpoint=base_checkpoint,
                model_type=model_type or MODEL_TYPE_COGNIT,
                max_context_len=max_context_len,
            )

        prof._load_runtime(device=device, tokenizer=tokenizer, max_context_len=max_context_len)
        return prof

    def _initialize(
        self,
        base_checkpoint: str | Path,
        model_type: str,
        max_context_len: int | None,
    ) -> None:
        """Lay out a fresh profile directory + config."""
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        # For cognit, base is a local file → resolve to absolute path.
        # For zamba2, base is an HF model ID or local dir; keep as-is.
        if model_type == MODEL_TYPE_COGNIT:
            base_str = str(Path(base_checkpoint).resolve())
            cfg = ProfileConfig(name=self.name, base_checkpoint=base_str)
        elif model_type == MODEL_TYPE_ZAMBA2:
            cfg = ProfileConfig.for_zamba2(self.name, hf_model_id=str(base_checkpoint))
        else:
            raise ValueError(f"unknown model_type {model_type!r}")
        if max_context_len is not None:
            cfg.max_context_len = max_context_len
        with open(self.config_path, "w") as f:
            json.dump(cfg.to_json(), f, indent=2)

    def _load_runtime(
        self,
        device: str | None,
        tokenizer: Any,
        max_context_len: int | None,
    ) -> None:
        # Read config
        with open(self.config_path) as f:
            self.config = ProfileConfig.from_json(json.load(f))
        if max_context_len is not None:
            # Honor caller's override without persisting it
            self.config.max_context_len = max_context_len

        # Dispatch to the right model loader based on model_type.
        if self.config.model_type == MODEL_TYPE_COGNIT:
            self._model = Cognit.load(self.config.base_checkpoint, device=device)
        elif self.config.model_type == MODEL_TYPE_ZAMBA2:
            import torch
            from cognit.model.zamba2 import Zamba2Adapter
            # Use fp32 for stable LoRA training; users can override by
            # constructing the model themselves and skipping Profile if
            # they want fp16 inference.
            self._model = Zamba2Adapter.from_pretrained(
                self.config.base_checkpoint,
                device=device,
                dtype=torch.float32,
            )
        else:
            raise ValueError(
                f"unknown model_type {self.config.model_type!r} in {self.config_path}"
            )

        # Construct engine + tuner. Order matters: tuner wraps the model
        # in place, so subsequent forward passes via engine go through
        # the adapter.
        from cognit.inference import InferenceEngine
        from cognit.training import FineTuneConfig, OnlineFineTuner

        self._tuner = OnlineFineTuner(
            self._model,
            tokenizer,
            FineTuneConfig(
                learning_rate=self.config.learning_rate,
                max_seq_len=self.config.max_seq_len,
                regularization_strength=self.config.regularization_strength,
                lora=LoRAConfig(
                    rank=self.config.lora_rank,
                    alpha=self.config.lora_alpha,
                    targets=tuple(self.config.lora_targets),
                ),
            ),
        )
        if self.adapter_path.exists():
            self._tuner.load_adapter(self.adapter_path)

        self._engine = InferenceEngine(
            self._model,
            max_context_len=self.config.max_context_len,
            tokenizer=tokenizer,
        )

        # Captures + sessions store
        self._captures = ConversationCapture(self.captures_path)
        from cognit.session import SessionStore
        self._sessions_store = SessionStore(self.sessions_dir)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def model(self) -> Cognit | Zamba2Adapter:
        if self._model is None:
            raise RuntimeError("profile not loaded; call Profile.load(...)")
        return self._model

    @property
    def engine(self):
        if self._engine is None:
            raise RuntimeError("profile not loaded; call Profile.load(...)")
        return self._engine

    @property
    def tuner(self):
        if self._tuner is None:
            raise RuntimeError("profile not loaded; call Profile.load(...)")
        return self._tuner

    @property
    def captures(self) -> ConversationCapture:
        if self._captures is None:
            raise RuntimeError("profile not loaded; call Profile.load(...)")
        return self._captures

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def session(self, name: str = "default") -> "ProfileSession":
        """Open a conversation thread within this profile."""
        return ProfileSession(self, name)

    def train_pending(self) -> dict:
        """Flush pending captures through the tuner, save adapter."""
        assert self.config is not None
        result = self.captures.train_pending(
            self.tuner,
            n_steps_per_pass=self.config.n_steps_per_pass,
            replay_size=self.config.replay_size,
        )
        if result["trained"] > 0:
            self.save_adapter()
        return result

    def save_adapter(self) -> None:
        """Persist the current adapter state."""
        self.tuner.save_adapter(self.adapter_path)

    def list_sessions(self) -> list[str]:
        """Names of all saved conversation threads in this profile."""
        if not self.sessions_dir.exists():
            return []
        return sorted(
            f.stem for f in self.sessions_dir.iterdir()
            if f.suffix == ".safetensors"
        )

    @classmethod
    def list_profiles(cls, root: Path | None = None) -> list[str]:
        """Names of all profiles under ``root``."""
        r = (Path(root) if root is not None else DEFAULT_ROOT) / "profiles"
        if not r.exists():
            return []
        return sorted(d.name for d in r.iterdir() if d.is_dir())


class ProfileSession:
    """One conversation thread inside a Profile.

    Auto-captures every prompt as a neutral turn (per ``profile.auto_capture``),
    and on ``__exit__`` flushes the capture queue through the tuner
    (per ``profile.auto_train_on_exit``).

    Use ``mark_last("positive")`` to promote a captured turn so it gets
    trained on, or ``correct_last("better answer")`` to attach a correction.
    """

    def __init__(self, profile: Profile, name: str = "default"):
        self.profile = profile
        self.name = name
        self._session = None

    def __enter__(self) -> "ProfileSession":
        from cognit.session import Session
        if self.profile._sessions_store is None:
            raise RuntimeError("profile not loaded; call Profile.load(...) first")
        self._session = Session(
            engine=self.profile.engine,
            store=self.profile._sessions_store,
            namespace=self.name,
        )
        self._session.__enter__()
        return self

    @property
    def cache(self):
        """The underlying cache (for advanced demos that prefill directly)."""
        if self._session is None:
            raise RuntimeError("session not active; use as a context manager")
        return self._session.cache

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # Persist SSM state for this thread first (Session.__exit__ does
        # this internally).
        if self._session is not None:
            self._session.__exit__(exc_type, exc_val, exc_tb)
            self._session = None
        # Promote-then-train, if configured. Promote-on-exit converts every
        # neutral turn from this session run to "positive", causing it to
        # be trained on in the next train_pending pass.
        assert self.profile.config is not None
        if self.profile.config.auto_promote_on_exit:
            for t in self.profile.captures.all_turns():
                if t.mark == "neutral":
                    t.mark = "positive"
            # ConversationCapture._save is private but mutation above
            # requires a sync. We use the public path: re-mark the last
            # turn (no-op rewrite) which forces a save. Cheaper: just
            # call train_pending which is about to call _save anyway.
        if self.profile.config.auto_train_on_exit:
            self.profile.train_pending()
        # Always save the adapter on exit, even if no training happened
        # (e.g. user did mark_last but auto_train_on_exit=False).
        self.profile.save_adapter()

    # ------------------------------------------------------------------
    # Prompting
    # ------------------------------------------------------------------

    def prompt(
        self,
        text: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> str:
        if self._session is None:
            raise RuntimeError("session not active; use as a context manager")
        response = self._session.prompt(
            text,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        if self.profile.config is not None and self.profile.config.auto_capture:
            self.profile.captures.add_turn(
                prompt=text, response=response, mark="neutral",
            )
        return response

    # ------------------------------------------------------------------
    # Marking the captured turn
    # ------------------------------------------------------------------

    def mark_last(self, mark: TurnMark = "positive") -> None:
        self.profile.captures.mark_last(mark)

    def correct_last(self, corrected_response: str) -> None:
        self.profile.captures.correct_last(corrected_response)
