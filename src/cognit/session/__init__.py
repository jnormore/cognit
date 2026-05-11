"""Session-level state persistence for cognit.

A session is identified by a ``namespace``. SSM state for all Mamba layers
is serialized to disk on session close and restored on session open. KV
caches are NOT persisted — they're regenerable from a recent context, and
their size grows linearly with context (vs Mamba state which is fixed).
"""
from cognit.session.session import Session
from cognit.session.store import SessionStore

__all__ = ["Session", "SessionStore"]
