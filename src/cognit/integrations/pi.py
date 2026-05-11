"""Integration with the Pi coding agent (https://github.com/earendil-works/pi).

Pi is an OpenAI-compatible terminal coding agent from earendil-works.
It reads provider configuration from two files in ``~/.pi/agent/``:

- ``models.json`` — provider definitions (baseUrl, api flavor, model list)
- ``settings.json`` — which provider/model is default

This module registers cognit as one of Pi's providers, optionally promotes
it to default, and (in the launcher flow) ensures a ``cognit serve``
instance is reachable before invoking ``pi``.

The protocol is OpenAI-compatible chat completions — no cognit-specific
extensions are needed for Pi to work. Marking turns for adapter training
still happens through cognit's native endpoints (or by re-invoking
``cognit chat`` directly).
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


PI_AGENT_DIR = Path.home() / ".pi" / "agent"
PROVIDER_NAME = "cognit"


def is_pi_installed() -> bool:
    """Return True if the ``pi`` binary is on PATH."""
    return shutil.which("pi") is not None


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Return True if something is already listening on ``host:port``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) == 0


def find_free_port(host: str = "127.0.0.1") -> int:
    """Ask the OS for a free port. Race-prone in theory but fine for our flow."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def probe_cognit_server(base_url: str, timeout: float = 1.0) -> bool:
    """Return True if a cognit server responds at ``base_url``.

    Distinguishes "cognit serve" from "something else on this port" by
    checking ``/models`` for entries with the ``cognit/`` prefix.
    """
    try:
        req = urllib.request.Request(f"{base_url}/models", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError):
        return False
    return any(
        m.get("id", "").startswith("cognit/")
        for m in data.get("data", [])
    )


def _load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    """Read JSON from ``path``, or return a copy of ``default`` if absent.

    Raises ``RuntimeError`` if the file exists but is malformed — silently
    overwriting a user's hand-edited config would be worse than failing.
    """
    if not path.exists():
        return dict(default)
    try:
        with open(path) as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"{path} is not valid JSON ({e}). Move it aside if you want "
            f"cognit to recreate it."
        ) from e


def _save_json(path: Path, data: dict[str, Any]) -> None:
    """Atomic write of ``data`` to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    tmp.replace(path)


def register_provider(
    *,
    base_url: str,
    model_id: str,
    make_default: bool,
    pi_dir: Path = PI_AGENT_DIR,
) -> tuple[Path, Path]:
    """Add cognit as a provider in Pi's models.json. Optionally make it default.

    Existing providers (e.g. ``ollama``) are preserved.

    Returns the paths to the two written files.
    """
    models_path = pi_dir / "models.json"
    settings_path = pi_dir / "settings.json"

    models = _load_json(models_path, default={"providers": {}})
    models.setdefault("providers", {})
    models["providers"][PROVIDER_NAME] = {
        "baseUrl": base_url,
        "api": "openai-completions",
        "apiKey": PROVIDER_NAME,
        "models": [{"id": model_id}],
    }
    _save_json(models_path, models)

    if make_default:
        settings = _load_json(settings_path, default={})
        settings["defaultProvider"] = PROVIDER_NAME
        settings["defaultModel"] = model_id
        _save_json(settings_path, settings)

    return models_path, settings_path


def ensure_server_running(
    *,
    port: int,
    host: str = "127.0.0.1",
    timeout_s: float = 90.0,
    log_path: Path | None = None,
    fallback_on_conflict: bool = False,
) -> tuple[int, subprocess.Popen | None]:
    """Make sure a cognit server is reachable on ``host:<port>``.

    Returns:
        ``(actual_port, None)`` if a cognit server is already running on
        the preferred port (we'll reuse it).
        ``(actual_port, Popen)`` if this call started a fresh one. Caller
        owns the Popen handle and is responsible for terminating it.

    If ``fallback_on_conflict`` is True and the preferred port is held by
    something other than a cognit server, falls back to an OS-allocated
    free port and starts the server there. ``actual_port`` may differ
    from the requested ``port`` in that case.

    Raises:
        ``RuntimeError`` if the port is held by a non-cognit process and
        ``fallback_on_conflict`` is False, or if a freshly-started server
        doesn't come up within ``timeout_s``.
    """
    base_url = f"http://{host}:{port}/v1"

    if probe_cognit_server(base_url):
        return port, None  # already up

    if is_port_in_use(port, host):
        if not fallback_on_conflict:
            raise RuntimeError(
                f"Port {port} is in use but isn't a cognit server. "
                f"Pick a different port with --port, or stop the conflicting process."
            )
        port = find_free_port(host)
        base_url = f"http://{host}:{port}/v1"

    # Start `cognit serve` ourselves. Log to file (if given) to keep the
    # terminal clean for Pi; otherwise inherit stderr so the user sees the
    # model load progress.
    cmd = [sys.executable, "-m", "cognit", "serve", "--host", host, "--port", str(port)]
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=log_file)
    else:
        proc = subprocess.Popen(cmd)

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"cognit serve exited before becoming ready (exit={proc.returncode})."
                + (f" See {log_path} for details." if log_path else "")
            )
        if probe_cognit_server(base_url):
            return port, proc
        time.sleep(1.0)

    proc.terminate()
    raise RuntimeError(
        f"cognit serve didn't come up in {timeout_s:.0f}s at {base_url}."
        + (f" See {log_path} for details." if log_path else "")
    )
