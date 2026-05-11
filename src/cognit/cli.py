"""Cognit command-line interface.

Subcommands::

    cognit generate "prompt"
    cognit chat
        Generation / interactive REPL using the default profile.
        First run requires ``--base PATH`` to bootstrap the profile.

    cognit --profile NAME generate "prompt"
    cognit --profile NAME chat --session NAME
        Use a specific named profile (== an isolated cognit identity),
        optionally with a named conversation thread.

    cognit profile list
    cognit profile show NAME
    cognit profile new NAME --base PATH
        Manage profiles. The "default" profile is auto-created on first
        ``generate`` / ``chat`` run if you pass ``--base``.

Layout: profiles live under ``~/.cognit/profiles/<name>/`` by default,
overridable with ``--root PATH``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch

from cognit.profile import DEFAULT_PROFILE_NAME, DEFAULT_ROOT, Profile
from cognit.profile.profile import (
    DEFAULT_BASE_DOWNLOAD_GB,
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_MODEL_TYPE,
    MODEL_TYPE_COGNIT,
    MODEL_TYPE_ZAMBA2,
)


def _confirm_first_run_setup(assume_yes: bool = False) -> bool:
    """Prompt the user to set up the default profile with the recommended base.

    Returns True if the user confirms (or ``assume_yes`` is True). Returns
    False if the user declines or stdin is not a TTY (don't surprise
    non-interactive callers with a multi-GB download).
    """
    print(
        f"\nFirst run — cognit needs a base model.\n"
        f"\n"
        f"  Recommended:  {DEFAULT_BASE_MODEL}\n"
        f"  Size:         ~{DEFAULT_BASE_DOWNLOAD_GB} GB (downloaded from HuggingFace, cached after)\n"
        f"  Type:         {DEFAULT_BASE_MODEL_TYPE} (hybrid Mamba+attention)\n",
        file=sys.stderr,
    )
    if assume_yes:
        print("Auto-confirmed by --yes; proceeding.", file=sys.stderr)
        return True
    if not sys.stdin.isatty():
        print(
            "Non-interactive run (no TTY). Re-run with --yes to auto-confirm, "
            "or use `cognit init` explicitly.",
            file=sys.stderr,
        )
        return False
    try:
        ans = input("Continue? [Y/n] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        return False
    return ans in ("", "y", "yes")


def _discover_default_base(root: Path | None) -> Path | None:
    """Look for a base checkpoint in conventional locations.

    Checks ``<root>/base/default.pt`` (and the symlink target if it's a
    symlink). Returns the resolved path if found, ``None`` otherwise.
    """
    r = Path(root) if root is not None else DEFAULT_ROOT
    candidate = r / "base" / "default.pt"
    if candidate.exists():
        return candidate.resolve()
    return None


def _resolve_device(arg: str) -> str:
    if arg == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return arg


def _load_profile(args) -> Profile:
    from transformers import AutoTokenizer

    device = _resolve_device(args.device)
    root = Path(args.root) if args.root else None
    # For --base, accept either an HF model id (no slash collisions) or a path.
    # We only treat it as a path if it looks file-like.
    base_raw = getattr(args, "base", None)
    base: str | Path | None = None
    if base_raw is not None:
        p = Path(base_raw)
        # HF model ids contain "/" but so do paths. Disambiguate by existence:
        # if a path exists on disk, treat as a file path; otherwise as an id.
        base = p if p.exists() else base_raw
    name = args.profile

    prof_obj = Profile(name=name, root=root)
    if not prof_obj.exists() and base is None:
        # Try auto-discovery first (zero-friction if the user already has
        # a checkpoint at the conventional location).
        discovered = _discover_default_base(root)
        if discovered is not None:
            print(
                f"Auto-discovered base checkpoint: {discovered}",
                file=sys.stderr,
            )
            base = discovered
        # Otherwise, offer interactive setup with the recommended default.
        elif name == DEFAULT_PROFILE_NAME and _confirm_first_run_setup(
            assume_yes=getattr(args, "yes", False),
        ):
            base = DEFAULT_BASE_MODEL
            if not getattr(args, "model_type", None):
                args.model_type = DEFAULT_BASE_MODEL_TYPE
        else:
            print(
                f"\nNo base configured. To set up cognit, run:\n"
                f"  cognit init                                      (recommended)\n"
                f"  cognit profile new {name} --base <path-or-id>    (custom)\n",
                file=sys.stderr,
            )
            sys.exit(2)

    # Tokenizer choice: for Zamba2, the model id IS the tokenizer source.
    # For Cognit, use the user-supplied --tokenizer (default gpt2).
    model_type = getattr(args, "model_type", None)
    if model_type is None and prof_obj.exists():
        # Read just enough config to pick tokenizer
        import json as _json
        with open(prof_obj.config_path) as f:
            model_type = _json.load(f).get("model_type", MODEL_TYPE_COGNIT)
    tokenizer_id = args.tokenizer
    if model_type == MODEL_TYPE_ZAMBA2:
        # For new Zamba2 profiles, --base is the id. For existing, read config.
        if base is not None and isinstance(base, str):
            tokenizer_id = base
        elif prof_obj.exists():
            import json as _json
            with open(prof_obj.config_path) as f:
                tokenizer_id = _json.load(f)["base_checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)

    print(f"Loading profile '{name}' on {device}...", file=sys.stderr)
    prof = Profile.load(
        name=name,
        root=root,
        base_checkpoint=base,
        model_type=model_type,
        device=device,
        tokenizer=tokenizer,
        max_context_len=args.max_context,
    )
    n_params = prof.model.num_parameters() / 1e6
    n_adapter = prof.tuner.adapter.num_trainable()
    assert prof.config is not None  # set by Profile.load() above
    print(
        f"  base: {prof.config.base_checkpoint} ({n_params:.1f}M params)\n"
        f"  adapter: {n_adapter:,} trainable params"
        + (f" (loaded from {prof.adapter_path.name})" if prof.adapter_path.exists()
           else " (fresh)"),
        file=sys.stderr,
    )
    return prof


# ----------------------------------------------------------------------
# generate / chat
# ----------------------------------------------------------------------


def cmd_generate(args) -> int:
    prof = _load_profile(args)
    text = prof.engine.generate_text(
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        chat=not getattr(args, "raw", False),
    )
    print(text)
    return 0


def cmd_chat(args) -> int:
    prof = _load_profile(args)
    session_name = args.session

    if session_name in prof.list_sessions():
        print(
            f"Resuming session '{session_name}' in profile '{prof.name}'",
            file=sys.stderr,
        )
    else:
        print(
            f"Starting new session '{session_name}' in profile '{prof.name}'",
            file=sys.stderr,
        )
    print(
        "Type a turn and press Enter. Commands:",
        file=sys.stderr,
    )
    print(
        "  /good                — mark last turn positive (will be trained on)",
        file=sys.stderr,
    )
    print(
        "  /fix <better text>   — correct the last response (will be trained on)",
        file=sys.stderr,
    )
    print(
        "  /exit                — end the session (adapter saved on exit)",
        file=sys.stderr,
    )
    print(file=sys.stderr)

    with prof.session(session_name) as s:
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print(file=sys.stderr)
                break
            if not text:
                continue
            if text.lower() in ("/exit", "exit", "quit"):
                break
            if text.lower() == "/good":
                try:
                    s.mark_last("positive")
                    print("[marked positive]", file=sys.stderr)
                except RuntimeError as e:
                    print(f"[{e}]", file=sys.stderr)
                continue
            if text.lower().startswith("/fix "):
                correction = text[len("/fix "):].strip()
                if not correction:
                    print("[/fix needs a correction text]", file=sys.stderr)
                    continue
                try:
                    s.correct_last(correction)
                    print("[correction recorded]", file=sys.stderr)
                except RuntimeError as e:
                    print(f"[{e}]", file=sys.stderr)
                continue

            try:
                response = s.prompt(
                    text,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                )
                print(response)
            except Exception as e:
                print(f"[error: {type(e).__name__}: {e}]", file=sys.stderr)

    print(f"Session '{session_name}' saved; adapter persisted.", file=sys.stderr)
    return 0


# ----------------------------------------------------------------------
# profile subcommand
# ----------------------------------------------------------------------


def cmd_profile_list(args) -> int:
    root = Path(args.root) if args.root else DEFAULT_ROOT
    names = Profile.list_profiles(root=root)
    if not names:
        print(f"No profiles found in {root / 'profiles'}", file=sys.stderr)
        return 0
    for n in names:
        marker = "*" if n == DEFAULT_PROFILE_NAME else " "
        print(f"  {marker} {n}")
    return 0


def cmd_profile_show(args) -> int:
    root = Path(args.root) if args.root else DEFAULT_ROOT
    prof = Profile(name=args.name, root=root)
    if not prof.exists():
        print(f"Profile '{args.name}' not found at {prof.dir}", file=sys.stderr)
        return 1
    import json
    with open(prof.config_path) as f:
        cfg = json.load(f)
    print(f"Profile: {args.name}")
    print(f"  dir: {prof.dir}")
    print(f"  adapter: {prof.adapter_path}"
          + ("" if prof.adapter_path.exists() else "  (not yet saved)"))
    print(f"  captures: {prof.captures_path}"
          + (f"  ({prof.captures_path.stat().st_size} bytes)"
             if prof.captures_path.exists() else "  (empty)"))
    print(f"  sessions: {prof.list_sessions() or '(none)'}")
    print(f"  config:")
    for k, v in cfg.items():
        print(f"    {k}: {v}")
    return 0


def cmd_serve(args) -> int:
    """Start the cognit HTTP server (OpenAI-compatible)."""
    try:
        import uvicorn
    except ImportError:
        print(
            "uvicorn not installed. Install server dependencies:\n"
            "  pip install fastapi 'uvicorn[standard]'",
            file=sys.stderr,
        )
        return 1
    from cognit.server import create_app

    device = _resolve_device(args.device)
    app = create_app(device=device)
    print(
        f"cognit server listening on http://{args.host}:{args.port}\n"
        f"OpenAI-compatible endpoint: http://{args.host}:{args.port}/v1/chat/completions\n"
        f"\n"
        f"Point your agent at it:\n"
        f"  export OPENAI_API_BASE=http://{args.host}:{args.port}/v1\n"
        f"  (use model name 'cognit/default' or a specific profile)",
        file=sys.stderr,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def cmd_init(args) -> int:
    """Set up the default cognit profile with the recommended base."""
    root = Path(args.root) if args.root else None
    prof = Profile(name=DEFAULT_PROFILE_NAME, root=root)
    if prof.exists():
        print(
            f"Default profile already exists at {prof.dir}.\n"
            f"To start over: cognit profile delete default --yes",
            file=sys.stderr,
        )
        return 0
    if not _confirm_first_run_setup(assume_yes=args.yes):
        return 1
    Profile.load(
        name=DEFAULT_PROFILE_NAME,
        root=root,
        base_checkpoint=DEFAULT_BASE_MODEL,
        model_type=DEFAULT_BASE_MODEL_TYPE,
        tokenizer=None,
    )
    print(
        f"\nProfile 'default' ready at {prof.dir}.\n"
        f"Try: cognit generate \"Hello\"\n"
        f"     cognit chat",
        file=sys.stderr,
    )
    return 0


def cmd_launch_pi(args) -> int:
    """Configure the Pi coding agent (https://github.com/earendil-works/pi) to use cognit, then launch it.

    Steps:
        1. Verify ``pi`` is installed (npm install -g @earendil-works/pi-coding-agent
           or curl -fsSL https://pi.dev/install.sh | sh).
        2. Ensure a ``cognit serve`` is reachable on the chosen port —
           start one in the background if not.
        3. Register cognit as a provider in ``~/.pi/agent/models.json``,
           preserving any existing providers.
        4. Optionally make cognit Pi's default provider.
        5. Launch ``pi`` interactively.
    """
    from cognit.integrations.pi import (
        ensure_server_running,
        is_pi_installed,
        register_provider,
    )

    if not is_pi_installed():
        print(
            "`pi` binary not found on PATH. Install it:\n"
            "  npm install -g @earendil-works/pi-coding-agent\n"
            "  # or: curl -fsSL https://pi.dev/install.sh | sh\n"
            "Repo: https://github.com/earendil-works/pi",
            file=sys.stderr,
        )
        return 1

    profile_name = args.profile
    model_id = f"cognit/{profile_name}"

    log_path = (Path(args.root) if args.root else DEFAULT_ROOT) / "launch-pi.log"
    try:
        actual_port, server_proc = ensure_server_running(
            port=args.port,
            host=args.host,
            log_path=log_path,
            fallback_on_conflict=True,
        )
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 1

    base_url = f"http://{args.host}:{actual_port}/v1"
    if actual_port != args.port:
        print(
            f"Note: port {args.port} was busy; using free port {actual_port} instead.",
            file=sys.stderr,
        )
    if server_proc is not None:
        print(
            f"Started cognit serve on {base_url} (logs: {log_path}).",
            file=sys.stderr,
        )
    else:
        print(f"Reusing existing cognit serve at {base_url}.", file=sys.stderr)

    try:
        models_path, settings_path = register_provider(
            base_url=base_url,
            model_id=model_id,
            make_default=not args.no_default,
        )
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        if server_proc is not None:
            server_proc.terminate()
        return 1

    print(
        f"Registered '{model_id}' as a Pi provider:\n"
        f"  {models_path}",
        file=sys.stderr,
    )
    if not args.no_default:
        print(f"  set as Pi default in {settings_path}", file=sys.stderr)

    if args.no_launch:
        if server_proc is not None:
            print(
                f"\nCognit serve is running (PID {server_proc.pid}). "
                f"Stop it with: kill {server_proc.pid}",
                file=sys.stderr,
            )
        return 0

    print("\nLaunching pi...\n", file=sys.stderr)
    try:
        result = subprocess.run(["pi"], check=False)
        return result.returncode
    finally:
        if server_proc is not None:
            print("\nStopping cognit serve...", file=sys.stderr)
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()


def cmd_profile_delete(args) -> int:
    """Remove a profile directory. Requires --yes to actually delete."""
    import shutil
    root = Path(args.root) if args.root else DEFAULT_ROOT
    prof = Profile(name=args.name, root=root)
    if not prof.exists():
        print(f"Profile '{args.name}' does not exist at {prof.dir}", file=sys.stderr)
        return 1

    contents = sorted(prof.dir.rglob("*"))
    n_files = sum(1 for p in contents if p.is_file())
    total_bytes = sum(p.stat().st_size for p in contents if p.is_file())

    print(f"Profile '{args.name}' at {prof.dir}:", file=sys.stderr)
    print(f"  {n_files} files, {total_bytes/1024:.1f} KB", file=sys.stderr)
    print(f"  adapter: {'yes' if prof.adapter_path.exists() else 'no'}", file=sys.stderr)
    print(f"  sessions: {len(prof.list_sessions())}", file=sys.stderr)

    if not args.yes:
        print(
            "\nRun with --yes to actually delete:",
            file=sys.stderr,
        )
        print(f"  cognit profile delete {args.name} --yes", file=sys.stderr)
        return 0

    shutil.rmtree(prof.dir)
    print(f"\nDeleted profile '{args.name}'.", file=sys.stderr)
    return 0


def cmd_profile_new(args) -> int:
    """Explicitly create a profile (errors if it already exists)."""
    root = Path(args.root) if args.root else None
    prof = Profile(name=args.name, root=root)
    if prof.exists():
        print(f"Profile '{args.name}' already exists at {prof.dir}", file=sys.stderr)
        return 1
    if not args.base:
        print(
            "--base is required: path to .pt (cognit) or HF id (zamba2)",
            file=sys.stderr,
        )
        return 1
    Profile.load(
        name=args.name,
        root=root,
        base_checkpoint=args.base,
        model_type=args.model_type,
        tokenizer=None,
    )
    print(f"Created profile '{args.name}' at {prof.dir}", file=sys.stderr)
    return 0


# ----------------------------------------------------------------------
# Argparse
# ----------------------------------------------------------------------


def _add_runtime_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tokenizer", default="gpt2", help="HF tokenizer name.")
    p.add_argument("--device", default="auto", help="auto / cpu / mps / cuda.")
    p.add_argument("--max-context", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument(
        "--base",
        help="Base for a new profile: a .pt path (cognit) or HF model id (zamba2).",
    )
    p.add_argument(
        "--model-type",
        choices=[MODEL_TYPE_COGNIT, MODEL_TYPE_ZAMBA2],
        help="Model type when creating a new profile (default: cognit).",
    )
    p.add_argument(
        "--yes", "-y", action="store_true",
        help="Auto-confirm first-run setup prompts.",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cognit",
        description="Personal continually-learning local hybrid LM.",
    )
    parser.add_argument(
        "--profile", default=DEFAULT_PROFILE_NAME,
        help=f"Profile to use (default: {DEFAULT_PROFILE_NAME!r}).",
    )
    parser.add_argument(
        "--root", default=None,
        help=f"Override cognit root dir (default: {DEFAULT_ROOT}).",
    )

    sub = parser.add_subparsers(dest="cmd", required=True)

    init = sub.add_parser(
        "init",
        help="Set up the default cognit profile with the recommended base.",
    )
    init.add_argument("--yes", "-y", action="store_true",
                      help="Auto-confirm without prompting.")
    init.set_defaults(func=cmd_init)

    serve = sub.add_parser(
        "serve",
        help="Start the HTTP server (OpenAI-compatible) for agent integrations.",
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=11435)
    serve.add_argument("--device", default="auto")
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(func=cmd_serve)

    gen = sub.add_parser("generate", help="One-shot generation from a prompt.")
    gen.add_argument("prompt", help="Prompt text.")
    gen.add_argument(
        "--raw", action="store_true",
        help="Skip the model's chat template; treat the prompt as raw text completion.",
    )
    _add_runtime_flags(gen)
    gen.set_defaults(func=cmd_generate)

    chat = sub.add_parser("chat", help="Interactive REPL with session persistence.")
    chat.add_argument("--session", default="default",
                      help="Conversation thread name (default: 'default').")
    _add_runtime_flags(chat)
    chat.set_defaults(func=cmd_chat)

    launch = sub.add_parser(
        "launch",
        help="Configure and launch a third-party agent pointed at cognit.",
    )
    launch_sub = launch.add_subparsers(dest="launch_cmd", required=True)
    launch_pi = launch_sub.add_parser(
        "pi",
        help="Configure the Pi coding agent to use cognit, then launch it.",
    )
    launch_pi.add_argument("--host", default="127.0.0.1")
    launch_pi.add_argument(
        "--port", type=int, default=11435,
        help="Preferred port for the cognit server (default 11435 — one above Ollama). "
             "Falls back to a free port if the preferred one is held by another process.",
    )
    launch_pi.add_argument(
        "--no-default", action="store_true",
        help="Register cognit but don't change Pi's default provider.",
    )
    launch_pi.add_argument(
        "--no-launch", action="store_true",
        help="Just configure; don't spawn `pi`.",
    )
    launch_pi.set_defaults(func=cmd_launch_pi)

    pf = sub.add_parser("profile", help="Manage profiles.")
    pf_sub = pf.add_subparsers(dest="profile_cmd", required=True)
    pf_list = pf_sub.add_parser("list", help="List profiles.")
    pf_list.set_defaults(func=cmd_profile_list)
    pf_show = pf_sub.add_parser("show", help="Show profile details.")
    pf_show.add_argument("name")
    pf_show.set_defaults(func=cmd_profile_show)
    pf_del = pf_sub.add_parser("delete", help="Delete a profile.")
    pf_del.add_argument("name")
    pf_del.add_argument(
        "--yes", action="store_true",
        help="Actually delete (default is dry-run; prints what would be deleted).",
    )
    pf_del.set_defaults(func=cmd_profile_delete)

    pf_new = pf_sub.add_parser("new", help="Create a new profile.")
    pf_new.add_argument("name")
    pf_new.add_argument(
        "--base", required=True,
        help="Base: .pt path (cognit) or HF model id (zamba2).",
    )
    pf_new.add_argument(
        "--model-type",
        choices=[MODEL_TYPE_COGNIT, MODEL_TYPE_ZAMBA2],
        default=MODEL_TYPE_COGNIT,
        help=f"Model type (default: {MODEL_TYPE_COGNIT}).",
    )
    pf_new.set_defaults(func=cmd_profile_new)

    args = parser.parse_args(argv)

    # Persistent logs to ~/.cognit/cognit.log (rotated). `cognit serve` also
    # mirrors to stderr so the running terminal still shows what's happening.
    from cognit.log import setup_logging
    log_root = Path(args.root) if args.root else None
    setup_logging(
        log_path=(log_root / "cognit.log") if log_root else None,
        stderr=(args.cmd == "serve"),
    )

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
