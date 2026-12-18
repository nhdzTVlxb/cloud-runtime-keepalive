#!/usr/bin/env python3
"""Generic Cloud Runtime Keepalive & Verified-Artifact Auto-Shutdown.

All credentials, session identifiers, endpoints, and verification targets are loaded
exclusively from encrypted environment secrets (`KEEPALIVE_TARGETS_JSON`,
`COLAB_TOKEN_JSON`, `COLAB_SESSIONS_JSON`, `KAGGLE_JSON`). Sensitive identifiers are
masked in CI logs via GitHub Actions `::add-mask::` directives.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from colab_cli.auth import AuthProvider, get_credentials
from colab_cli.client import Client, Prod


def mask_value(val: str) -> None:
    v = (val or "").strip()
    if len(v) >= 4:
        print(f"::add-mask::{v}", flush=True)


def load_targets() -> list[dict]:
    raw = os.environ.get("KEEPALIVE_TARGETS_JSON", "").strip()
    if not raw:
        raise RuntimeError("Missing required secret env var: KEEPALIVE_TARGETS_JSON")
    targets = json.loads(raw)
    assert isinstance(targets, list) and len(targets) > 0, "KEEPALIVE_TARGETS_JSON must be a non-empty list"
    for idx, t in enumerate(targets, 1):
        t["_alias"] = f"worker-{idx}"
        for k in ("session", "endpoint", "done_marker", "vm_log", "account"):
            if t.get(k):
                mask_value(str(t[k]))
        for slug, files in t.get("verify", []):
            mask_value(str(slug))
            if "/" in str(slug):
                mask_value(str(slug).split("/", 1)[0])
                mask_value(str(slug).split("/", 1)[1])
            for fn in files:
                mask_value(str(fn))
    return targets


def write_secret_file(path: Path, env_name: str, mode: int = 0o600) -> None:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        raise RuntimeError(f"Missing required secret env var: {env_name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw, encoding="utf-8")
    os.chmod(path, mode)


def setup_kaggle() -> None:
    raw = os.environ.get("KAGGLE_JSON", "").strip()
    if raw:
        try:
            kd = json.loads(raw)
            if kd.get("username"):
                mask_value(str(kd["username"]))
            if kd.get("key"):
                mask_value(str(kd["key"]))
        except Exception:
            pass
    write_secret_file(Path.home() / ".kaggle" / "kaggle.json", "KAGGLE_JSON", 0o600)
    os.environ["KAGGLE_CONFIG_DIR"] = str(Path.home() / ".kaggle")


def setup_account_colab(target: dict) -> tuple[dict, Path]:
    colab_dir = Path.home() / ".config" / "colab-cli"
    write_secret_file(colab_dir / "token.json", target["token_env"], 0o600)
    write_secret_file(colab_dir / "sessions.json", target["sessions_env"], 0o600)
    return dict(os.environ), colab_dir / "sessions.json"


def refresh_session_for_target(target: dict, sessions_path: Path) -> bool:
    creds = get_credentials(provider=AuthProvider.OAUTH2)
    client = Client(Prod(), creds)
    assignments_by_ep = {a.endpoint: a for a in client.list_assignments()}

    ep = target["endpoint"]
    if ep not in assignments_by_ep:
        return False

    a = assignments_by_ep[ep]
    info = a.runtime_proxy_info
    mask_value(str(info.url))
    mask_value(str(info.token))
    sessions = json.loads(sessions_path.read_text(encoding="utf-8")) if sessions_path.exists() else {}
    existing = sessions.get(target["session"], {})
    existing.update(
        {
            "name": target["session"],
            "endpoint": a.endpoint,
            "accelerator": str(getattr(a.accelerator, "value", a.accelerator)),
            "variant": str(getattr(a.variant, "value", getattr(a, "variant", "GPU"))),
            "url": info.url,
            "token": info.token,
            "token_expires_at": info.expires_at().isoformat().replace("+00:00", "Z"),
        }
    )
    sessions[target["session"]] = existing
    sessions_path.write_text(json.dumps(sessions, indent=2), encoding="utf-8")
    os.chmod(sessions_path, 0o600)
    return True


def write_ping_script(target: dict) -> Path:
    ping_path = Path(f"/tmp/ka_ping_{target['_alias']}.py")
    ping_code = f"""import os, subprocess, datetime
ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
gpu = subprocess.getoutput("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader")
done = os.path.exists({target['done_marker']!r})
failed = False
if done:
    try:
        failed = "FAILED" in open({target['done_marker']!r}).read().upper()
    except Exception:
        failed = False
print(f"HEARTBEAT {{ts}} | GPU: {{gpu}} | DONE={{done}} | FAILED={{failed}}")
"""
    ping_path.write_text(ping_code, encoding="utf-8")
    return ping_path


def run_colab_exec(env: dict, session: str, alias: str, ping_path: Path, retries: int = 3) -> tuple[bool, str]:
    last_out = ""
    for attempt in range(1, retries + 1):
        try:
            proc = subprocess.run(
                ["colab", "exec", "-s", session, "-f", str(ping_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            last_out = out
            if "HEARTBEAT" in out:
                return True, out
            print(f"[{alias}] attempt {attempt}/{retries} failed (rc={proc.returncode})", flush=True)
        except subprocess.TimeoutExpired:
            last_out = "TimeoutExpired (90s)"
            print(f"[{alias}] attempt {attempt}/{retries} timed out (90s)", flush=True)
        if attempt < retries:
            time.sleep(10)
    return False, last_out


def verify_uploads(target: dict) -> bool:
    alias = target["_alias"]
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
    except Exception:
        print(f"[{alias}] Artifact API auth failed.", flush=True)
        return False

    for idx, (slug, required_files) in enumerate(target.get("verify", []), 1):
        all_names: set[str] = set()
        page_token = None
        try:
            for _ in range(10):
                resp = api.dataset_list_files(slug, page_token=page_token, page_size=100)
                for f in getattr(resp, "files", []) or []:
                    name = getattr(f, "name", None) or str(f)
                    all_names.add(name)
                page_token = getattr(resp, "nextPageToken", None) or getattr(resp, "next_page_token", None)
                if not page_token:
                    break
        except Exception:
            print(f"[{alias}] Artifact check #{idx} not visible yet.", flush=True)
            return False

        missing = [fn for fn in required_files if fn not in all_names]
        if missing:
            print(f"[{alias}] Artifact check #{idx}: waiting on {len(missing)}/{len(required_files)} files.", flush=True)
            return False
        print(f"[{alias}] Artifact check #{idx}: verified {len(required_files)}/{len(required_files)} files.", flush=True)
    return True


def safe_stop_session(env: dict, session: str, endpoint: str, alias: str, allowed_sessions: set[str], allowed_endpoints: set[str]) -> None:
    if session not in allowed_sessions or endpoint not in allowed_endpoints:
        raise RuntimeError(f"SAFETY ABORT: Refusing to stop non-allowlisted {alias}")
    print(f"[{alias}] Stopping allowlisted runtime...", flush=True)
    proc = subprocess.run(["colab", "stop", "-s", session], env=env, capture_output=True, text=True, timeout=60)
    print(f"[{alias}] Stop completed (rc={proc.returncode}).", flush=True)


def set_github_output(key: str, value: str) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


def run_one_cycle(cycle: int, targets: list[dict], allowed_sessions: set[str], allowed_endpoints: set[str]) -> tuple[int, bool]:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"\n=== [Cycle {cycle}] Cloud Keepalive @ {now_str} ===", flush=True)

    alive_count = 0
    any_ping_error = False

    for target in targets:
        sess = target["session"]
        ep = target["endpoint"]
        alias = target["_alias"]
        env, sessions_path = setup_account_colab(target)
        try:
            is_alive = refresh_session_for_target(target, sessions_path)
        except Exception:
            print(f"[{alias}] WARN: refresh_session failed.", flush=True)
            any_ping_error = True
            alive_count += 1
            continue

        if not is_alive:
            print(f"[{alias}] Not active on server (already stopped/finished).", flush=True)
            continue

        alive_count += 1
        ping_path = write_ping_script(target)
        ok, out = run_colab_exec(env, sess, alias, ping_path)
        if not ok:
            print(f"[{alias}] ERROR: Keepalive ping failed after retries.", flush=True)
            any_ping_error = True
            continue

        hb_lines = [line for line in out.splitlines() if "HEARTBEAT" in line]
        for line in hb_lines:
            print(f"[{alias}] {line}", flush=True)

        hb_text = " ".join(hb_lines)
        if "DONE=True" in hb_text:
            if "FAILED=True" in hb_text:
                print(f"[{alias}] HOLD VM ALIVE: marker indicates FAILED.", flush=True)
            elif verify_uploads(target):
                print(f"[{alias}] ALL ARTIFACTS VERIFIED! Auto-stopping to save quota.", flush=True)
                safe_stop_session(env, sess, ep, alias, allowed_sessions, allowed_endpoints)
                alive_count -= 1
            else:
                print(f"[{alias}] HOLD VM ALIVE: DONE=True on VM, waiting for artifact visibility.", flush=True)

    return alive_count, any_ping_error


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loop-minutes", type=float, default=0.0)
    parser.add_argument("--interval-seconds", type=int, default=240)
    args = parser.parse_args()

    targets = load_targets()
    allowed_sessions = {t["session"] for t in targets}
    allowed_endpoints = {t["endpoint"] for t in targets}
    setup_kaggle()

    start_t = time.monotonic()
    deadline = start_t + max(0.0, args.loop_minutes) * 60.0
    cycle = 0
    consecutive_errors = 0

    while True:
        cycle += 1
        alive_count, any_ping_error = run_one_cycle(cycle, targets, allowed_sessions, allowed_endpoints)

        if alive_count == 0 and not any_ping_error:
            print("\nAll tracked runtimes finished & verified cleanly!", flush=True)
            set_github_output("all_sessions_done", "true")
            return 0

        if any_ping_error:
            consecutive_errors += 1
        else:
            consecutive_errors = 0

        if args.loop_minutes <= 0:
            set_github_output("all_sessions_done", "false")
            return 1 if any_ping_error else 0

        remaining = deadline - time.monotonic()
        if remaining <= 30:
            print(f"\nLoop budget ({args.loop_minutes:.0f}m) reached cleanly after {cycle} cycles.", flush=True)
            set_github_output("all_sessions_done", "false")
            return 0

        if consecutive_errors >= 5:
            print(f"\nAborting loop after {consecutive_errors} consecutive ping errors.", flush=True)
            set_github_output("all_sessions_done", "false")
            return 1

        sleep_s = min(args.interval_seconds, max(15, int(remaining - 15)))
        print(f"[Keepalive] Sleeping {sleep_s}s ({remaining/60:.1f}m remaining)...", flush=True)
        time.sleep(sleep_s)


if __name__ == "__main__":
    sys.exit(main())
