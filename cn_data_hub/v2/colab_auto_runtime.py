"""Unattended Google Colab GPU Auto-Provisioner & Ironclad Lifecycle Manager.

Designed for unattended retraining pipelines (`M1`, `C3`, `V3+V1`) when `win-gpu` is
offline or `--colab` / `CBQ_PREFER_COLAB=1` is requested:

- Uses official Google Colaboratory REST API (`https://colaboratory.googleapis.com/v1beta/runtimes`)
  and OAuth2 token refresh (`https://oauth2.googleapis.com/token`), reading credentials from
  `agy-colab-panel` sidecar data (`accounts.json` / `config.json`) without requiring Antigravity
  IDE to be open; optionally notifies `bridge.json` (`/api/ai/runtime/delete`) if alive.
- If `COLAB_URL` and `COLAB_TOKEN` are already supplied by the caller, reuses them directly
  (`owned=False`) and does NOT delete the caller's runtime on exit unless explicitly asked.
- Any runtime provisioned by this module (`owned=True`) is guaranteed to be deleted in
  `finally:` AND on `SIGTERM`/`SIGINT` signal delivery, with retry + active-list verification.
- Strict redaction (`scrub_secrets`): NEVER prints, logs, or embeds OAuth tokens, refresh tokens,
  client secrets, email addresses, `X-Colab-Runtime-Proxy-Token`, or full `*.colab.dev` URLs.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlparse
import uuid

import requests

from cn_data_hub.io import load_json, save_json_atomic

try:
    import websocket as _websocket  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    _websocket = None

COLAB_API_BASE = "https://colaboratory.googleapis.com"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
DEFAULT_PANEL_DATA_DIR = Path(
    "~/.gemini/antigravity/sidecar_data/agy-colab-panel/colab/data"
).expanduser()
DEFAULT_POWERTOOLS_CONFIG = Path(
    "~/.gemini/antigravity/sidecar_data/agy-powertools/config.json"
).expanduser()
DEFAULT_GPU_FALLBACK_ORDER: tuple[str, ...] = ("L4", "T4", "A100")


def normalize_accelerator_name(raw: str | None) -> str:
    """Normalize Colab accelerator enum to Google's canonical short name (e.g. 'L4', 'T4', 'A100')."""
    s = str(raw or "").strip().upper()
    for prefix in ("ACCELERATOR_TYPE_", "ACCELERATOR_", "NVIDIA_"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
    return s

_ENV_PROXY_KEYS: tuple[str, ...] = (
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "ALL_PROXY",
    "all_proxy",
)

# Secret redaction patterns
_RE_COLAB_URL = re.compile(r"https?://[^\s'\"<>]*colab\.dev[^\s'\"<>]*", re.IGNORECASE)
_RE_OAUTH_ACCESS = re.compile(r"\bya29\.[A-Za-z0-9._-]{10,}")
_RE_OAUTH_REFRESH = re.compile(r"\b1//[A-Za-z0-9._-]{10,}")
_RE_CLIENT_SECRET = re.compile(r"\bGOCSPX-[A-Za-z0-9._-]{6,}")
_RE_PROXY_TOKEN_HDR = re.compile(
    r"(X-Colab-Runtime-Proxy-Token\s*[:=]\s*)[^\s,'\";}]+", re.IGNORECASE
)
_RE_BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def scrub_secrets(text: Any, extra_secrets: Sequence[str] = ()) -> str:
    """Redact tokens, client secrets, emails, proxy tokens, and full Colab URLs."""
    s = str(text)
    for sec in extra_secrets:
        if sec and len(sec) >= 6:
            s = s.replace(sec, "<redacted>")
    s = _RE_COLAB_URL.sub("<colab-url>", s)
    s = _RE_OAUTH_ACCESS.sub("<oauth-token>", s)
    s = _RE_OAUTH_REFRESH.sub("<refresh-token>", s)
    s = _RE_CLIENT_SECRET.sub("<client-secret>", s)
    s = _RE_PROXY_TOKEN_HDR.sub(r"\1<redacted>", s)
    s = _RE_BEARER.sub(r"\1<redacted>", s)
    s = _RE_EMAIL.sub("<email>", s)
    return s


class ColabProvisionError(RuntimeError):
    """Raised when Colab runtime provisioning, auth refresh, or execution fails."""


# ---------------------------------------------------------------------------
# Proxy Detection & Proxy-Aware HTTP / WebSocket Helpers
# ---------------------------------------------------------------------------
def _normalize_proxy_url(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    val = raw.strip()
    if not val:
        return None
    if "://" not in val:
        val = f"http://{val}"
    try:
        parsed = urlparse(val)
    except Exception:
        return None
    if parsed.scheme not in ("http", "https", "socks5", "socks5h") or not parsed.hostname:
        return None
    return val


def _read_mac_scutil_proxy(timeout_sec: float = 1.5) -> str | None:
    if sys.platform != "darwin":
        return None
    try:
        proc = subprocess.run(
            ["/usr/sbin/scutil", "--proxy"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            return None
        kv: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            m = re.match(r"^\s*([A-Za-z0-9_]+)\s*:\s*(.+?)\s*$", line)
            if m and not m.group(2).startswith("<"):
                kv[m.group(1)] = m.group(2)
        if kv.get("HTTPSEnable") == "1" and kv.get("HTTPSProxy") and kv.get("HTTPSPort"):
            return _normalize_proxy_url(f"http://{kv['HTTPSProxy']}:{kv['HTTPSPort']}")
        if kv.get("HTTPEnable") == "1" and kv.get("HTTPProxy") and kv.get("HTTPPort"):
            return _normalize_proxy_url(f"http://{kv['HTTPProxy']}:{kv['HTTPPort']}")
        if kv.get("SOCKSEnable") == "1" and kv.get("SOCKSProxy") and kv.get("SOCKSPort"):
            return _normalize_proxy_url(f"socks5h://{kv['SOCKSProxy']}:{kv['SOCKSPort']}")
    except Exception:
        return None
    return None


def resolve_proxy_url(
    *,
    explicit_proxy: str | None = None,
    panel_data_dir: Path = DEFAULT_PANEL_DATA_DIR,
    powertools_config_path: Path = DEFAULT_POWERTOOLS_CONFIG,
    env: dict[str, str] | None = None,
    allow_system_probe: bool = True,
) -> str | None:
    """Resolve HTTPS proxy URL from explicit arg, env vars, agy-colab-panel/powertools config, or macOS scutil."""
    p = _normalize_proxy_url(explicit_proxy)
    if p:
        return p

    e = os.environ if env is None else env
    for key in _ENV_PROXY_KEYS:
        p = _normalize_proxy_url(e.get(key))
        if p:
            return p

    cfg = load_json(Path(panel_data_dir) / "config.json", default={})
    if isinstance(cfg, dict):
        proxy_enabled = cfg.get("proxy_enabled")
        mode = str(cfg.get("proxy_mode") or cfg.get("proxyMode") or "").strip().lower()
        if proxy_enabled is not False and mode != "direct":
            for cand in (
                cfg.get("proxy_url"),
                cfg.get("proxyUrl"),
                cfg.get("custom_proxy_url"),
                cfg.get("effective_proxy_url"),
                (cfg.get("proxy") or {}).get("url") if isinstance(cfg.get("proxy"), dict) else None,
            ):
                p = _normalize_proxy_url(cand if isinstance(cand, str) else None)
                if p:
                    return p

    pt_cfg = load_json(powertools_config_path, default={})
    if isinstance(pt_cfg, dict):
        for cand in (
            pt_cfg.get("proxy_url"),
            pt_cfg.get("proxyUrl"),
            pt_cfg.get("proxy") if isinstance(pt_cfg.get("proxy"), str) else None,
            (pt_cfg.get("proxy") or {}).get("url") if isinstance(pt_cfg.get("proxy"), dict) else None,
        ):
            p = _normalize_proxy_url(cand)
            if p:
                return p

    if allow_system_probe:
        return _read_mac_scutil_proxy()
    return None


def build_requests_session(
    proxy_url: str | None = None,
    headers: dict[str, str] | None = None,
) -> requests.Session:
    """Create a requests.Session configured with optional proxy and headers."""
    sess = requests.Session()
    if proxy_url:
        sess.proxies = {"http": proxy_url, "https": proxy_url}
    if headers:
        sess.headers.update(headers)
    return sess


def _ws_proxy_kwargs(proxy_url: str | None) -> dict[str, Any]:
    if not proxy_url:
        return {}
    parsed = urlparse(proxy_url)
    if not parsed.hostname or not parsed.port:
        return {}
    scheme = (parsed.scheme or "http").lower()
    proxy_type = "socks5" if scheme.startswith("socks5") else "http"
    out: dict[str, Any] = {
        "http_proxy_host": parsed.hostname,
        "http_proxy_port": int(parsed.port),
        "proxy_type": proxy_type,
    }
    if parsed.username and parsed.password:
        out["http_proxy_auth"] = (parsed.username, parsed.password)
    return out


# ---------------------------------------------------------------------------
# OAuth Account Loading & Refresh
# ---------------------------------------------------------------------------
def load_active_account(
    panel_data_dir: Path = DEFAULT_PANEL_DATA_DIR,
    account_hint: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load active account dict and global config dict from ``agy-colab-panel`` sidecar data."""
    data_dir = Path(panel_data_dir).expanduser()
    cfg = load_json(data_dir / "config.json", default={})
    if not isinstance(cfg, dict):
        cfg = {}
    store = load_json(data_dir / "accounts.json", default={})
    accounts = store.get("accounts", []) if isinstance(store, dict) else []
    if not isinstance(accounts, list) or not accounts:
        legacy = load_json(data_dir / "token.json", default={})
        if isinstance(legacy, dict) and (legacy.get("access_token") or legacy.get("refresh_token")):
            return dict(legacy), cfg
        raise ColabProvisionError(
            "No Google Colab OAuth account found in agy-colab-panel sidecar data"
        )

    hint = (account_hint or "").strip().lower()
    if hint:
        for acc in accounts:
            if not isinstance(acc, dict):
                continue
            fields = [
                str(acc.get("id", "")).lower(),
                str(acc.get("email", "")).lower(),
                str(acc.get("label", "")).lower(),
                *[str(a).lower() for a in (acc.get("aliases") or [])],
            ]
            if hint in fields:
                return dict(acc), cfg
        raise ColabProvisionError("Requested Colab account hint not found in accounts store")

    active_id = str(store.get("active_account_id") or "").strip().lower()
    for acc in accounts:
        if isinstance(acc, dict) and str(acc.get("id") or "").strip().lower() == active_id:
            return dict(acc), cfg
    for acc in accounts:
        if isinstance(acc, dict) and (acc.get("access_token") or acc.get("refresh_token")):
            return dict(acc), cfg
    raise ColabProvisionError("No usable Colab OAuth account found in accounts store")


def _persist_refreshed_account(
    panel_data_dir: Path,
    account_id: str,
    access_token: str,
    expiry_date_ms: int,
    refresh_token: str | None = None,
) -> None:
    """Best-effort atomic update of refreshed access_token in accounts.json (never raises)."""
    accounts_path = Path(panel_data_dir).expanduser() / "accounts.json"
    if not accounts_path.is_file():
        return
    try:
        store = load_json(accounts_path, default=None)
        if not isinstance(store, dict) or not isinstance(store.get("accounts"), list):
            return
        updated = False
        for acc in store["accounts"]:
            if isinstance(acc, dict) and str(acc.get("id", "")).lower() == account_id.lower():
                acc["access_token"] = access_token
                acc["expiry_date"] = int(expiry_date_ms)
                if refresh_token:
                    acc["refresh_token"] = refresh_token
                updated = True
                break
        if updated:
            save_json_atomic(accounts_path, store, indent=2)
    except Exception:
        pass


def get_valid_access_token(
    *,
    panel_data_dir: Path = DEFAULT_PANEL_DATA_DIR,
    account_hint: str | None = None,
    session: requests.Session | None = None,
    proxy_url: str | None = None,
    force_refresh: bool = False,
    persist: bool = True,
    now_ms: int | None = None,
) -> tuple[str, str | None, list[str]]:
    """Return ``(access_token, quota_project_id, secrets_to_redact)`` using OAuth2 refresh when needed."""
    acc, cfg = load_active_account(panel_data_dir, account_hint=account_hint)
    secrets: list[str] = [
        str(acc.get(k) or "")
        for k in ("access_token", "refresh_token", "client_secret", "email")
        if acc.get(k)
    ]
    if cfg.get("client_secret"):
        secrets.append(str(cfg["client_secret"]))

    quota_project_id = (
        str(acc.get("quota_project_id") or cfg.get("quota_project_id") or "").strip() or None
    )
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    expiry = int(acc.get("expiry_date") or 0)
    access_tok = str(acc.get("access_token") or "").strip()
    refresh_tok = str(acc.get("refresh_token") or "").strip()

    if not force_refresh and access_tok and expiry > now + 60_000:
        return access_tok, quota_project_id, secrets

    if not refresh_tok:
        if access_tok and expiry > now:
            return access_tok, quota_project_id, secrets
        raise ColabProvisionError("Colab OAuth access token expired and no refresh_token available")

    client_id = str(acc.get("client_id") or cfg.get("client_id") or "").strip()
    client_secret = str(acc.get("client_secret") or cfg.get("client_secret") or "").strip()
    if not client_id:
        if access_tok and expiry > now:
            return access_tok, quota_project_id, secrets
        raise ColabProvisionError("Missing OAuth client_id for Colab token refresh")

    sess = session or build_requests_session(proxy_url=proxy_url)
    form: dict[str, str] = {
        "client_id": client_id,
        "refresh_token": refresh_tok,
        "grant_type": "refresh_token",
    }
    if client_secret:
        form["client_secret"] = client_secret

    try:
        resp = sess.post(OAUTH_TOKEN_URL, data=form, timeout=15)
        data = resp.json() if resp.content else {}
    except Exception as exc:
        raise ColabProvisionError(
            f"OAuth token refresh request failed: {scrub_secrets(exc, secrets)}"
        ) from None

    if resp.status_code != 200 or not data.get("access_token"):
        err_code = str(data.get("error") or f"HTTP {resp.status_code}")
        raise ColabProvisionError(f"OAuth token refresh failed ({err_code})")

    new_tok = str(data["access_token"]).strip()
    new_refresh = str(data.get("refresh_token") or refresh_tok).strip()
    expires_in = int(data.get("expires_in") or 3600)
    new_expiry = now + expires_in * 1000 - 60_000
    secrets.append(new_tok)

    if persist and acc.get("id"):
        _persist_refreshed_account(
            panel_data_dir,
            str(acc["id"]),
            new_tok,
            new_expiry,
            refresh_token=new_refresh,
        )
    return new_tok, quota_project_id, secrets


# ---------------------------------------------------------------------------
# Colab REST API Helpers & Auto-Provision Context Manager
# ---------------------------------------------------------------------------
def _normalize_gpu_order(gpu_order: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in gpu_order:
        accel = normalize_accelerator_name(raw)
        if accel and accel not in out:
            out.append(accel)
    return out or ["L4", "T4", "A100"]


def _extract_connection_info(rt: dict[str, Any]) -> tuple[str, str]:
    conn = rt.get("connectionInfo") or rt.get("runtimeProxyInfo") or {}
    if not isinstance(conn, dict):
        return "", ""
    url = str(conn.get("url") or "").strip().rstrip("/")
    tok = str(conn.get("token") or "").strip()
    return url, tok


@dataclass
class ColabRuntimeHandle:
    """Resolved live Colab Jupyter proxy endpoint + ownership metadata."""

    url: str
    token: str
    owned: bool
    runtime_name: str | None = None
    accelerator: str | None = None
    shape: str | None = None
    proxy_url: str | None = None
    _secrets: list[str] = field(default_factory=list, repr=False)

    def scrub(self, msg: Any) -> str:
        return scrub_secrets(msg, (*self._secrets, self.url, self.token))

    def session(self) -> requests.Session:
        return build_requests_session(
            proxy_url=self.proxy_url,
            headers={
                "X-Colab-Runtime-Proxy-Token": self.token,
                "X-Colab-Client-Agent": "vscode",
            },
        )


class ColabAutoRuntime:
    """Context manager providing a live Colab GPU runtime with ironclad auto-release.

    Usage::

        with ColabAutoRuntime(gpu_order=("L4", "T4", "A100")) as rt:
            sess = rt.session()
            ...  # run training on rt.url with rt.token
        # Runtime is guaranteed deleted here (and on exceptions or SIGTERM/SIGINT).
    """

    def __init__(
        self,
        *,
        gpu_order: Sequence[str] = DEFAULT_GPU_FALLBACK_ORDER,
        colab_url: str | None = None,
        colab_token: str | None = None,
        delete_provided_runtime: bool = False,
        panel_data_dir: Path = DEFAULT_PANEL_DATA_DIR,
        account_hint: str | None = None,
        proxy_url: str | None = None,
        provision_timeout_sec: float = 240.0,
        poll_interval_sec: float = 2.5,
        session_factory: Callable[[], requests.Session] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        log_fn: Callable[[str], None] | None = None,
        install_signal_handlers: bool = True,
        allow_system_proxy_probe: bool = True,
    ) -> None:
        self.gpu_order = _normalize_gpu_order(gpu_order)
        self._provided_url = (colab_url or os.environ.get("COLAB_URL", "")).strip().rstrip("/")
        self._provided_token = (colab_token or os.environ.get("COLAB_TOKEN", "")).strip()
        self.delete_provided_runtime = bool(delete_provided_runtime)
        self.panel_data_dir = Path(panel_data_dir).expanduser()
        self.account_hint = account_hint
        self.proxy_url = resolve_proxy_url(
            explicit_proxy=proxy_url,
            panel_data_dir=self.panel_data_dir,
            allow_system_probe=allow_system_proxy_probe,
        )
        self.provision_timeout_sec = float(provision_timeout_sec)
        self.poll_interval_sec = float(poll_interval_sec)
        self._session_factory = session_factory
        self._sleep = sleep_fn
        self._log = log_fn or (lambda msg: print(msg, flush=True))
        self._install_signals = bool(install_signal_handlers)

        self.handle: ColabRuntimeHandle | None = None
        self._access_token: str | None = None
        self._quota_project_id: str | None = None
        self._secrets: list[str] = []
        self._released: bool = False
        self._release_lock = threading.Lock()
        self._prev_sigterm: Any = None
        self._prev_sigint: Any = None
        self._signals_installed: bool = False

    def _make_api_session(self) -> requests.Session:
        if self._session_factory is not None:
            sess = self._session_factory()
            if self.proxy_url and hasattr(sess, "proxies"):
                sess.proxies = {"http": self.proxy_url, "https": self.proxy_url}
            return sess
        return build_requests_session(proxy_url=self.proxy_url)

    def _safe_log(self, msg: str) -> None:
        self._log(scrub_secrets(msg, self._secrets))

    def _ensure_token(self, *, force_refresh: bool = False) -> str:
        if self._access_token and not force_refresh:
            return self._access_token
        tok, proj, secrets = get_valid_access_token(
            panel_data_dir=self.panel_data_dir,
            account_hint=self.account_hint,
            session=self._make_api_session(),
            proxy_url=self.proxy_url,
            force_refresh=force_refresh,
        )
        self._access_token = tok
        self._quota_project_id = proj
        self._secrets.extend(secrets)
        return tok

    def _colab_api(
        self,
        method: str,
        api_path: str,
        body: dict[str, Any] | None = None,
        *,
        allow_refresh_retry: bool = True,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        tok = self._ensure_token(force_refresh=False)
        headers: dict[str, str] = {
            "Authorization": f"Bearer {tok}",
            "Content-Type": "application/json",
        }
        if self._quota_project_id:
            headers["X-Goog-User-Project"] = self._quota_project_id

        sess = self._make_api_session()
        url = f"{COLAB_API_BASE}{api_path}"
        resp = sess.request(method, url, headers=headers, json=body, timeout=timeout)

        if resp.status_code in (401, 403) and allow_refresh_retry:
            new_tok = self._ensure_token(force_refresh=True)
            if new_tok != tok:
                return self._colab_api(
                    method, api_path, body, allow_refresh_retry=False, timeout=timeout
                )

        text = resp.text or ""
        try:
            data = json.loads(text) if text.strip() else {}
        except Exception:
            data = {"raw": text}

        if not (200 <= resp.status_code < 300):
            err_obj = data.get("error", {}) if isinstance(data, dict) else {}
            msg = err_obj.get("message") if isinstance(err_obj, dict) else text
            code_str = err_obj.get("status") if isinstance(err_obj, dict) else str(resp.status_code)
            err = ColabProvisionError(
                f"Colab API {method} {api_path} failed [{code_str or resp.status_code}]: "
                f"{scrub_secrets(msg or f'HTTP {resp.status_code}', self._secrets)}"
            )
            err.status_code = resp.status_code  # type: ignore[attr-defined]
            raise err
        return data if isinstance(data, dict) else {}

    def _select_candidate_specs(self) -> list[dict[str, str]]:
        """Query /v1beta/runtimespecs, match by normalized accelerator name, and preserve exact Google enums."""
        eligible_by_accel: dict[str, list[dict[str, str]]] = {}
        try:
            spec_res = self._colab_api("GET", "/v1beta/runtimespecs")
            raw_specs = spec_res.get("runtimeSpecs") or spec_res.get("specs") or []
            for item in raw_specs:
                if not isinstance(item, dict):
                    continue
                if item.get("eligible") is False:
                    continue
                inner = item.get("key") or item.get("spec") or item.get("runtimeSpec") or item
                if not isinstance(inner, dict):
                    continue
                raw_accel = str(inner.get("accelerator") or item.get("accelerator") or "").strip()
                norm_accel = normalize_accelerator_name(raw_accel)
                variant = str(inner.get("variant") or item.get("variant") or "VARIANT_GPU").strip()
                shape = str(inner.get("shape") or item.get("shape") or "SHAPE_STANDARD").strip()
                if norm_accel and raw_accel:
                    eligible_by_accel.setdefault(norm_accel, []).append(
                        {"variant": variant, "accelerator": raw_accel, "shape": shape}
                    )
        except Exception as exc:
            self._safe_log(f"[ColabAuto] Warning: /v1beta/runtimespecs probe skipped ({exc})")

        candidates: list[dict[str, str]] = []
        for accel in self.gpu_order:
            matched = eligible_by_accel.get(accel)
            if matched:
                # Prefer SHAPE_STANDARD before SHAPE_HIGHMEM to minimize CU burn
                matched_sorted = sorted(
                    matched, key=lambda s: (0 if "STANDARD" in s["shape"].upper() else 1)
                )
                candidates.extend(matched_sorted)
            else:
                candidates.append(
                    {"variant": "VARIANT_GPU", "accelerator": accel, "shape": "SHAPE_STANDARD"}
                )
        return candidates

    def _wait_operation(self, op_name: str, deadline: float) -> dict[str, Any]:
        op_path = f"/v1{op_name}" if op_name.startswith("/") else f"/v1/{op_name}"
        while time.monotonic() < deadline:
            op = self._colab_api("GET", op_path)
            if op.get("done"):
                return op
            self._sleep(self.poll_interval_sec)
        raise ColabProvisionError("Timed out waiting for Colab runtime allocation operation")

    def _resolve_runtime_connection(
        self, acquired: dict[str, Any], deadline: float
    ) -> tuple[str, str, str]:
        raw = acquired.get("runtime") if isinstance(acquired.get("runtime"), dict) else acquired
        rt_name = str(raw.get("name") or "").strip()
        url, tok = _extract_connection_info(raw)
        if rt_name and url and tok:
            return rt_name, url, tok

        # Poll /v1beta/runtimes for eventual consistency (matching main.mjs refreshAfterAcquire)
        while time.monotonic() < deadline:
            rt_list = self._colab_api("GET", "/v1beta/runtimes").get("runtimes") or []
            for item in rt_list:
                if not isinstance(item, dict):
                    continue
                name_i = str(item.get("name") or "").strip()
                if rt_name and name_i != rt_name:
                    continue
                u_i, t_i = _extract_connection_info(item)
                if name_i and u_i and t_i:
                    return name_i, u_i, t_i
            self._sleep(self.poll_interval_sec)

        raise ColabProvisionError(
            "Colab runtime allocated but connectionInfo (url/token) did not become ready in time"
        )

    def _install_signal_guards(self) -> None:
        if not self._install_signals or threading.current_thread() is not threading.main_thread():
            return

        def _on_signal(signum: int, _frame: Any) -> None:
            self._safe_log(f"[ColabAuto] Received signal {signum}; releasing owned Colab runtime...")
            self.release()
            raise SystemExit(128 + signum)

        try:
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            self._prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGTERM, _on_signal)
            signal.signal(signal.SIGINT, _on_signal)
            self._signals_installed = True
        except Exception:
            self._signals_installed = False

    def _restore_signal_guards(self) -> None:
        if not self._signals_installed:
            return
        try:
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
            if self._prev_sigint is not None:
                signal.signal(signal.SIGINT, self._prev_sigint)
        except Exception:
            pass
        self._signals_installed = False

    def acquire(self) -> ColabRuntimeHandle:
        """Return caller-provided runtime or auto-provision a fresh GPU runtime (L4 -> T4 -> A100)."""
        if self._provided_url and self._provided_token:
            self._secrets.extend([self._provided_url, self._provided_token])
            self.handle = ColabRuntimeHandle(
                url=self._provided_url,
                token=self._provided_token,
                owned=self.delete_provided_runtime,
                runtime_name=None,
                accelerator="provided",
                shape="provided",
                proxy_url=self.proxy_url,
                _secrets=list(self._secrets),
            )
            self._safe_log("[ColabAuto] Using caller-provided COLAB_URL/COLAB_TOKEN (owned=False)")
            return self.handle

        self._install_signal_guards()
        candidates = self._select_candidate_specs()
        deadline = time.monotonic() + self.provision_timeout_sec
        last_error: str = "no candidate GPU specs available"

        for spec in candidates:
            if time.monotonic() >= deadline:
                break
            accel = spec["accelerator"]
            shape = spec["shape"]
            self._safe_log(f"[ColabAuto] Provisioning Colab GPU runtime ({accel} / {shape})...")
            try:
                op = self._colab_api(
                    "POST",
                    "/v1beta/runtimes",
                    {"runtimeSpec": spec},
                    timeout=60.0,
                )
                if op.get("name") and not op.get("done"):
                    op = self._wait_operation(str(op["name"]), deadline)
                if op.get("error"):
                    err_msg = (
                        op["error"].get("message")
                        if isinstance(op["error"], dict)
                        else str(op["error"])
                    )
                    last_error = scrub_secrets(err_msg, self._secrets)
                    self._safe_log(f"[ColabAuto] Spec {accel}/{shape} unavailable: {last_error}")
                    continue

                acquired = op.get("response") if isinstance(op.get("response"), dict) else op
                # Record runtime name early so even if connection polling fails, release() cleans it up!
                early_rt = (
                    acquired.get("runtime")
                    if isinstance(acquired.get("runtime"), dict)
                    else acquired
                )
                early_name = str(early_rt.get("name") or "").strip() or None
                if early_name:
                    self.handle = ColabRuntimeHandle(
                        url="",
                        token="",
                        owned=True,
                        runtime_name=early_name,
                        accelerator=accel,
                        shape=shape,
                        proxy_url=self.proxy_url,
                        _secrets=list(self._secrets),
                    )

                rt_name, rt_url, rt_tok = self._resolve_runtime_connection(acquired, deadline)
                self._secrets.extend([rt_url, rt_tok])
                self.handle = ColabRuntimeHandle(
                    url=rt_url,
                    token=rt_tok,
                    owned=True,
                    runtime_name=rt_name,
                    accelerator=accel,
                    shape=shape,
                    proxy_url=self.proxy_url,
                    _secrets=list(self._secrets),
                )
                self._safe_log(
                    f"[ColabAuto] Acquired Colab GPU runtime ({accel}/{shape}, owned=True)"
                )
                return self.handle
            except ColabProvisionError as exc:
                last_error = scrub_secrets(exc, self._secrets)
                if getattr(exc, "status_code", None) == 401:
                    self.release()
                    raise
                self._safe_log(f"[ColabAuto] Spec {accel}/{shape} failed: {last_error}")
                # If a partial runtime was allocated before connectionInfo failed, delete it immediately
                if self.handle and self.handle.owned and self.handle.runtime_name:
                    self.release()
                    self._released = False
                    self.handle = None
                continue

        self._restore_signal_guards()
        raise ColabProvisionError(
            f"Failed to provision any Colab GPU runtime ({self.gpu_order}): {last_error}"
        )

    def _notify_bridge_delete(self, runtime_name: str) -> None:
        bridge_path = self.panel_data_dir / "bridge.json"
        if not bridge_path.is_file():
            return
        try:
            bridge = load_json(bridge_path, default={})
            b_url = str(bridge.get("url") or "").strip().rstrip("/")
            b_tok = str(bridge.get("token") or "").strip()
            if not b_url:
                return
            headers = {"Content-Type": "application/json"}
            if b_tok:
                headers["X-Antigravity-Token"] = b_tok
                headers["Authorization"] = f"Bearer {b_tok}"
            sess = self._session_factory() if self._session_factory else requests.Session()
            # Never route loopback 127.0.0.1 bridge notifications through HTTP_PROXY/HTTPS_PROXY
            if hasattr(sess, "trust_env"):
                sess.trust_env = False
            if hasattr(sess, "proxies"):
                sess.proxies = {}
            sess.post(
                f"{b_url}/api/ai/runtime/delete",
                headers=headers,
                json={"name": runtime_name},
                timeout=5.0,
            )
        except Exception:
            pass

    def release(self) -> bool:
        """Delete owned Colab runtime with retry + active-list verification. Idempotent."""
        with self._release_lock:
            if self._released:
                return True
            self._released = True

        h = self.handle
        if h is None or not h.owned or not h.runtime_name:
            self._restore_signal_guards()
            return True

        rt_name = h.runtime_name
        deleted_ok = False
        for attempt in range(3):
            try:
                api_path = f"/v1beta/{rt_name.lstrip('/')}"
                self._colab_api("DELETE", api_path, timeout=30.0)
                deleted_ok = True
                break
            except ColabProvisionError as exc:
                if getattr(exc, "status_code", None) == 404:
                    deleted_ok = True
                    break
                self._safe_log(
                    f"[ColabAuto] DELETE retry {attempt + 1}/3 failed: "
                    f"{scrub_secrets(exc, self._secrets)}"
                )
                self._sleep(2.0 * (attempt + 1))
            except Exception as exc:
                self._safe_log(
                    f"[ColabAuto] DELETE retry {attempt + 1}/3 error: "
                    f"{scrub_secrets(exc, self._secrets)}"
                )
                self._sleep(2.0 * (attempt + 1))

        # Best-effort notify local agy-colab-panel sidecar bridge if running
        self._notify_bridge_delete(rt_name)

        # Verify runtime no longer appears active
        try:
            active = self._colab_api("GET", "/v1beta/runtimes").get("runtimes") or []
            still_present = any(
                isinstance(r, dict) and str(r.get("name") or "").strip() == rt_name
                for r in active
            )
            if not still_present:
                deleted_ok = True
        except Exception:
            pass

        self._restore_signal_guards()
        if deleted_ok:
            self._safe_log(f"[ColabAuto] Released & verified deletion of owned Colab GPU runtime")
        else:
            self._safe_log(
                f"[ColabAuto] WARNING: Could not confirm deletion of Colab runtime; "
                f"check Colab panel!"
            )
        return deleted_ok

    def __enter__(self) -> ColabRuntimeHandle:
        try:
            return self.acquire()
        except BaseException:
            self.release()
            raise

    def __exit__(self, *exc: Any) -> None:
        self.release()


# ---------------------------------------------------------------------------
# Proxy-Aware Jupyter Transfer & Isolated Kernel Execution Helpers
# ---------------------------------------------------------------------------
def colab_detect_prefix(rt: ColabRuntimeHandle, sess: requests.Session) -> str:
    r = sess.get(f"{rt.url}/api/contents", timeout=30)
    r.raise_for_status()
    items = r.json().get("content", [])
    names = {it.get("name") for it in items if isinstance(it, dict)}
    return "content" if ("content" in names and "usr" in names) else ""


def colab_ensure_dir(rt: ColabRuntimeHandle, sess: requests.Session, rel_dir: str) -> None:
    parts = [p for p in rel_dir.strip("/").split("/") if p]
    cur = ""
    for part in parts:
        cur = f"{cur}/{part}" if cur else part
        r = sess.get(f"{rt.url}/api/contents/{cur}?content=0", timeout=30)
        if r.status_code == 200:
            continue
        r2 = sess.put(f"{rt.url}/api/contents/{cur}", json={"type": "directory"}, timeout=30)
        r2.raise_for_status()


def colab_upload_bytes_parallel(
    rt: ColabRuntimeHandle,
    remote_dir_rel: str,
    blob: bytes,
    *,
    prefix_name: str = "bundle_part",
    part_bytes: int = 3 * 1024 * 1024,
    max_workers: int = 6,
) -> int:
    """Upload a compressed binary blob in parallel chunks via proxy-aware sessions."""
    n_parts = max(1, (len(blob) + part_bytes - 1) // part_bytes)

    def _put_one(idx: int) -> int:
        chunk = blob[idx * part_bytes : (idx + 1) * part_bytes]
        part_rel = f"{remote_dir_rel}/{prefix_name}_{idx:03d}.bin"
        s = rt.session()
        payload = {
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(chunk).decode("ascii"),
        }
        for att in range(4):
            try:
                r = s.put(f"{rt.url}/api/contents/{part_rel}", json=payload, timeout=120)
                r.raise_for_status()
                return len(chunk)
            except Exception:
                if att == 3:
                    raise
                time.sleep(1.5 * (att + 1))
        return len(chunk)

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, n_parts))) as pool:
        futs = [pool.submit(_put_one, i) for i in range(n_parts)]
        for fut in as_completed(futs):
            fut.result()
    return n_parts


def colab_download_file(
    rt: ColabRuntimeHandle,
    sess: requests.Session,
    remote_rel_path: str,
    local_path: Path,
) -> Path:
    """Download a file from Colab runtime via /files/ stream or /api/contents/ fallback."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_suffix(local_path.suffix + ".tmp")
    r = sess.get(f"{rt.url}/files/{remote_rel_path}", stream=True, timeout=300)
    if r.status_code == 200:
        with tmp.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
        os.replace(tmp, local_path)
        return local_path

    r2 = sess.get(f"{rt.url}/api/contents/{remote_rel_path}?content=1&format=base64", timeout=300)
    r2.raise_for_status()
    tmp.write_bytes(base64.b64decode(r2.json()["content"]))
    os.replace(tmp, local_path)
    return local_path


def colab_run_kernel_code(
    rt: ColabRuntimeHandle,
    sess: requests.Session,
    code: str,
    *,
    status_rel_path: str | None = None,
    timeout_sec: int = 3600,
) -> int:
    """Execute Python code in a fresh isolated Colab kernel, streaming redacted stdout and always deleting the kernel."""
    if _websocket is None:
        raise ColabProvisionError("websocket-client is required for Colab kernel execution")

    rk = sess.post(f"{rt.url}/api/kernels", json={"name": "python3"}, timeout=60)
    rk.raise_for_status()
    kernel_id = str(rk.json()["id"])

    ws_base = rt.url.replace("https://", "wss://").replace("http://", "ws://")
    session_id = uuid.uuid4().hex
    ws_url = f"{ws_base}/api/kernels/{kernel_id}/channels?session_id={session_id}"
    ws_headers = [
        f"X-Colab-Runtime-Proxy-Token: {rt.token}",
        "X-Colab-Client-Agent: vscode",
    ]
    ws_kwargs = _ws_proxy_kwargs(rt.proxy_url)

    try:
        ws = _websocket.create_connection(ws_url, header=ws_headers, timeout=60, **ws_kwargs)
        msg_id = uuid.uuid4().hex
        ws.send(
            json.dumps(
                {
                    "header": {
                        "msg_id": msg_id,
                        "username": "cn-data-hub-retrain",
                        "session": session_id,
                        "msg_type": "execute_request",
                        "version": "5.3",
                    },
                    "parent_header": {},
                    "metadata": {},
                    "content": {
                        "code": code,
                        "silent": False,
                        "store_history": False,
                        "user_expressions": {},
                        "allow_stdin": False,
                        "stop_on_error": True,
                    },
                    "channel": "shell",
                }
            )
        )
        deadline = time.time() + timeout_sec
        ws.settimeout(30)
        exit_ok = True
        got_reply = False
        got_idle = False
        disconnected = False
        try:
            while True:
                if time.time() > deadline:
                    raise TimeoutError(f"Colab kernel execution timed out after {timeout_sec}s")
                try:
                    raw = ws.recv()
                    if not raw:
                        raise _websocket.WebSocketConnectionClosedException("Empty frame")
                except _websocket.WebSocketTimeoutException:
                    try:
                        ws.ping()
                        continue
                    except Exception:
                        disconnected = True
                        break
                except Exception:
                    disconnected = True
                    break

                msg = json.loads(raw)
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                mtype = msg.get("msg_type")
                content = msg.get("content", {})
                if mtype == "stream":
                    sys.stdout.write(rt.scrub(content.get("text", "")))
                    sys.stdout.flush()
                elif mtype == "error":
                    exit_ok = False
                    print(
                        f"\n[Colab ERROR] {content.get('ename')}: {rt.scrub(content.get('evalue'))}",
                        flush=True,
                    )
                elif mtype == "execute_reply":
                    got_reply = True
                    if content.get("status") != "ok":
                        exit_ok = False
                elif mtype == "status" and content.get("execution_state") == "idle":
                    got_idle = True
                if got_reply and got_idle:
                    break
        finally:
            try:
                ws.close()
            except Exception:
                pass

        if disconnected:
            # HTTP fallback polling for remote status sentinel
            while time.time() < deadline:
                if status_rel_path:
                    rs = sess.get(
                        f"{rt.url}/api/contents/{status_rel_path}?content=1", timeout=30
                    )
                    if rs.status_code == 200:
                        body = rs.json()
                        raw_c = body.get("content", "")
                        if body.get("format") == "base64":
                            raw_c = base64.b64decode(raw_c).decode("utf-8")
                        st = json.loads(raw_c)
                        return 0 if int(st.get("rc", 0 if st.get("status") == "ok" else 1)) == 0 else 1
                rk_st = sess.get(f"{rt.url}/api/kernels/{kernel_id}", timeout=30)
                if rk_st.status_code == 404:
                    return 1
                if rk_st.status_code == 200 and rk_st.json().get("execution_state") == "idle":
                    return 0 if not status_rel_path else 1
                time.sleep(10.0)
            raise TimeoutError("Colab kernel polling timed out after WebSocket disconnect")
        return 0 if exit_ok else 1
    finally:
        try:
            sess.delete(f"{rt.url}/api/kernels/{kernel_id}", timeout=20)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# CLI Readiness Probe (0 CU burned)
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cn_data_hub.v2.colab_auto_runtime",
        description="Check Colab auto-provision readiness (0 CU burned).",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Verify OAuth account & proxy availability without provisioning any runtime",
    )
    parser.add_argument(
        "--gpu-order",
        default=",".join(DEFAULT_GPU_FALLBACK_ORDER),
        help="Preferred GPU fallback order (default: L4,T4,A100)",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args(list(argv) if argv is not None else None)

    has_env = bool(os.environ.get("COLAB_URL", "").strip() and os.environ.get("COLAB_TOKEN", "").strip())
    proxy = resolve_proxy_url()
    has_account = False
    account_err: str | None = None
    try:
        acc, _ = load_active_account()
        has_account = bool(acc.get("refresh_token") or acc.get("access_token"))
    except Exception as exc:
        account_err = scrub_secrets(exc)

    payload = {
        "ok": has_env or has_account,
        "has_env_runtime": has_env,
        "has_oauth_account": has_account,
        "proxy_configured": bool(proxy),
        "gpu_order": _normalize_gpu_order(args.gpu_order.split(",")),
        "error": account_err if not (has_env or has_account) else None,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[ColabAuto] ready={payload['ok']} (env={has_env}, oauth={has_account}, "
            f"proxy={payload['proxy_configured']}, gpu_order={payload['gpu_order']})"
        )
    return 0 if payload["ok"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
