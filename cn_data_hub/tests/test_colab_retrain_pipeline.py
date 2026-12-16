"""Offline pytest suite for unattended Colab auto-provisioner & dual-channel retrain pipeline.

Zero live CU burned, zero network calls, zero SSH calls, zero production writes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any

import pandas as pd
import pytest

from cn_data_hub.v2 import colab_auto_runtime as car
from cn_data_hub.v2.colab_auto_runtime import (
    ColabAutoRuntime,
    ColabProvisionError,
    get_valid_access_token,
    resolve_proxy_url,
    scrub_secrets,
)
from cn_limit_lab.micro_limit.export_live_m1_on_colab import compute_dynamic_m1_cutoffs

REPO_ROOT = Path(__file__).resolve().parents[2]


class _Resp:
    def __init__(self, status_code: int, data: dict[str, Any] | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._data = data if data is not None else {}
        self.text = text or json.dumps(self._data)
        self.content = self.text.encode("utf-8")

    def json(self) -> dict[str, Any]:
        return self._data


def _write_fake_panel_data(
    panel_dir: Path,
    *,
    expired: bool = True,
    proxy_url: str = "",
    bridge: bool = True,
) -> None:
    panel_dir.mkdir(parents=True, exist_ok=True)
    expiry = 1_000 if expired else 9_999_999_999_000
    (panel_dir / "accounts.json").write_text(
        json.dumps(
            {
                "version": 1,
                "active_account_id": "trader@example.com",
                "accounts": [
                    {
                        "id": "trader@example.com",
                        "email": "trader@example.com",
                        "label": "trader",
                        "access_token": "ya29.old_access_token_value",
                        "refresh_token": "1//0g_fake_refresh_token_123456",
                        "expiry_date": expiry,
                        "client_id": "12345.apps.googleusercontent.com",
                        "client_secret": "GOCSPX-fake_client_secret_999",
                        "quota_project_id": "test-gcp-proj",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    cfg: dict[str, Any] = {"proxy_enabled": bool(proxy_url)}
    if proxy_url:
        cfg["proxy_url"] = proxy_url
    (panel_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if bridge:
        (panel_dir / "bridge.json").write_text(
            json.dumps({"url": "http://127.0.0.1:41999", "token": "bridge_secret_tok"}),
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------
# 1. Secret Redaction & Proxy Resolution
# ---------------------------------------------------------------------------
def test_scrub_secrets_redacts_tokens_secrets_emails_and_colab_urls() -> None:
    raw = (
        "Failed calling https://8080-gpu-l4-abc.prod.colab.dev/api/kernels "
        "with X-Colab-Runtime-Proxy-Token: ptok_super_secret_12345 "
        "Bearer ya29.a0AfH6SMB_real_looking_token "
        "refresh=1//0gFakeRefreshTokenXYZ secret=GOCSPX-abcDEF12345 "
        "user=quant.user@gmail.com"
    )
    cleaned = scrub_secrets(raw, extra_secrets=("ptok_super_secret_12345",))
    assert "colab.dev" not in cleaned
    assert "ya29." not in cleaned
    assert "1//0g" not in cleaned
    assert "GOCSPX-" not in cleaned
    assert "ptok_super_secret_12345" not in cleaned
    assert "quant.user@gmail.com" not in cleaned
    assert "<colab-url>" in cleaned
    assert "<email>" in cleaned


def test_proxy_resolution_precedence(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panel_data"
    _write_fake_panel_data(panel_dir, proxy_url="http://127.0.0.1:7897")

    # Env overrides panel config
    assert (
        resolve_proxy_url(
            panel_data_dir=panel_dir,
            env={"HTTPS_PROXY": "http://127.0.0.1:10809"},
            allow_system_probe=False,
        )
        == "http://127.0.0.1:10809"
    )
    # Panel config used when env empty
    assert (
        resolve_proxy_url(
            panel_data_dir=panel_dir,
            env={},
            allow_system_probe=False,
        )
        == "http://127.0.0.1:7897"
    )
    # proxy_enabled=False MUST ignore stale proxy_url in config.json!
    (panel_dir / "config.json").write_text(
        json.dumps({"proxy_enabled": False, "proxy_url": "http://127.0.0.1:7897"}),
        encoding="utf-8",
    )
    assert (
        resolve_proxy_url(
            panel_data_dir=panel_dir,
            powertools_config_path=tmp_path / "missing_pt.json",
            env={},
            allow_system_probe=False,
        )
        is None
    )


# ---------------------------------------------------------------------------
# 2. OAuth Refresh & Ironclad Runtime Acquire / Release Lifecycle
# ---------------------------------------------------------------------------
def test_oauth_refresh_exchanges_expired_token_and_persists(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panel_data"
    _write_fake_panel_data(panel_dir, expired=True)

    posted: list[dict[str, Any]] = []

    class _OAuthSess:
        proxies: dict[str, str] = {}

        def post(self, url: str, data: dict[str, Any], timeout: float = 15) -> _Resp:
            posted.append({"url": url, "data": dict(data)})
            return _Resp(200, {"access_token": "ya29.fresh_token_abc", "expires_in": 3600})

    tok, proj, secrets = get_valid_access_token(
        panel_data_dir=panel_dir,
        session=_OAuthSess(),  # type: ignore[arg-type]
        now_ms=1_700_000_000_000,
    )
    assert tok == "ya29.fresh_token_abc"
    assert proj == "test-gcp-proj"
    assert len(posted) == 1
    assert posted[0]["data"]["grant_type"] == "refresh_token"
    assert "ya29.fresh_token_abc" in secrets

    # Persisted to accounts.json
    saved = json.loads((panel_dir / "accounts.json").read_text(encoding="utf-8"))
    assert saved["accounts"][0]["access_token"] == "ya29.fresh_token_abc"


def test_colab_auto_runtime_fallback_and_ironclad_delete_on_exception(tmp_path: Path) -> None:
    """L4 unavailable -> falls back to T4 -> exception inside `with` STILL triggers DELETE + bridge notify."""
    panel_dir = tmp_path / "panel_data"
    _write_fake_panel_data(panel_dir, expired=False, bridge=True)

    api_log: list[tuple[str, str]] = []
    posted_specs: list[dict[str, Any]] = []
    bridge_deletes: list[tuple[str, bool]] = []
    active_runtimes: list[dict[str, Any]] = []
    logged_lines: list[str] = []

    class _FakeColabSess:
        def __init__(self) -> None:
            self.proxies: dict[str, str] = {}
            self.trust_env: bool = True

        def request(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, Any] | None = None,
            timeout: float = 30.0,
        ) -> _Resp:
            path = url.replace(car.COLAB_API_BASE, "")
            api_log.append((method, path))
            if method == "GET" and path == "/v1beta/runtimespecs":
                # Exact real Google Colaboratory /v1beta/runtimespecs payload shape
                return _Resp(
                    200,
                    {
                        "runtimeSpecs": [
                            {
                                "eligible": True,
                                "key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                            },
                            {
                                "eligible": True,
                                "key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
                            },
                        ]
                    },
                )
            if method == "POST" and path == "/v1beta/runtimes":
                spec = (json or {}).get("runtimeSpec", {})
                posted_specs.append(dict(spec))
                if spec.get("accelerator") == "L4":
                    return _Resp(200, {"name": "operations/op_l4", "done": True, "error": {"message": "L4 out of capacity"}})
                return _Resp(200, {"name": "operations/op_t4", "done": False})
            if method == "GET" and path == "/v1/operations/op_t4":
                rt_obj = {
                    "name": "runtimes/rt_t4_999",
                    "connectionInfo": {
                        "url": "https://8080-t4-999.prod.colab.dev",
                        "token": "proxy_tok_secret_999",
                    },
                }
                active_runtimes.append(rt_obj)
                return _Resp(200, {"name": "operations/op_t4", "done": True, "response": {"runtime": rt_obj}})
            if method == "DELETE" and path == "/v1beta/runtimes/rt_t4_999":
                active_runtimes.clear()
                return _Resp(200, {})
            if method == "GET" and path == "/v1beta/runtimes":
                return _Resp(200, {"runtimes": list(active_runtimes)})
            raise AssertionError(f"Unexpected call: {method} {path}")

        def post(self, url: str, headers: dict[str, str] | None = None, json: dict[str, Any] | None = None, timeout: float = 5.0) -> _Resp:
            if "/api/ai/runtime/delete" in url:
                bridge_deletes.append((str((json or {}).get("name")), self.trust_env))
                return _Resp(200, {"ok": True})
            raise AssertionError(f"Unexpected post: {url}")

    with pytest.raises(RuntimeError, match="simulated training crash"):
        with ColabAutoRuntime(
            gpu_order=("L4", "T4", "A100"),
            panel_data_dir=panel_dir,
            session_factory=_FakeColabSess,  # type: ignore[arg-type]
            sleep_fn=lambda _: None,
            log_fn=logged_lines.append,
            install_signal_handlers=False,
            allow_system_proxy_probe=False,
        ) as rt:
            assert rt.owned is True
            assert rt.accelerator == "T4"
            assert rt.runtime_name == "runtimes/rt_t4_999"
            raise RuntimeError("simulated training crash")

    # Verify exact Google enum payloads were sent (VARIANT_GPU / L4,T4 / SHAPE_STANDARD)
    assert posted_specs == [
        {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
        {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
    ]
    # DELETE MUST have fired in finally despite exception, and loopback bridge disabled trust_env!
    assert ("DELETE", "/v1beta/runtimes/rt_t4_999") in api_log
    assert bridge_deletes == [("runtimes/rt_t4_999", False)]
    assert active_runtimes == []
    # Strict redaction: zero secrets/URLs/emails in logs!
    joined_logs = "\n".join(logged_lines)
    assert "colab.dev" not in joined_logs
    assert "proxy_tok_secret_999" not in joined_logs
    assert "trader@example.com" not in joined_logs


def test_caller_provided_env_runtime_is_not_deleted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLAB_URL", "https://8080-existing.prod.colab.dev")
    monkeypatch.setenv("COLAB_TOKEN", "caller_tok_123456")
    calls: list[Any] = []

    class _NoCallSess:
        def request(self, *args: Any, **kwargs: Any) -> _Resp:
            calls.append(args)
            return _Resp(200, {})

    with ColabAutoRuntime(
        session_factory=_NoCallSess,  # type: ignore[arg-type]
        install_signal_handlers=False,
        allow_system_proxy_probe=False,
    ) as rt:
        assert rt.owned is False
        assert rt.url == "https://8080-existing.prod.colab.dev"
        assert rt.token == "caller_tok_123456"

    assert calls == [], "Caller-provided runtime must NOT be deleted on exit"


# ---------------------------------------------------------------------------
# 3. Dynamic M1 Cutoff (>= 16 Strict Trading-Day Purge Gap)
# ---------------------------------------------------------------------------
def test_compute_dynamic_m1_cutoffs_enforces_strict_16_td_purge_gap() -> None:
    cal = pd.bdate_range("2019-01-02", "2026-12-15")
    c1 = compute_dynamic_m1_cutoffs(cal, min_purge_td=16)
    assert c1["latest_date"] == "2026-12-15"
    assert c1["strict_td_purge_gap"] >= 16
    assert c1["train_cutoff"] < c1["bundle_max_date"] < c1["latest_date"]

    # Advance calendar by 6 months -> cutoff advances dynamically (never hardcoded!)
    cal2 = pd.bdate_range("2019-01-02", "2027-06-15")
    c2 = compute_dynamic_m1_cutoffs(cal2, min_purge_td=16)
    assert c2["latest_date"] == "2027-06-15"
    assert c2["train_cutoff"] > "2027-05-01"
    assert c2["strict_td_purge_gap"] >= 16
    # Verify exact gap on calendar index
    pos_cut = int(cal2.get_loc(pd.Timestamp(c2["train_cutoff"])))
    pos_live = int(cal2.get_loc(pd.Timestamp(c2["latest_date"])))
    assert (pos_live - pos_cut - 1) == 16


# ---------------------------------------------------------------------------
# 4. All 3 Retrain Entrypoint Shell Scripts: Executable, Syntax, --help
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "rel_script",
    [
        "cn_limit_lab/micro_limit/retrain_m1.sh",
        "cn_limit_lab/catalyst/retrain_c3.sh",
        "csi300_v2/retrain_v3.sh",
    ],
)
def test_retrain_scripts_executable_syntax_and_help(rel_script: str) -> None:
    fp = REPO_ROOT / rel_script
    assert fp.is_file(), f"Missing retrain script: {fp}"
    assert os.access(fp, os.X_OK), f"Script must be executable: {fp}"

    syn = subprocess.run(["bash", "-n", str(fp)], capture_output=True, text=True, timeout=10)
    assert syn.returncode == 0, f"bash -n failed on {rel_script}: {syn.stderr}"

    hlp = subprocess.run([str(fp), "--help"], capture_output=True, text=True, timeout=10)
    assert hlp.returncode == 0, f"--help failed on {rel_script}: {hlp.stderr}"
    assert "--colab" in hlp.stdout
    assert "--dry-run" in hlp.stdout
