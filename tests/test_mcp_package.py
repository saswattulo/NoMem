"""The `uvx nomem-mcp` launcher and the MCP Registry entry (server.json)."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from nomem import __version__, cli

ROOT = Path(__file__).resolve().parent.parent
SERVER_JSON = ROOT / "server.json"
MCP_README = ROOT / "packages" / "nomem-mcp" / "README.md"

needs_repo = pytest.mark.skipif(not SERVER_JSON.exists(), reason="repository checkout only")


@needs_repo
def test_all_versions_agree():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_versions.py")],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == __version__


@needs_repo
def test_registry_name_matches_pypi_readme():
    """The registry checks the PyPI README for `mcp-name: <server.json name>`."""
    server = json.loads(SERVER_JSON.read_text(encoding="utf-8"))
    readme = MCP_README.read_text(encoding="utf-8")
    assert re.search(r"mcp-name: " + re.escape(server["name"]) + r"(\s|-->)", readme)
    assert server["name"].startswith("io.github.saswattulo/")  # GitHub OIDC namespace
    assert len(server["description"]) <= 100
    (pkg,) = server["packages"]
    assert (pkg["registryType"], pkg["identifier"], pkg["runtimeHint"]) == ("pypi", "nomem-mcp", "uvx")


def _capture_run(monkeypatch):
    seen = {}

    def fake_run(service, user_id, session_id, transport, host, port, allow_erase, **kw):
        seen.update(service=service, user_id=user_id, transport=transport, erase=allow_erase, **kw)

    import nomem.mcp_server

    monkeypatch.setattr(nomem.mcp_server, "run", fake_run)
    monkeypatch.delenv("NOMEM_DB", raising=False)
    return seen


def test_nomem_mcp_defaults_to_home_db(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    seen = _capture_run(monkeypatch)
    assert cli.mcp_main(["--quiet"]) == 0
    assert seen["transport"] == "stdio" and seen["erase"] is False
    assert (tmp_path / ".nomem" / "memory.db").exists()


def test_db_tilde_is_expanded_and_folder_created(monkeypatch, tmp_path):
    """JSON client configs pass `~` literally; the CLI expands it."""
    monkeypatch.setenv("HOME", str(tmp_path))
    _capture_run(monkeypatch)
    assert cli.main(["mcp", "--quiet", "--db", "~/a/b/mem.db"]) == 0
    assert (tmp_path / "a" / "b" / "mem.db").exists()


def test_nomem_mcp_version(capsys):
    with pytest.raises(SystemExit) as e:
        cli.mcp_main(["--version"])
    assert e.value.code == 0
    assert __version__ in capsys.readouterr().out
