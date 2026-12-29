"""The scripts shipped with the paper must work from a fresh clone: real paths, all attempts counted, no silent data loss."""
from __future__ import annotations

import importlib.util
import statistics
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Recorder:
    """Stands in for the `modal` package: accepts any call and remembers the local paths and shell commands it was given."""

    def __init__(self):
        self.paths, self.commands = [], []

    def __getattr__(self, name):
        def call(*args, **kwargs):
            if name in ("add_local_dir", "add_local_file"):
                self.paths.append(Path(args[0]))
            if name == "run_commands":
                self.commands += args
            if name in ("function", "local_entrypoint", "method", "cls") and not (args and callable(args[0])):
                return lambda f: f
            return self
        return call


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    rec, fake = _Recorder(), types.ModuleType("modal")
    for name in ("App", "function"):
        setattr(fake, name, lambda *a, **k: rec)
    for name in ("Image", "Volume", "Secret", "Retries", "gpu"):
        setattr(fake, name, rec)
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setenv("WEIGHTBENCH_DIR", str(tmp_path / "wb"))
    return _load("modal_paper2_agent"), rec


def test_launcher_uploads_files_that_exist(launcher) -> None:
    _, rec = launcher
    ours = [p for p in rec.paths if "wb" not in p.parts]
    assert len(ours) == 2 and all(p.is_dir() for p in ours), ours


def test_launcher_exports_guides_from_the_uploaded_package(launcher) -> None:
    _, rec = launcher
    sys.path.insert(0, str(ROOT / "src"))
    import wsp_toolkit

    cmd = next(c for c in rec.commands if "hints.md" in c)
    assert "import wsp_toolkit" in cmd
    for guide in ("HINTS_ONLY_GUIDE", "WSP_STDLIB_GUIDE", "WSP_CLI_GUIDE", "WSP_MCP_GUIDE"):
        assert f"wsp_toolkit.{guide}" in cmd and getattr(wsp_toolkit, guide)


def test_analysis_counts_the_timeouts_in_the_paper() -> None:
    runs, timeouts = _load("analyze_paper2").load_data()
    assert len(timeouts) == 12
    cell = lambda x: x["task"] == "TR05-DEAD-002" and x["model"] == "claude-haiku-5-5" and x["arm"] == "hints"
    scores = [float(r["s_wb_eff"]) for r in runs if cell(r)] + [0.0 for t in timeouts if cell(t)]
    assert len(scores) == 3 and statistics.mean(scores) == pytest.approx(0.2525, abs=1e-4)  # the paper's value


def test_appendix_generator_never_drops_rows(monkeypatch, tmp_path) -> None:
    gen = _load("gen_appendix_ledger")
    table = tmp_path / "ledger.tex"
    table.write_text(gen.OUT_PATH.read_text())
    before = table.read_text()
    monkeypatch.setattr(gen, "OUT_PATH", table)
    monkeypatch.setattr(sys, "argv", ["gen_appendix_ledger.py"])
    try:
        gen.main()
    except SystemExit as e:
        assert "Nothing was written" in str(e) and table.read_text() == before
    else:
        assert table.read_text().count("\\texttt{TR") >= before.count("\\texttt{TR")
    monkeypatch.setattr(sys, "argv", ["gen_appendix_ledger.py", "--allow-fewer-rows"])
    gen.main()
    assert table.read_text().count("TIMEOUT") == 12
