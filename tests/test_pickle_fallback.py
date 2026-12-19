"""m5 tests — the built-in pickle-scanning fallback (no picklescan installed).

The fallback is the documented degraded path ("TensorSentry always produces an
exploit verdict"). These tests force it by blocking the picklescan import and
pin its behavior: protocol-2+ (STACK_GLOBAL) code-exec gadgets must be flagged,
distinct globals from one module must not be deduped away, non-pickle files
must be scanned without reading their whole body, and the directory extension
list must stay aligned with the primary path.
"""

from __future__ import annotations

import builtins
import json
import os
import pickle
import sys

import pytest

from tensorsentry import pickle_scan, scanner
from tensorsentry.cli import main as cli_main


@pytest.fixture
def no_picklescan(monkeypatch):
    """Force scan_path onto the built-in fallback for the duration of a test."""
    # A None entry in sys.modules makes `import picklescan` raise ImportError.
    monkeypatch.setitem(sys.modules, "picklescan", None)


class _SystemCall:
    def __init__(self, func, arg):
        self._func, self._arg = func, arg

    def __reduce__(self):
        return (self._func, (self._arg,))


def _evil_two_globals_pickle(path):
    """One pickle referencing two different dangerous globals from os."""
    import os as _os

    payload = (_SystemCall(_os.system, "echo a"), _SystemCall(_os.popen, "echo b"))
    with open(path, "wb") as f:
        f.write(pickle.dumps(payload, protocol=pickle.DEFAULT_PROTOCOL))
    return path


def test_fallback_flags_protocol4_pickle(no_picklescan, tmp_path):
    """STACK_GLOBAL (protocol 2+) globals must resolve to real module/name —
    the v0.1.0 fallback recorded ('', '') and verdicted such pickles
    'pickle_found' instead of 'suspect'."""
    import os as _os

    p = tmp_path / "evil.pkl"
    with open(p, "wb") as f:
        f.write(pickle.dumps(_SystemCall(_os.system, "echo pwn")))
    res = pickle_scan.scan_path(str(p))
    assert res.tool == "builtin"
    assert res.exploit == "suspect", (res.exploit, res.reason)
    dangerous = {f.qualname for f in res.findings if f.safety == "dangerous"}
    assert any("system" in q for q in dangerous), res.findings


def test_fallback_keeps_distinct_globals_from_one_module(no_picklescan, tmp_path):
    """os.system and os.popen are two findings, not one — the v0.1.0 dedup key
    was a literal-brace bug that collapsed same-module globals."""
    p = _evil_two_globals_pickle(str(tmp_path / "evil2.pkl"))
    res = pickle_scan.scan_path(p)
    assert res.exploit == "suspect"
    dangerous = {f.qualname for f in res.findings if f.safety == "dangerous"}
    assert any("system" in q for q in dangerous), dangerous
    assert any("popen" in q for q in dangerous), dangerous


def test_fallback_benign_pickle_is_pickle_found(no_picklescan, tmp_path):
    p = tmp_path / "config.pkl"
    with open(p, "wb") as f:
        f.write(pickle.dumps({"hidden_size": 4096, "n_layers": 2}))
    res = pickle_scan.scan_path(str(p))
    assert res.exploit == "pickle_found"
    assert not any(f.safety == "dangerous" for f in res.findings)


def test_fallback_does_not_read_whole_non_pickle_file(no_picklescan, monkeypatch, tmp_path):
    """A non-pickle file is verdicted from its first bytes alone — the v0.1.0
    fallback materialized the entire file in memory first."""
    p = tmp_path / "big-weight.bin"
    with open(p, "wb") as f:
        f.write(b"\x11" * 50_000_000)  # 50 MB, not pickle magic

    read_total = {"bytes": 0}
    real_open = builtins.open

    class _Counting:
        def __init__(self, f):
            self._f = f

        def read(self, n=-1):
            data = self._f.read(n)
            read_total["bytes"] += len(data)
            return data

        def seek(self, *a):
            return self._f.seek(*a)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return self._f.__exit__(*a)

    def counting_open(path, *a, **k):
        f = real_open(path, *a, **k)
        return _Counting(f) if os.fspath(path) == os.fspath(p) else f

    monkeypatch.setattr(builtins, "open", counting_open)
    res = pickle_scan._builtin_scan_file(str(p))
    assert res.exploit == "clean"
    assert res.scanned_files == 0
    assert read_total["bytes"] < 1024, read_total["bytes"]


def test_fallback_directory_extension_parity(no_picklescan, tmp_path):
    """.dat/.data/.joblib/.ckpt pickles are scanned by the primary path, so
    the fallback must scan them too (v0.1.0 silently skipped them)."""
    import os as _os

    for ext in (".ckpt", ".dat", ".joblib", ".data"):
        p = tmp_path / f"poisoned{ext}"
        with open(p, "wb") as f:
            f.write(pickle.dumps(_SystemCall(_os.system, "echo pwn")))
    res = pickle_scan.scan_path(str(tmp_path))
    assert res.exploit == "suspect", (res.exploit, res.reason)
    assert res.scanned_files >= 4


def test_fallback_directory_reports_clean_without_pickles(no_picklescan, tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 64)
    (tmp_path / "notes.txt").write_text("nothing to see")
    res = pickle_scan.scan_path(str(tmp_path))
    assert res.exploit == "clean"


@pytest.mark.parametrize("protocol", [0, 1])
def test_fallback_flags_protocol0_global_pickle(no_picklescan, tmp_path, protocol):
    """Protocol 0/1 streams carry no PROTO opcode and start with GLOBAL
    ("c<module>\\n<name>\\n"); the magic probe must not verdict them clean."""
    import os as _os

    p = tmp_path / f"evil-p{protocol}.pkl"
    with open(p, "wb") as f:
        f.write(pickle.dumps(_SystemCall(_os.system, "echo pwn"), protocol=protocol))
    res = pickle_scan.scan_path(str(p))
    assert res.tool == "builtin"
    assert res.exploit == "suspect", (res.exploit, res.reason)
    assert any("system" in f.qualname for f in res.findings if f.safety == "dangerous")


def test_picklescan_exception_falls_back_to_builtin(monkeypatch, evil_pickle):
    """A picklescan error must not be reported as a clean verdict — the
    built-in scanner already exists and must take over."""
    import picklescan.scanner as ps

    def _boom(*args, **kwargs):
        raise RuntimeError("scanner crashed")

    monkeypatch.setattr(ps, "scan_file_path", _boom)
    res = pickle_scan.scan_path(evil_pickle)
    assert res.tool == "builtin"
    assert res.exploit == "suspect", (res.exploit, res.reason)


def test_primary_picklescan_path_still_used(deepseek_safetensors):
    """With picklescan importable the primary path runs (regression guard for
    the fallback rewrite touching shared code paths)."""
    res = pickle_scan.scan_path(deepseek_safetensors)
    assert res.tool == "picklescan"
    assert res.exploit == "clean"


def test_evil_pickle_via_primary_path(evil_pickle):
    res = pickle_scan.scan_path(evil_pickle)
    assert res.exploit == "suspect"
    assert res.tool in ("picklescan", "builtin")
    assert any("system" in f.qualname for f in res.findings if f.safety == "dangerous")


# --- dotted dangerous globals (m18) -------------------------------------------

@pytest.mark.parametrize(
    ("module", "name", "expected"),
    [
        ("builtins", "eval", "dangerous"),
        ("builtins", "exec", "dangerous"),
        ("builtins", "compile", "dangerous"),
        ("io", "open", "suspicious"),
        ("os", "system", "dangerous"),
        ("posix", "system", "dangerous"),
        ("json", "loads", "innocuous"),
    ],
)
def test_classify_dotted_globals(module, name, expected):
    assert pickle_scan._classify(module, name) == expected


def _write_eval_pickle(path, protocol=4):
    with open(path, "wb") as f:
        f.write(pickle.dumps(_SystemCall(builtins.eval, "1+1"), protocol=protocol))
    return str(path)


def test_fallback_flags_dotted_builtins_eval(no_picklescan, tmp_path):
    """Dotted entries like builtins.eval must classify as dangerous, not fall
    through to innocuous because the module is bare ``builtins``."""
    p = _write_eval_pickle(tmp_path / "eval.pkl")
    res = pickle_scan.scan_path(p)
    assert res.tool == "builtin"
    assert res.exploit == "suspect", (res.exploit, res.reason)
    dangerous = [
        f for f in res.findings
        if f.module == "builtins" and f.name == "eval" and f.safety == "dangerous"
    ]
    assert dangerous, res.findings


def test_fallback_dotted_eval_cli_exits_1(no_picklescan, tmp_path, capsys):
    p = _write_eval_pickle(tmp_path / "eval.pkl")
    rc = cli_main(["scan", "--json", p])
    assert rc == 1
    obj = json.loads(capsys.readouterr().out)
    assert obj["exploit"] == "suspect"
    assert obj["exploit_detail"]["tool"] == "builtin"


def test_picklescan_error_delegates_dotted_eval_to_builtin(monkeypatch, tmp_path):
    import picklescan.scanner as ps

    p = _write_eval_pickle(tmp_path / "eval.pkl")

    def _boom(*args, **kwargs):
        raise RuntimeError("scanner crashed")

    monkeypatch.setattr(ps, "scan_file_path", _boom)
    res = pickle_scan.scan_path(p)
    assert res.tool == "builtin"
    assert res.exploit == "suspect", (res.exploit, res.reason)


# --- unreadable pickle surfaces fail closed (m20) ------------------------------

def test_fallback_unreadable_pickle_fails_closed(no_picklescan, tmp_path):
    p = tmp_path / "poison.pkl"
    with open(p, "wb") as f:
        f.write(pickle.dumps(_SystemCall(os.system, "echo pwn")))
    os.chmod(p, 0o000)
    try:
        res = pickle_scan.scan_path(str(p))
        assert res.exploit == "suspect", (res.exploit, res.reason)
        assert "cannot read" in res.reason and str(p) in res.reason
        rep = scanner.scan(str(p), model_id=None)
        assert rep.exploit == "suspect"
        assert not rep.ok
    finally:
        os.chmod(p, 0o644)


def test_fallback_dir_with_unreadable_pickle_fails_closed(no_picklescan, tmp_path, capsys):
    d = tmp_path / "model"
    d.mkdir()
    p = d / "poison.pkl"
    with open(p, "wb") as f:
        f.write(pickle.dumps(_SystemCall(os.system, "echo pwn")))
    os.chmod(p, 0o000)
    try:
        res = pickle_scan.scan_path(str(d))
        assert res.exploit == "suspect", (res.exploit, res.reason)
        assert "cannot read" in res.reason and str(p) in res.reason

        rep = scanner.scan(str(d), model_id=None)
        assert rep.exploit == "suspect"
        assert not rep.ok

        rc = cli_main(["scan", "--json", str(d)])
        assert rc == 1
        obj = json.loads(capsys.readouterr().out)
        assert obj["exploit"] == "suspect"
        assert str(p) in obj["exploit_detail"]["reason"]
    finally:
        os.chmod(p, 0o644)


def test_fallback_unreadable_subdir_fails_closed(no_picklescan, tmp_path):
    sub = tmp_path / "locked"
    sub.mkdir()
    p = sub / "poison.pkl"
    with open(p, "wb") as f:
        f.write(pickle.dumps(_SystemCall(os.system, "echo pwn")))
    os.chmod(sub, 0o000)
    try:
        res = pickle_scan.scan_path(str(tmp_path))
        assert res.exploit == "suspect", (res.exploit, res.reason)
        assert "cannot read" in res.reason
        assert "locked" in res.reason
    finally:
        os.chmod(sub, 0o755)


def test_scan_path_missing_path_is_not_clean(tmp_path):
    missing = str(tmp_path / "no-such-file.pkl")
    res = pickle_scan.scan_path(missing)
    assert res.exploit != "clean", res
    assert "path not found" in res.reason
