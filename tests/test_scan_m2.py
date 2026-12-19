"""m2 tests — gguf reader, pickle exploit detection, combined scan, CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tensorsentry import gguf_reader, pickle_scan, report, scanner
from tensorsentry.cli import main as cli_main


# --- gguf reader ---------------------------------------------------------------

def test_gguf_reader_parses_header(deepseek_gguf):
    h = gguf_reader.read_header(deepseek_gguf)
    assert h.version == 3
    assert h.fields.get("general.architecture") == "deepseek"
    # MLA + batched experts present
    assert "blk.0.attn_q_a.weight" in h.tensors
    assert h.tensors["blk.0.ffn_gate_exps.weight"].shape[0] == 256
    # tensor dtype decoded
    assert h.tensors["blk.0.attn_q_a.weight"].dtype == "BF16"


def test_gguf_reader_rejects_non_gguf(tmp_path):
    bad = tmp_path / "not.bin"
    bad.write_bytes(b"NOPE" + b"\x00" * 32)
    assert not gguf_reader.is_gguf(str(bad))
    with pytest.raises(gguf_reader.GGUFError):
        gguf_reader.read_header(str(bad))


# --- pickle scan ---------------------------------------------------------------

def test_pickle_scan_safetensors_is_clean(deepseek_safetensors):
    """A .safetensors file is not pickle -> clean verdict."""
    res = pickle_scan.scan_path(deepseek_safetensors)
    assert res.exploit == "clean"
    assert "no __reduce__" in res.reason or res.scanned_files == 0


def test_pickle_scan_flags_malicious_pickle(evil_pickle):
    res = pickle_scan.scan_path(evil_pickle)
    assert res.exploit == "suspect"
    quals = {f.qualname for f in res.findings if f.safety == "dangerous"}
    assert any("system" in q for q in quals), res.findings
    assert res.infected_files >= 1


def test_pickle_scan_benign_pickle_is_pickle_found(benign_pickle):
    res = pickle_scan.scan_path(benign_pickle)
    # benign pickle: no dangerous globals -> pickle_found (informational) or clean
    assert res.exploit in ("pickle_found", "clean")
    assert not any(f.safety == "dangerous" for f in res.findings)


def test_pickle_scan_directory_with_poison(mixed_model_dir):
    res = pickle_scan.scan_path(mixed_model_dir)
    assert res.exploit == "suspect"
    assert res.scanned_files >= 1


# --- combined scan (m2) --------------------------------------------------------

def test_scan_clean_safetensors(deepseek_safetensors):
    rep = scanner.scan(deepseek_safetensors, model_id="deepseek-v4")
    assert rep.structure == "ok", rep.anomalies
    assert rep.exploit == "clean"
    assert rep.provenance == "unreachable"  # m3 stub
    assert rep.ok


def test_scan_clean_gguf(deepseek_gguf):
    rep = scanner.scan(deepseek_gguf, model_id="deepseek-v4")
    assert rep.source_format == "gguf"
    assert rep.structure == "ok"
    assert rep.exploit == "clean"
    assert rep.ok


def test_scan_flags_anomaly_and_still_clean_exploit(deepseek_safetensors_wrong_rank):
    rep = scanner.scan(deepseek_safetensors_wrong_rank, model_id="deepseek-v4")
    assert rep.structure == "anomaly"
    assert rep.exploit == "clean"  # not pickle
    assert not rep.ok


def test_scan_kimi_expert_count(kimi_safetensors):
    rep = scanner.scan(kimi_safetensors, model_id="kimi-k3")
    assert rep.structure == "ok", rep.anomalies
    assert rep.structure_detail["expert_count"] == 896


def test_scan_kimi_wrong_expert_count(kimi_safetensors_wrong_experts):
    rep = scanner.scan(kimi_safetensors_wrong_experts, model_id="kimi-k3")
    assert rep.structure == "anomaly"
    assert any("expert_count_mismatch" in a for a in rep.anomalies)


def test_scan_qwen_clean(qwen_safetensors):
    rep = scanner.scan(qwen_safetensors, model_id="qwen3.7")
    assert rep.structure == "ok", rep.anomalies
    assert rep.structure_detail["expert_count"] == 128


def test_scan_no_model_runs_exploit_only(mixed_model_dir):
    rep = scanner.scan(mixed_model_dir, model_id=None)
    assert rep.exploit == "suspect"
    assert rep.structure == "unknown_profile"  # no profile requested


def test_scan_provenance_stub_raises(mixed_model_dir):
    from tensorsentry.provenance import ProvenanceNotImplemented, verify_provenance
    with pytest.raises(ProvenanceNotImplemented):
        verify_provenance(mixed_model_dir, "deepseek-v4")


# --- corrupt / malformed artifacts must be reported, never silent ----------

def test_scan_truncated_safetensors_is_anomaly(truncated_safetensors):
    """A file that claims safetensors but can't be parsed is a structure
    anomaly (and the CLI exits non-zero), not a silent unknown_profile."""
    rep = scanner.scan(truncated_safetensors, model_id="deepseek-v4")
    assert rep.structure == "anomaly"
    assert any("reader_error" in a and "truncated" in a for a in rep.anomalies), rep.anomalies
    assert not rep.ok


def test_validate_truncated_safetensors_is_anomaly(truncated_safetensors):
    rep = scanner.validate("deepseek-v4", truncated_safetensors)
    assert rep.structure == "anomaly"
    assert any("reader_error" in a for a in rep.anomalies)
    assert not rep.ok


def test_cli_scan_truncated_exits_nonzero(truncated_safetensors):
    proc = _run_cli("scan", "--model", "deepseek-v4", truncated_safetensors)
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr


def test_gguf_bad_alignment_is_clean_reader_error(gguf_bad_alignment):
    """A string-typed general.alignment must surface as a reader error, not
    an uncaught ValueError traceback."""
    rep = scanner.scan(gguf_bad_alignment, model_id="deepseek-v4")
    assert rep.structure == "anomaly"
    assert any("reader_error" in a and "general.alignment" in a for a in rep.anomalies)
    proc = _run_cli("scan", "--model", "deepseek-v4", gguf_bad_alignment)
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr


def test_scan_pickle_only_dir_still_runs_exploit_fallback(pickle_only_dir):
    """An unknown container is not a structure verdict — the documented
    mislabelled-pickle fallback keeps running the exploit pass."""
    rep = scanner.scan(pickle_only_dir, model_id=None)
    assert rep.exploit == "suspect"
    assert rep.structure == "unknown_profile"


def test_scan_dir_with_unreadable_shard_is_reader_error(dir_with_unreadable_shard):
    """A permission-denied shard inside a scanned directory is a reader_error
    anomaly (exit 1), never a raw PermissionError traceback."""
    rep = scanner.scan(dir_with_unreadable_shard, model_id="deepseek-v4")
    assert rep.structure == "anomaly"
    assert any("reader_error" in a for a in rep.anomalies), rep.anomalies
    assert not rep.ok


def test_cli_scan_dir_with_unreadable_shard_exits_nonzero(dir_with_unreadable_shard):
    proc = _run_cli("scan", "--model", "deepseek-v4", dir_with_unreadable_shard)
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "PermissionError" not in proc.stderr


def test_scan_incomplete_index_reports_reader_error(incomplete_index_dir):
    """An index.json that names a shard absent from disk is an incomplete
    download, not a valid subset: it must surface as a reader_error anomaly
    instead of validating ok."""
    rep = scanner.scan(incomplete_index_dir, model_id="deepseek-v4")
    assert rep.structure == "anomaly"
    assert any("reader_error" in a and "missing shard" in a for a in rep.anomalies), rep.anomalies
    assert not rep.ok


def test_validate_incomplete_index_is_anomaly(incomplete_index_dir):
    rep = scanner.validate("deepseek-v4", incomplete_index_dir)
    assert rep.structure == "anomaly"
    assert any("reader_error" in a for a in rep.anomalies)


def test_cli_scan_incomplete_index_exits_nonzero(incomplete_index_dir):
    proc = _run_cli("scan", "--model", "deepseek-v4", incomplete_index_dir)
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr


# --- corrupt / unreadable index.json (m19) -----------------------------------

@pytest.mark.parametrize("variant", ["truncated", "bom", "not_object", "list_weight_map", "unreadable"])
def test_corrupt_index_is_reader_error(incomplete_index_dir, tmp_path, variant):
    """An index that exists but cannot be used must not fall back to no-index
    globbing — it is a reader error naming the index file."""
    d = tmp_path / f"corrupt-index-{variant}"
    shutil.copytree(incomplete_index_dir, d)
    idx = d / "model.safetensors.index.json"
    valid = '{"weight_map": {"model.layers.0.self_attn.q_a_proj.weight": "model-00001-of-00002.safetensors"}}'
    if variant == "truncated":
        idx.write_text('{"weight_map": {"model.layers.0', encoding="utf-8")
    elif variant == "bom":
        idx.write_bytes(b"\xef\xbb\xbf" + valid.encode("utf-8"))
    elif variant == "not_object":
        idx.write_text("[]", encoding="utf-8")
    elif variant == "list_weight_map":
        idx.write_text('{"weight_map": []}', encoding="utf-8")
    elif variant == "unreadable":
        os.chmod(idx, 0o000)
    try:
        for rep in (
            scanner.validate("deepseek-v4", str(d)),
            scanner.scan(str(d), model_id="deepseek-v4"),
        ):
            assert rep.structure == "anomaly"
            assert any(
                "reader_error" in a and "model.safetensors.index.json" in a
                for a in rep.anomalies
            ), rep.anomalies
            assert not rep.ok

        proc = _run_cli("validate", "deepseek-v4", str(d))
        assert proc.returncode == 1
        assert "Traceback" not in proc.stderr
        proc = _run_cli("scan", "--model", "deepseek-v4", str(d))
        assert proc.returncode == 1
        assert "Traceback" not in proc.stderr
    finally:
        if variant == "unreadable":
            os.chmod(idx, 0o644)


def test_directory_without_index_validates_present_shard_ok(deepseek_layer0_shard, tmp_path):
    """No index file at all keeps the no-index globbing fallback and the
    sharding-tolerant single-shard validation."""
    d = tmp_path / "no-index-model"
    d.mkdir()
    shutil.copy(deepseek_layer0_shard, d / "model-00001-of-00002.safetensors")
    assert not (d / "model.safetensors.index.json").exists()
    rep = scanner.validate("deepseek-v4", str(d))
    assert rep.structure == "ok", rep.anomalies
    assert rep.ok


# --- nonexistent programmatic path (m22) --------------------------------------

@pytest.mark.parametrize("suffix", ["", ".safetensors", ".gguf"])
def test_missing_path_is_reader_error(tmp_path, suffix):
    """A nonexistent path must be a reader error regardless of suffix, not a
    clean unknown_profile pass."""
    missing = str(tmp_path / f"no-such-file{suffix}")
    rep = scanner.scan(missing, model_id="deepseek-v4")
    assert rep.structure == "anomaly"
    assert any("reader_error" in a for a in rep.anomalies), rep.anomalies
    assert not rep.ok

    rep = scanner.validate("deepseek-v4", missing)
    assert rep.structure == "anomaly"
    assert any("reader_error" in a for a in rep.anomalies), rep.anomalies
    assert not rep.ok

    assert pickle_scan.scan_path(missing).exploit != "clean"


def test_cli_missing_path_is_usage_error(tmp_path):
    missing = str(tmp_path / "missing.safetensors")
    for args in (("scan", missing), ("validate", "deepseek-v4", missing)):
        proc = _run_cli(*args)
        assert proc.returncode == 2
        assert "Traceback" not in proc.stderr


def test_programmatic_scan_example_missing_path_exits_nonzero(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    proc = subprocess.run(
        [sys.executable, str(repo_root / "examples" / "programmatic_scan.py"), str(tmp_path / "missing")],
        capture_output=True, text=True, env=env,
    )
    assert proc.returncode != 0


# --- validate with an explicit profile on non-weight input (m23) --------------

def test_validate_pickle_only_dir_is_anomaly(pickle_only_dir):
    rep = scanner.validate("deepseek-v4", pickle_only_dir)
    assert rep.structure == "anomaly"
    assert any("reader_error" in a for a in rep.anomalies), rep.anomalies
    assert not rep.ok

    proc = _run_cli("validate", "--json", "deepseek-v4", pickle_only_dir)
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    obj = json.loads(proc.stdout)
    assert obj["structure"] == "anomaly"
    assert any("reader_error" in a for a in obj["anomalies"])

    proc = _run_cli("validate", "deepseek-v4", pickle_only_dir)
    assert proc.returncode == 1
    assert "overall: OK" not in proc.stdout


def test_validate_noncontainer_file_is_anomaly(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("plain text", encoding="utf-8")
    rep = scanner.validate("deepseek-v4", str(notes))
    assert rep.structure == "anomaly"
    assert any("reader_error" in a for a in rep.anomalies), rep.anomalies
    assert not rep.ok

    proc = _run_cli("validate", "--json", "deepseek-v4", str(notes))
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    obj = json.loads(proc.stdout)
    assert obj["structure"] == "anomaly"
    assert any("reader_error" in a for a in obj["anomalies"])


def test_cli_unknown_profile_is_usage_error(deepseek_safetensors):
    """An explicitly requested profile id that no profile registers is a usage
    error (exit 2) naming the valid ids — not a silent unknown_profile pass."""
    proc = _run_cli("validate", "deepseek-v99", deepseek_safetensors)
    assert proc.returncode == 2
    assert "unknown profile" in (proc.stdout + proc.stderr).lower()
    assert "deepseek-v4" in (proc.stdout + proc.stderr)

    proc = _run_cli("scan", "--model", "deepseek-v99", deepseek_safetensors)
    assert proc.returncode == 2
    assert "unknown profile" in (proc.stdout + proc.stderr).lower()


def test_cli_library_unknown_profile_verdict_unchanged(deepseek_safetensors):
    """The scanner library keeps its unknown_profile verdict; only the CLI
    rejects an explicitly bad profile id."""
    rep = scanner.validate("deepseek-v99", deepseek_safetensors)
    assert rep.structure == "unknown_profile"


def test_mixed_dir_deterministically_validates_safetensors(mixed_safetensors_gguf_dir):
    """A dir with both .safetensors and .gguf must pick safetensors
    deterministically, not by os.listdir order."""
    for _ in range(5):
        rep = scanner.scan(mixed_safetensors_gguf_dir, model_id="deepseek-v4")
        assert rep.source_format == "safetensors"
        assert rep.structure == "ok", rep.anomalies


def test_gguf_directory_structural_scan(deepseek_gguf_dir):
    """A directory of .gguf shards is structurally validated (merged),
    including when a non-gguf file sits alongside."""
    rep = scanner.scan(deepseek_gguf_dir, model_id="deepseek-v4")
    assert rep.source_format == "gguf"
    assert rep.structure == "ok", rep.anomalies
    assert rep.structure_detail["expert_count"] == 256
    assert len(rep.scanned_files) == 2


# --- report JSON / rich --------------------------------------------------------

def test_report_json_roundtrip(deepseek_safetensors):
    rep = scanner.scan(deepseek_safetensors, model_id="deepseek-v4")
    js = report.to_json(rep)
    obj = json.loads(js)
    assert obj["model"] == "deepseek-v4"
    assert obj["structure"] == "ok"
    assert obj["exploit"] == "clean"


def test_report_rich_renders(deepseek_safetensors):
    rep = scanner.scan(deepseek_safetensors, model_id="deepseek-v4")
    rendered = report.render_rich(rep)
    # rich renderables are composable objects; just assert it builds.
    assert rendered is not None


# --- CLI -----------------------------------------------------------------------

def _run_cli(*args) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    return subprocess.run(
        [sys.executable, "-m", "tensorsentry.cli", *args],
        capture_output=True, text=True, env=env,
    )


def test_cli_profiles():
    proc = _run_cli("profiles")
    assert proc.returncode == 0
    assert "deepseek-v4" in proc.stdout
    assert "kimi-k3" in proc.stdout
    assert "qwen3.7" in proc.stdout


def test_cli_validate_clean(deepseek_safetensors):
    proc = _run_cli("validate", "deepseek-v4", deepseek_safetensors)
    assert proc.returncode == 0, proc.stderr
    assert "STRUCTURE" in proc.stdout


def test_cli_validate_anomaly_exits_nonzero(deepseek_safetensors_wrong_rank):
    proc = _run_cli("validate", "deepseek-v4", deepseek_safetensors_wrong_rank)
    assert proc.returncode == 1
    assert "anomaly" in proc.stdout.lower()


def test_cli_scan_json(deepseek_safetensors):
    proc = _run_cli("scan", "--model", "deepseek-v4", "--json", deepseek_safetensors)
    assert proc.returncode == 0, proc.stderr
    obj = json.loads(proc.stdout)
    assert obj["structure"] == "ok"
    assert obj["model"] == "deepseek-v4"


def test_cli_scan_suspect_pickle_exits_nonzero(mixed_model_dir):
    proc = _run_cli("scan", "--model", "deepseek-v4", "--quiet", mixed_model_dir)
    assert proc.returncode == 1
    assert "suspect" in proc.stdout


def test_cli_version():
    proc = _run_cli("--version")
    assert proc.returncode == 0
    assert "0.5.0" in proc.stdout
