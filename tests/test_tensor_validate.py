"""m1 tests — safetensors reader + tensor_validate + deepseek-v4 MLA profile.

These exercise the headline MLA structural invariant on real .safetensors bytes
(header-only): a clean DeepSeek-V4 shard is OK, a tampered one (missing MLA
projection, wrong lora rank, wrong expert count) is flagged.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys

import pytest

from tensorsentry import gguf_reader, safetensors_reader, scanner, tensor_validate
from tensorsentry.model_profiles import get_profile, list_profiles
from tensorsentry.tensor_validate import (
    Anomaly,
    StructureResult,
    TensorView,
    check_dtype,
    check_shape,
    validate_structure,
)


# --- profile registry ----------------------------------------------------------

def test_three_profiles_registered():
    ids = {p.model_id for p in list_profiles()}
    assert ids == {"deepseek-v4", "kimi-k3", "qwen3.7"}


def test_deepseek_v4_profile_has_mla_and_moe():
    p = get_profile("deepseek-v4")
    assert p is not None
    assert p.mla is not None
    assert p.mla.q_lora_rank == 1536
    assert p.mla.kv_lora_rank == 512
    assert p.moe is not None
    assert p.moe.n_experts == 256
    # every MLA spec is flagged category="mla"
    mla_specs = [s for s in p.required_tensors if s.category == "mla"]
    assert {s.logical_name for s in mla_specs} == {
        "q_a_proj", "q_a_layernorm", "q_b_proj",
        "kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj",
    }


# --- safetensors reader --------------------------------------------------------

def test_safetensors_reader_parses_header(deepseek_safetensors):
    h = safetensors_reader.read_header(deepseek_safetensors)
    # MLA projection present with the canonical rank
    assert "model.layers.0.self_attn.q_a_proj.weight" in h.tensors
    q_a = h.tensors["model.layers.0.self_attn.q_a_proj.weight"]
    assert q_a.dtype == "BF16"
    assert q_a.shape[0] == 1536  # q_lora_rank
    assert q_a.ndim == 2
    # header-only parse: data_offset points past the JSON header (no weights read)
    assert h.data_offset > 8
    # metadata absent in our fixture -> empty dict
    assert isinstance(h.metadata, dict)


def test_safetensors_reader_rejects_non_safetensors(tmp_path):
    bad = tmp_path / "not.st"
    bad.write_bytes(b"not a safetensors file at all, just text")
    assert not safetensors_reader.is_safetensors(str(bad))
    with pytest.raises(safetensors_reader.SafetensorsError):
        safetensors_reader.read_header(str(bad))


def test_safetensors_directory_and_shards(sharded_deepseek_dir):
    headers = safetensors_reader.read_directory(sharded_deepseek_dir)
    assert len(headers) == 2
    merged = safetensors_reader.merge(headers)
    # the merged header carries tensors from both shards
    assert "model.layers.0.self_attn.q_a_proj.weight" in merged.tensors
    assert "model.layers.1.self_attn.q_a_proj.weight" in merged.tensors


# --- tensor_validate primitives ------------------------------------------------

def test_check_shape_rank_mismatch():
    spec = tensor_validate.TensorSpec(logical_name="x", pattern="*", shape_constraints={"out_rank": 1536})

    class T:
        name = "a"
        dtype = "BF16"
        shape = (1024, 7168)
        ndim = 2

    assert check_shape(spec, T) is not None  # mismatch reported


def test_check_dtype_passes_on_match():
    spec = tensor_validate.TensorSpec(logical_name="x", pattern="*", dtype="BF16")

    class T:
        name = "a"
        dtype = "bf16"
        shape = (1,)
        ndim = 1

    assert check_dtype(spec, T) is None  # case-insensitive match


# --- m1 end-to-end: validate against real .safetensors -------------------------

def test_validate_deepseek_v4_clean(deepseek_safetensors):
    report = scanner.validate("deepseek-v4", deepseek_safetensors)
    assert report.structure == "ok", report.anomalies
    assert report.exploit == "clean"
    assert report.model == "deepseek-v4"
    assert report.source_format == "safetensors"
    assert report.structure_detail["expert_count"] == 256
    assert report.ok


def test_validate_flags_missing_mla_projection(deepseek_safetensors_missing_kv_proj):
    report = scanner.validate("deepseek-v4", deepseek_safetensors_missing_kv_proj)
    assert report.structure == "anomaly"
    assert any("incomplete_mla" in a for a in report.anomalies), report.anomalies


def test_validate_flags_wrong_lora_rank(deepseek_safetensors_wrong_rank):
    report = scanner.validate("deepseek-v4", deepseek_safetensors_wrong_rank)
    assert report.structure == "anomaly"
    assert any("malformed_tensor" in a and "q_a_proj" in a for a in report.anomalies)


def test_validate_flags_wrong_expert_count(deepseek_safetensors_wrong_expert_count):
    report = scanner.validate("deepseek-v4", deepseek_safetensors_wrong_expert_count)
    assert report.structure == "anomaly"
    assert any("expert_count_mismatch" in a for a in report.anomalies), report.anomalies


def test_validate_unknown_profile_returns_unknown(tmp_path, deepseek_safetensors):
    report = scanner.validate("no-such-model", deepseek_safetensors)
    assert report.structure == "unknown_profile"


def test_validate_sharded_directory_ok(sharded_deepseek_dir):
    report = scanner.validate("deepseek-v4", sharded_deepseek_dir)
    # Both shards together cover layers 0+1 with full MLA — OK.
    assert report.structure == "ok", report.anomalies


def test_validate_gguf_clean(deepseek_gguf):
    report = scanner.validate("deepseek-v4", deepseek_gguf)
    assert report.source_format == "gguf"
    assert report.structure == "ok", report.anomalies
    assert report.structure_detail["expert_count"] == 256


def test_validate_flags_layer_with_mla_entirely_stripped(deepseek_safetensors_mla_stripped):
    """A layer whose whole MLA attention block is gone (MoE intact) is an
    anomaly — the docstring contract: a layer that appears at all must carry
    the complete per-layer tensor set."""
    report = scanner.validate("deepseek-v4", deepseek_safetensors_mla_stripped)
    assert report.structure == "anomaly"
    assert any("missing_mla" in a and "layer 1" in a for a in report.anomalies), report.anomalies
    assert not report.ok


def test_validate_layer0_only_shard_stays_ok(deepseek_layer0_shard):
    """Sharding tolerance: a single shard carrying layer 0 complete plus
    globals is ok (only whole missing layers are tolerated)."""
    report = scanner.validate("deepseek-v4", deepseek_layer0_shard)
    assert report.structure == "ok", report.anomalies


# --- per-layer completeness beyond MLA (attention / moe categories) ------------

def test_validate_flags_kimi_layer_with_attention_entirely_stripped(kimi_safetensors_attention_stripped):
    """A Kimi K3 layer whose whole attention block is gone (MoE intact) is an
    anomaly — the per-layer completeness contract covers every category the
    profile declares, not just MLA."""
    report = scanner.validate("kimi-k3", kimi_safetensors_attention_stripped)
    assert report.structure == "anomaly"
    assert any("missing_attention" in a and "layer 1" in a for a in report.anomalies), report.anomalies
    assert not report.ok


def test_validate_flags_kimi_layer_with_moe_entirely_stripped(kimi_safetensors_moe_stripped):
    """A Kimi K3 layer whose whole MoE block (router + experts) is gone is an
    anomaly too."""
    report = scanner.validate("kimi-k3", kimi_safetensors_moe_stripped)
    assert report.structure == "anomaly"
    assert any("missing_moe" in a for a in report.anomalies), report.anomalies
    assert not report.ok


def test_validate_flags_qwen_layer_with_moe_entirely_stripped(qwen_safetensors_mlp_stripped):
    report = scanner.validate("qwen3.7", qwen_safetensors_mlp_stripped)
    assert report.structure == "anomaly"
    assert any("missing_moe" in a and "layer 1" in a for a in report.anomalies), report.anomalies


def test_validate_flags_qwen_partial_attention_stripped(qwen_safetensors_missing_q_proj):
    """A layer keeping k/v/o but missing q_proj is incomplete, not missing."""
    report = scanner.validate("qwen3.7", qwen_safetensors_missing_q_proj)
    assert report.structure == "anomaly"
    assert any("incomplete_attention" in a and "layer 1" in a for a in report.anomalies), report.anomalies
    assert not any("missing_attention" in a for a in report.anomalies), report.anomalies


def test_validate_qwen_shared_expert_absence_stays_ok(qwen_safetensors_no_shared):
    """min_matches=0 specs are present-only: dropping qwen's shared experts
    alone must not trip the completeness contract."""
    report = scanner.validate("qwen3.7", qwen_safetensors_no_shared)
    assert report.structure == "ok", report.anomalies


def test_validate_flags_deepseek_layer_with_expert_bank_removed(deepseek_safetensors_experts_stripped):
    """A layer that keeps its router but has zero expert tensors is an anomaly:
    the expert census is anchored on router presence, so a stripped expert bank
    can no longer hide behind the router-only moe completeness category."""
    report = scanner.validate("deepseek-v4", deepseek_safetensors_experts_stripped)
    assert report.structure == "anomaly"
    assert any("missing_experts" in a and "layer 1" in a for a in report.anomalies), report.anomalies
    assert not report.ok


def test_validate_flags_kimi_layer_with_expert_bank_removed(kimi_safetensors_experts_stripped):
    """The batched-expert layout is covered too: a router without its
    ffn_gate_exps bank is missing_experts, not ok."""
    report = scanner.validate("kimi-k3", kimi_safetensors_experts_stripped)
    assert report.structure == "anomaly"
    assert any("missing_experts" in a and "layer 1" in a for a in report.anomalies), report.anomalies
    assert not report.ok


def test_validate_kimi_clean_stays_ok(kimi_safetensors):
    """The generalized completeness walk keeps clean checkpoints ok."""
    report = scanner.validate("kimi-k3", kimi_safetensors)
    assert report.structure == "ok", report.anomalies


def test_validate_gguf_wrong_expert_count(deepseek_gguf_wrong_experts):
    report = scanner.validate("deepseek-v4", deepseek_gguf_wrong_experts)
    assert report.structure == "anomaly"
    assert any("expert_count_mismatch" in a for a in report.anomalies), report.anomalies


# --- empty / layer-less artifacts must not validate ok (m21) --------------------

PROFILE_IDS = ("deepseek-v4", "kimi-k3", "qwen3.7")


def _write_minimal_safetensors(path, tensors: dict) -> str:
    header = {
        name: {"dtype": dtype, "shape": list(shape), "data_offsets": [0, 1]}
        for name, (dtype, shape) in tensors.items()
    }
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00")
    return str(path)


def _empty_safetensors(tmp_path) -> str:
    path = tmp_path / "empty.safetensors"
    path.write_bytes(struct.pack("<Q", 2) + b"{}")  # valid 10-byte empty container
    return str(path)


def _zero_tensor_gguf(tmp_path) -> str:
    path = tmp_path / "empty.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    return str(path)


def _run_cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tensorsentry.cli", *args],
        capture_output=True, text=True, env=dict(os.environ),
    )


@pytest.mark.parametrize("model_id", PROFILE_IDS)
def test_validate_empty_safetensors_is_anomaly(tmp_path, model_id):
    report = scanner.validate(model_id, _empty_safetensors(tmp_path))
    assert report.structure == "anomaly"
    assert any("missing_tensor" in a for a in report.anomalies), report.anomalies
    assert not report.ok


@pytest.mark.parametrize("model_id", PROFILE_IDS)
def test_validate_layerless_header_is_anomaly(tmp_path, model_id):
    path = _write_minimal_safetensors(
        tmp_path / "lm_head.safetensors", {"lm_head.weight": ("BF16", [10, 10])}
    )
    report = scanner.validate(model_id, path)
    assert report.structure == "anomaly"
    assert any("missing_tensor" in a for a in report.anomalies), report.anomalies
    assert not report.ok


def test_validate_zero_tensor_gguf_is_anomaly(tmp_path):
    report = scanner.validate("deepseek-v4", _zero_tensor_gguf(tmp_path))
    assert report.source_format == "gguf"
    assert report.structure == "anomaly"
    assert any("missing_tensor" in a for a in report.anomalies), report.anomalies
    assert not report.ok


@pytest.mark.parametrize("model_id", PROFILE_IDS)
def test_cli_empty_checkpoint_exits_nonzero(tmp_path, model_id):
    path = _empty_safetensors(tmp_path)
    validate_proc = _run_cli("validate", model_id, path)
    assert validate_proc.returncode == 1
    assert "Traceback" not in validate_proc.stderr
    scan_proc = _run_cli("scan", "--model", model_id, path)
    assert scan_proc.returncode == 1
    assert "Traceback" not in scan_proc.stderr


# --- GGUF ne[0]-first dims normalised to HF axis order (m17) --------------------

def test_gguf_tensor_shape_normalized_to_hf_order(deepseek_gguf_spec_order):
    """GGUFTensor.shape exposes HF/safetensors order (out_rank first) while
    .dims keeps the raw GGUF ne[0]-first order on disk."""
    h = gguf_reader.read_header(deepseek_gguf_spec_order)
    experts = h.tensors["blk.0.ffn_gate_exps.weight"]
    assert experts.dims == (7168, 14336, 256)
    assert experts.shape == (256, 14336, 7168)
    assert experts.ndim == 3
    q_a = h.tensors["blk.0.attn_q_a.weight"]
    assert q_a.dims == (7168, 1536)
    assert q_a.shape == (1536, 7168)


def test_validate_gguf_spec_order_dims_ok(deepseek_gguf_spec_order):
    """A spec-conforming GGUF v3 (ne[0]-first dims) validates ok with
    expert_count=256 and exits 0 for both validate and scan."""
    report = scanner.validate("deepseek-v4", deepseek_gguf_spec_order)
    assert report.source_format == "gguf"
    assert report.structure == "ok", report.anomalies
    assert report.structure_detail["anomalies"] == []
    assert report.structure_detail["expert_count"] == 256

    validate_proc = _run_cli("validate", "deepseek-v4", deepseek_gguf_spec_order)
    assert validate_proc.returncode == 0, validate_proc.stderr
    scan_proc = _run_cli("scan", "--model", "deepseek-v4", deepseek_gguf_spec_order)
    assert scan_proc.returncode == 0, scan_proc.stderr


def test_validate_gguf_hf_order_dims_flagged_malformed(deepseek_gguf_hf_order_control):
    """Control: HF-order dims placed verbatim in the file are wrong GGUF
    order, so the axis convention is enforced rather than accepted both ways."""
    report = scanner.validate("deepseek-v4", deepseek_gguf_hf_order_control)
    assert report.structure == "anomaly"
    assert any("malformed_tensor" in a for a in report.anomalies), report.anomalies
    assert not report.ok
