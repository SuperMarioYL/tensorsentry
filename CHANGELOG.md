# Changelog

All notable changes to TensorSentry are documented here. Versions follow
[semver](https://semver.org/); the format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.5.0] — 2026-12-20

### Fixed

- **Genuine GGUF checkpoints now validate structurally.** GGUF stores tensor
  dimensions ne[0]-first, but `GGUFTensor.shape` returned them unchanged while
  the validator applies HF/safetensors axis semantics, so a spec-conforming
  GGUF v3 DeepSeek-V4 file reported rank mismatches on every 2-D tensor and
  read the input width as the expert count. `GGUFTensor.shape` now returns HF
  order (`tuple(reversed(self.dims))`) while `.dims` keeps the raw order; the
  GGUF fixture writer emits GGUF-spec dims so the checked-in fixtures exercise
  real files, and HF-order dims are flagged as malformed.
- **The built-in pickle fallback classifies dotted dangerous globals.** Entries
  such as `builtins.eval`, `builtins.exec` and `builtins.compile` fell through
  to innocuous because `_classify` never tested the exact qualified name, so a
  protocol-4 eval pickle verdicted `pickle_found` when picklescan was
  unavailable or raised. Exact qualified names now match in both
  `DANGEROUS_MODULES` and `SUSPICIOUS_MODULES`; bare module prefixes such as
  `os` keep their existing semantics.
- **A corrupt or unreadable `model.safetensors.index.json` is a reader error.**
  A truncated, BOM-prefixed, non-object, non-dict-weight_map or permission-
  denied index was treated as absent and fell back to no-index globbing, so an
  incomplete shard set could validate `ok`. Only an absent index returns
  `None`; any malformed index raises `SafetensorsError` naming the file, which
  surfaces as a `reader_error` anomaly and a non-zero exit.
- **An unreadable pickle fails closed.** With the built-in fallback active, a
  permission-denied pickle returned `exploit: clean` and exit 0, and an
  unreadable subdirectory was silently skipped by `os.walk`. Read failures now
  yield `exploit: suspect` with a `cannot read <path>` reason, walk errors are
  propagated via `onerror`, and merged results preserve the non-clean status.
- **An empty or layer-less weight artifact is a structural anomaly.** A valid
  zero-tensor safetensors container, a zero-tensor GGUF, or a header containing
  only non-layer tensors validated `ok` for every profile because min_matches
  coverage was skipped for layer-scoped specs. Required specs are now counted
  across the whole checkpoint before the per-layer walk, emitting
  `missing_tensor` anomalies when the total is below min_matches.
- **A nonexistent path fails the programmatic API.** `scanner.scan` and
  `scanner.validate` returned `unknown_profile` with a clean exploit verdict
  for paths without a weight suffix, and `pickle_scan.scan_path` reported
  `clean` for a missing path. Missing inputs now surface a `reader_error`
  structure anomaly with `report.ok == False`, and `scan_path` reports a
  non-clean skipped verdict.
- **`validate` with an explicit profile fails on non-weight input.** A
  directory containing only a pickle or a plain text file rendered
  `overall: OK` and exited 0 because `unknown_profile` was exempt from the
  failure gate. `Scanner.validate` now surfaces a `reader_error` structure
  anomaly for a non-container, and `validate` exits non-zero whenever the
  structure is not `ok` or anomalies are present. `scan`'s exploit-only
  fallback without `--model` is unchanged.

## [0.4.0] — 2026-11-16

### Fixed

- **A layer whose entire MoE expert bank was removed no longer validates
  `ok`.** The expert census only compared layers it had already seen expert
  tensors for, and the per-layer `moe` completeness rule was satisfied by the
  router alone — so stripping every `model.layers.N.mlp.experts.*` tensor (or
  the batched `experts.gate_proj` bank) from one layer passed silently. Every
  layer that keeps its router must now also expose its expert tensors;
  `missing_experts` names the layer otherwise. Router-less layers remain
  sharding-tolerant.
- **A partial download no longer validates `ok`.** When
  `model.safetensors.index.json` is present, `read_directory()` used to skip
  shards the index names but that are not on disk and validate the remaining
  subset. Because whole missing layers are tolerated for legitimate sharding,
  an interrupted ModelScope pull passed the pre-load gate. Index-referenced
  shards must now exist; a missing one is a `reader_error` anomaly and the CLI
  exits non-zero.
- **The built-in pickle fallback detects protocol-0/1 code-exec pickles.**
  Protocol 0/1 streams carry no `PROTO` opcode and begin with `GLOBAL`
  (`c<module>\n<name>\n`), which the magic probe rejected, so an `os.system`
  gadget serialized with `protocol=0` verdict `clean` when `picklescan` was
  unavailable. A leading `GLOBAL` is now recognised, and the probe reads a
  bounded 256-byte window so longer module names are covered.
- **A picklescan exception now falls back to the built-in scanner.** The
  primary path caught every exception and returned `clean`, so an unscanned or
  unparseable artifact could be reported as having no exploit. It now delegates
  to the built-in scanner, preserving the documented "always produces an
  exploit verdict" contract.

## [0.3.0] — 2026-10-13

### Fixed

- **Per-layer completeness is now enforced for every profile category, not
  just MLA.** A Kimi K3 or Qwen3.7 layer whose entire attention block (or
  entire MoE block) had been quietly removed validated as `ok` — the
  completeness walk only covered the DeepSeek-V4 MLA category. A layer present
  in the checkpoint but carrying none of a category's required tensors is now
  flagged `missing_attention` / `missing_moe` (a partial set is
  `incomplete_attention` / `incomplete_moe`); present-only specs declared with
  `min_matches=0` (e.g. Qwen shared experts) stay exempt.
- **An unreadable shard no longer crashes the scan.** Scanning a directory
  that contained one permission-denied `.safetensors` shard escaped as a raw
  `PermissionError` traceback. Reader `OSError`s now surface as a
  `reader_error` structure anomaly with a non-zero exit, matching the corrupt-
  artifact contract.
- **Unknown profile ids are rejected as usage errors.** `tensorsentry validate
  <typo>` and `tensorsentry scan --model <typo>` exited 0 as
  `unknown_profile`, silently passing CI gates on a mistyped profile name.
  They now exit 2 with the list of valid profiles. Omitting `--model` keeps
  the documented exploit-only scan; the Python API's `unknown_profile` verdict
  is unchanged.

### Added

- GitHub releases now attach the wheel, sdist and SHA-256 checksums built on
  the tag run — the v0.2.0 release shipped with zero assets because the
  workflow only produced a CI artifact.

## [0.2.0] — 2026-09-09

### Fixed

- **Corrupt or malformed weight artifacts now fail the scan instead of passing
  silently or crashing.** Previously a `.safetensors`/`.gguf` file that claimed
  a known weight format but could not be parsed (truncated download, tampered
  header) produced `structure: unknown_profile` with no anomalies and exit
  code 0 from both `tensorsentry scan` and `tensorsentry validate`; a GGUF
  with a string-typed `general.alignment` field crashed with a raw
  `ValueError` traceback. Reader errors are now surfaced as a `reader_error`
  structure anomaly and the CLI exits non-zero, while paths that are not
  weight containers at all keep the exploit-only fallback (a mislabelled
  pickle is still a real attack shape).
- **Deterministic directory handling + GGUF directory support.** A directory
  containing both `.safetensors` and `.gguf` files picked its format by
  arbitrary `os.listdir` order, and directories of `.gguf` files could not be
  structurally scanned at all. Format detection is now deterministic
  (safetensors first) and all `*.gguf` files in a directory are merged and
  validated in one pass.
- **Built-in pickle fallback now detects modern pickles.** When the
  `picklescan` library is unavailable, the built-in `pickletools` fallback
  failed to resolve `STACK_GLOBAL` operands (used by every Python 3 default
  protocol-2+ pickle), so `os.system` code-exec gadgets were classified as
  innocuous and malicious pickles verdicted `pickle_found` instead of
  `suspect`. Operands are now resolved by walking back through string pushes
  and the memo (the same technique the library uses); stack-computed operands
  are treated as suspicious rather than trusted.
- **Fallback robustness:** distinct globals from the same module are no longer
  deduplicated into one finding; non-pickle files are no longer read fully
  into memory before being verdicted clean; the fallback directory scan now
  also covers `.dat`/`.data`/`.joblib`/`.ckpt` files like the primary path.
- **MLA layer completeness.** A transformer layer whose entire MLA attention
  block was stripped (MoE left intact) validated as `ok`, contradicting the
  documented per-layer completeness contract. Such layers are now flagged with
  a `missing_mla` anomaly; sharding tolerance is unchanged (only whole missing
  layers are tolerated).

### Changed

- Pinned `picklescan>=0.0.21,<2` — the wrapper is verified against the 1.x
  API surface; future majors are opted into deliberately rather than by
  dependency drift.

## [0.1.0] — 2026-08-01

### Added

- Initial release: per-model MoE/MLA tensor-structure validation for
  DeepSeek-V4, Kimi K3 and Qwen3.7 against `.safetensors` and `.gguf`
  checkpoints (header-only parsing), pickle/code-exec exploit detection
  wrapping `picklescan`, and a `scan`/`validate`/`profiles` CLI with rich and
  JSON output.
