# Standalone Offline Replication Package — EMSE Submission (v11)

This package supports zero-network, clean-room offline verification and PDF recompilation for the manuscript submitted to *Empirical Software Engineering* (Springer Nature):

> **Title:** *Auditing Evaluation Validity, Oracle Attribution, and Selection-to-Action Drift in Skill-Guided Automated Program Repair*  
> **Authors:** Honglei Shi (Corresponding Author), Juanjuan Zhao (Taiyuan University of Technology, Taiyuan, China)  
> **Release:** `emse-v11` (no API keys, no Docker daemon, and no external network access required)

---

## 1. Package Contents

| Path | Description |
| :--- | :--- |
| `MANIFEST.sha256` | SHA-256 checksums for every file inside this archive |
| `LICENSE`, `DATA_LICENSE.md` | Software and data licensing terms |
| `paper/main_g18_emse_v11.tex`, `paper/main_g18_emse_v11.pdf` | Reviewed audit manuscript source and 14-page A4 PDF (pre-declaration baseline) |
| `paper/references.bib` | BibTeX bibliography (28 cited entries) |
| `paper/derived/result_master.csv` | Flat CSV export of the governed result registry (637 rows) |
| `paper/derived/g18_emse_v11/` | Single-source LaTeX macros, 6 tables, 3 vector PDF + PNG figures, 10 `_provenance.json` companions, and `cell_source_map.jsonl` (447 positions) |
| `experiments/registry/result_registry.jsonl` | Single-source-of-truth result registry (637 records, 0 conflicts) |
| `experiments/runs/RUN-*/raw/p0_env_verification.json` | Three active offline P0 container verification artifacts |
| `experiments/derived/emse_remediation_v3/oracle/logs/` | 116 archived dual-stage oracle phase logs (SHA-256 verified) |
| `experiments/derived/emse_remediation_v1/route_b_run_v2/` | Archived `rct_sessions_v2_{qwen4,dsflash}.json` (1,740 sessions) and 116 `real_container_check_cache/*.json` entries |
| `experiments/derived/emse_remediation_v7/t167_39/` | Independent 306-row `P4` out-of-fold replay outputs and ablation records |
| `experiments/derived/` (25 unique source files) | All 25 source files referenced by the 416 unique registry IDs used in the manuscript artifacts |
| `experiments/runner/` | Minimal pure-stdlib adjudication and policy helpers (`t199_three_state_oracle.py`, `t200_closed_loop_metrics.py`) |
| `experiments/scripts/verify_emse_v11_bundle.py` | Independent bundle verifier + 25 isolated negative tests |
| `experiments/scripts/run_emse_v10_t167_38_39.py` | Independent `P4` out-of-fold replay and fallback-priority diagnostic script |

---

## 2. Clean-Room Offline Verification Commands

Extract the archive into an empty directory and run all commands from the extracted `mypaper/` directory (Python >= 3.11; standard library only for verification scripts; LaTeX with `natbib`/`booktabs`/`mathptmx` for optional PDF compilation):

```bash
# 1. Verify archive integrity (all files match MANIFEST.sha256)
sha256sum -c MANIFEST.sha256

# 2. Run the independent bundle verifier and all 25 artifact negative tests
#    (--skip-git-head is used because this standalone archive omits .git/)
PYTHONPATH=. python3 experiments/scripts/verify_emse_v11_bundle.py \
  --skip-git-head --run-negative-tests

# 3. Run the standalone P4 fallback-priority diagnostic ablation
#    (expected exit code 1: rejected=true, P4_FALLBACK_PRIORITY_MISSING, 53 shifts: 11/21/21)
PYTHONPATH=. python3 experiments/scripts/run_emse_v10_t167_38_39.py \
  --test-no-fallback-priority

# 4. (Optional) Recompile the 14-page A4 manuscript PDF from source
(cd paper && pdflatex -interaction=nonstopmode main_g18_emse_v11.tex \
  && bibtex main_g18_emse_v11 \
  && pdflatex -interaction=nonstopmode main_g18_emse_v11.tex \
  && pdflatex -interaction=nonstopmode main_g18_emse_v11.tex)
```

---

## 3. Verified Scope and Explicit Limitations

- **Verified offline inside this package:**
  - `116/116` archived phase-log SHA-256 digests.
  - `416/416` consumed registry IDs' on-disk source-file SHA-256 digests across `25` unique paths.
  - `8` core registered metrics independently recomputed from raw structured records, sessions, and cache (<= `1e-12`).
  - `447/447` expected versus mapped positions (`441` rendered LaTeX macro and Table 1–6 body positions reverse-checked against actual `.tex` files, including both sides of Table 5's `Restore / Static Sub` column and all 14 `Sel_Risk` cells in Table 6, plus `6` figure series and `76` numeric elements).
  - `25/25` artifact-verifier negative tests rejected in isolated temporary directories.
  - Standalone `P4` fallback-priority ablation check (`53` action shifts across `306` model-by-mode rows, all in DeepSeek's `153` rows; `21` fallback rows in `unknown_as_pass` turn into explicit deferrals while mean loss stays `[0.491, 0.491]`).
- **Explicitly not claimed or included:**
  - Automated raw stdout re-parsing of all 49 Django container logs from scratch.
  - Live model execution, Docker image pulls, or online round-2 repair evaluation.
  - `git show <git_head>:<generator>` verification (requires the full Git repository; skipped cleanly via `--skip-git-head` in this standalone archive).
  - Historical `max_tokens` deviation (`870/870` DeepSeek sessions ran with `2,048` vs. frozen `1,024`) and unconfirmed cache bindings (`249/284` entries lacking recorded `patch_sha256`) are preserved as archived facts and never backfilled.
