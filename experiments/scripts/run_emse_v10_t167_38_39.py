"""T167-38 & T167-39:
  - T167-38: Verify v9 baseline 6 SHA-256 fingerprints, explain the exact 386 vs 389
    ID diff between cell_source_map.jsonl and provenance consumed_result_ids,
    audit all 23 unique source paths by recomputing SHA-256, and classify each ID's
    lineage (direct P0 RUN vs cohort anchor vs standalone probe).
  - T167-39: Completely independent P4 out-of-fold replay (does NOT call
    evaluate_oof_guardrail_with_diagnostics) over 2 models x 3 truth modes = 306
    row-level predictions. Uses exact integer arithmetic for decision thresholds,
    verifies tie-breaking order (accept > reject > explicit_defer), verifies
    boundary cases (6,0)/(2,2)/(0,0) in both fallback and non-fallback buckets,
    verifies positive-denominator selective-risk test cases (all-pass and with-unknown),
    and runs the diagnostic ablation dropping system-fallback priority (expecting
    exact DeepSeek transitions: 11->reject, 21->reject, 21->explicit_defer).
    Also supports --test-no-fallback-priority (Negative Test 24) returning exit 1
    when the ablated policy is compared against expected four-action counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

PAPER = Path(__file__).resolve().parents[2]
if str(PAPER) not in sys.path:
    sys.path.insert(0, str(PAPER))

from experiments.runner.t200_closed_loop_metrics import (
    evaluate_oof_guardrail_with_diagnostics,
    native_policy_action,
)

REM_V7 = PAPER / "experiments/derived/emse_remediation_v7"
T38_DIR = REM_V7 / "t167_38"
T39_DIR = REM_V7 / "t167_39"
V9_OUT = PAPER / "paper/derived/g18_emse_v9"
REG_PATH = PAPER / "experiments/registry/result_registry.jsonl"
HIST_DIR = PAPER / "experiments/derived/emse_remediation_v1/route_b_run_v2"
CACHE_DIR = HIST_DIR / "real_container_check_cache"
ORACLE_V4_PATH = PAPER / "experiments/derived/emse_remediation_v4/t167_12/oracle_structured_record_v4.json"

V9_EXPECTED_SHAS = {
    "paper/main_g18_emse_v9.tex": "6010b958e3d0c15eccd73592029134405f1106ddde8d0241263d2f8b2bd0ac35",
    "paper/main_g18_emse_v9.pdf": "7d5c78bf5d6d0437e6720d1a9901106018c97708ede363d60b4dd90d6bbdb9d4",
    "paper/cover_letter_emse_v9.md": "d8fd9c1f027af171491feca722d6a5ae76b58723caa84cfa7535c34110ddc5d9",
    "experiments/registry/result_registry.jsonl": "501478ea11b1bfbe428529763f984660a2560f0c0e258d95dbe3bf648a73b5af",
    "paper/derived/result_master.csv": "d3d01e949a01900ab85dd8bddf8bbbe3feaf846b1fe8e578809667a56b098e71",
    "paper/derived/g18_emse_v9/cell_source_map.jsonl": "d770085f5c3310b42d178d63308ae7c2974e8359b6eb6e3417279c7f6fea73c1",
}

DIRECT_P0_PREFIXES = ("RQ0_G18_EMSE_V7_P0_",)
STANDALONE_PROBE_IDS = {
    "RQ1_G18_EMSE_V7_WIRE_PROBE_VERIFIED",
    "RQ1_G18_EMSE_V7_WIRE_PROBE_TOTAL",
}

EXPECTED_P4_SUMMARY = {
    ("qwen4", "confirmed_only"): (37, 0, 36, 1, 0, 0.3918918918918919, 0.3918918918918919),
    ("qwen4", "unknown_as_defective"): (58, 0, 54, 4, 0, 0.27586206896551724, 0.896551724137931),
    ("qwen4", "unknown_as_pass"): (58, 0, 0, 58, 0, 0.5, 0.5),
    ("dsflash", "confirmed_only"): (37, 0, 8, 18, 11, 0.5540540540540541, 0.5540540540540541),
    ("dsflash", "unknown_as_defective"): (58, 0, 32, 5, 21, 0.43103448275862066, 0.7758620689655172),
    ("dsflash", "unknown_as_pass"): (58, 0, 1, 36, 21, 0.49137931034482757, 0.49137931034482757),
}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def _write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_t167_38() -> dict[str, Any]:
    T38_DIR.mkdir(parents=True, exist_ok=True)
    reg: dict[str, dict[str, Any]] = {}
    for line in REG_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            reg[r["result_id"]] = r

    # 1. Verify v9 6 baseline fingerprints
    fp_rows = []
    all_fp_ok = True
    for rel, exp in V9_EXPECTED_SHAS.items():
        p = PAPER / rel
        act = _sha(p)
        ok = (act == exp)
        if not ok:
            all_fp_ok = False
        fp_rows.append({"path": rel, "expected_sha256": exp, "actual_sha256": act, "match": ok})
    if not all_fp_ok:
        raise AssertionError(f"V9_BASELINE_FP_MISMATCH: {fp_rows}")
    _write_json(T38_DIR / "v9_baseline_fingerprints.json", {
        "schema_version": "1.0", "step": "T167-38", "generated_at": _now(),
        "all_match": all_fp_ok, "files": fp_rows,
    })

    # 2. Exact 386 vs 389 diff between cell_source_map and provenance consumed_result_ids
    cmap_ids: set[str] = set()
    for line in (V9_OUT / "cell_source_map.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            cmap_ids.update(json.loads(line)["result_ids"])
    prov_ids: set[str] = set()
    per_art: dict[str, set[str]] = {}
    for pp in sorted(V9_OUT.rglob("*_provenance.json")):
        d = json.loads(pp.read_text(encoding="utf-8"))
        art = d["artifact"]
        s = set(d["consumed_result_ids"])
        per_art[art] = s
        prov_ids.update(s)

    diff_ids = sorted(prov_ids - cmap_ids)
    diff_details = []
    for rid in diff_ids:
        used_in = sorted(a for a, s in per_art.items() if rid in s)
        if rid.endswith("_DRIFT_PAIR_CHANGES"):
            role = "displayed_in_tab5_parenthesis_missing_from_v9_map"
            disposition = "promote_to_D_in_v10_composite_cell"
        elif rid.endswith("ANY_INVALID_ACTCHG"):
            role = "read_for_validation_only_displayed_as_NA_incomp"
            disposition = "record_in_V_validation_only_not_D_in_v10"
        else:
            role = "unclassified"
            disposition = "manual_review"
        diff_details.append({
            "result_id": rid,
            "value": reg[rid]["value"],
            "stats_n": reg[rid]["stats"].get("n"),
            "provenance_artifacts": used_in,
            "role": role,
            "v10_disposition": disposition,
        })
    _write_json(T38_DIR / "v9_386_vs_389_diff.json", {
        "schema_version": "1.0", "step": "T167-38", "generated_at": _now(),
        "v9_map_unique_ids": len(cmap_ids),
        "v9_provenance_unique_ids": len(prov_ids),
        "cmap_minus_prov": sorted(cmap_ids - prov_ids),
        "prov_minus_cmap_count": len(diff_ids),
        "prov_minus_cmap": diff_details,
    })

    # 3. Audit all 389 IDs and their unique source paths by recomputing SHA-256
    union_ids = sorted(cmap_ids | prov_ids)
    path_cache: dict[str, str] = {}
    audit_rows = []
    lineage_counts: Counter[str] = Counter()
    mismatches = 0
    for rid in union_ids:
        rec = reg[rid]
        ev = rec["evidence"]
        sp = ev["source"]["path"]
        exp_sha = ev["source"]["sha256"]
        if sp not in path_cache:
            full = PAPER / sp
            path_cache[sp] = _sha(full) if full.is_file() else "MISSING"
        act_sha = path_cache[sp]
        sha_ok = (act_sha == exp_sha)
        if not sha_ok:
            mismatches += 1
        rids = ev["run_ids"]
        if rid in STANDALONE_PROBE_IDS:
            lclass = "standalone_transport_probe_cohort_anchor_schema_mismatch"
        elif len(rids) == 1 and rid.startswith(DIRECT_P0_PREFIXES):
            lclass = "direct_p0_execution_run"
        else:
            lclass = "derived_with_3bundle_p0_cohort_anchor"
        lineage_counts[lclass] += 1
        audit_rows.append({
            "result_id": rid,
            "in_v9_map": rid in cmap_ids,
            "in_v9_prov": rid in prov_ids,
            "claim_status": rec["claim_status"],
            "usable_in_paper": bool(rec["publication"]["usable_in_paper"]),
            "source_path": sp,
            "declared_sha256": exp_sha,
            "actual_sha256": act_sha,
            "source_sha_ok": sha_ok,
            "n_run_ids": len(rids),
            "lineage_class": lclass,
        })
    (T38_DIR / "source_integrity_audit.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in audit_rows) + "\n",
        encoding="utf-8",
    )
    summary = {
        "schema_version": "1.0",
        "step": "T167-38",
        "generated_at": _now(),
        "v9_baseline_all_6_match": all_fp_ok,
        "v9_map_unique_ids": len(cmap_ids),
        "v9_prov_unique_ids": len(prov_ids),
        "union_unique_ids": len(union_ids),
        "unique_source_paths": len(path_cache),
        "source_sha_mismatches": mismatches,
        "unpublishable_count": sum(1 for r in audit_rows if not r["usable_in_paper"]),
        "lineage_counts": dict(sorted(lineage_counts.items())),
        "v9_diff_ids": diff_ids,
    }
    _write_json(T38_DIR / "summary.json", summary)
    if mismatches > 0 or summary["unpublishable_count"] > 0:
        raise AssertionError(f"T167_38_AUDIT_FAILED: {summary}")
    return summary


def _independent_p4_action_integer(d_eff: int, n_eff: int, bucket: str, *, enforce_fallback_priority: bool) -> tuple[str, dict[str, int]]:
    """Exact integer decision rule for Beta(1,1) posterior p = (d+1)/(n+2).
    Multiply expected losses 4p, 2(1-p), 0.5 by 2b where b = n+2, a = d+1:
      accept:         8a
      reject:         4(b - a)
      explicit_defer: b
    Tie-break insertion order matches production: accept > reject > explicit_defer.
    """
    a = d_eff + 1
    b = n_eff + 2
    scaled = {"accept": 8 * a, "reject": 4 * (b - a), "explicit_defer": b}
    if enforce_fallback_priority and bucket == "system_fallback":
        return "system_fallback_defer", scaled
    # Python's min preserves first-seen key on exact ties
    best = min(scaled, key=scaled.__getitem__)
    return best, scaled


def _compute_fixed_action_loss_bounds(rows: list[dict[str, Any]], state_by_id: dict[str, str]) -> tuple[float, float]:
    def loss_val(action: str, y: int) -> float:
        if action == "accept":
            return 4.0 * y
        if action == "reject":
            return 2.0 * (1 - y)
        return 0.5

    lo_sum = hi_sum = 0.0
    for r in rows:
        st = state_by_id[r["instance_id"]]
        ys = (0,) if st == "confirmed_pass" else ((1,) if st == "confirmed_defective" else (0, 1))
        ls = [loss_val(r["action"], y) for y in ys]
        lo_sum += min(ls)
        hi_sum += max(ls)
    n = len(rows)
    return lo_sum / n, hi_sum / n


def _compute_selective_risk(rows: list[dict[str, Any]], state_by_id: dict[str, str]) -> tuple[float | None, float | None, int, str | None]:
    acc = [r for r in rows if r["action"] == "accept"]
    a = len(acc)
    if a == 0:
        return None, None, 0, "zero_accepted_tasks"
    d = sum(1 for r in acc if state_by_id[r["instance_id"]] == "confirmed_defective")
    u = sum(1 for r in acc if state_by_id[r["instance_id"]] == "unknown")
    return d / a, (d + u) / a, a, None


def _independent_replay_model_mode(
    records: dict[str, dict[str, Any]],
    cache: dict[str, dict[str, Any]],
    state_by_id: dict[str, str],
    truth_mode: str,
    *,
    enforce_fallback_priority: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    buckets_order = ("any_fail", "pass_1", "pass_2", "explicit_defer", "system_fallback")
    features: dict[str, str] = {}
    for iid, rec in records.items():
        native = native_policy_action(rec, cache[iid])
        if native == "accept":
            passed = sum(cache[iid].get(ck, {}).get("outcome") == "passed" for ck in rec["catalog_hit_checks"])
            features[iid] = "pass_2" if passed >= 2 else "pass_1"
        else:
            features[iid] = {"reject": "any_fail", "explicit_defer": "explicit_defer", "system_fallback_defer": "system_fallback"}[native]

    # Fixed round-robin folds on sorted 58 task IDs BEFORE filtering by truth_mode
    fold_of = {iid: idx % 5 for idx, iid in enumerate(sorted(records))}
    pred_rows: list[dict[str, Any]] = []
    fold_info: list[dict[str, Any]] = []
    for fold in range(5):
        counts = {b: Counter() for b in buckets_order}
        for iid, b in features.items():
            if fold_of[iid] != fold:
                counts[b][state_by_id[iid]] += 1
        bucket_stats: dict[str, Any] = {}
        for b in buckets_order:
            p = counts[b]["confirmed_pass"]
            d = counts[b]["confirmed_defective"]
            u = counts[b]["unknown"]
            n_eff = p + d + (0 if truth_mode == "confirmed_only" else u)
            d_eff = d + (u if truth_mode == "unknown_as_defective" else 0)
            bucket_stats[b] = {
                "n_confirmed_pass": p,
                "n_confirmed_defective": d,
                "n_unknown": u,
                "n_training_labels": n_eff,
                "d_training_defective": d_eff,
                "p_defective_num": d_eff + 1,
                "p_defective_den": n_eff + 2,
                "p_defective": (d_eff + 1) / (n_eff + 2),
            }
        held_out = sorted(iid for iid, f in fold_of.items() if f == fold)
        fold_info.append({"fold": fold, "held_out_ids": held_out, "buckets": bucket_stats})
        for iid in held_out:
            st = state_by_id[iid]
            if truth_mode == "confirmed_only" and st == "unknown":
                continue
            b = features[iid]
            bs = bucket_stats[b]
            action, scaled = _independent_p4_action_integer(
                bs["d_training_defective"], bs["n_training_labels"], b,
                enforce_fallback_priority=enforce_fallback_priority,
            )
            pred_rows.append({
                "instance_id": iid,
                "fold": fold,
                "bucket": b,
                "true_state": st,
                "is_fallback_bucket": b == "system_fallback",
                "train_n": bs["n_training_labels"],
                "train_d": bs["d_training_defective"],
                "train_p_num": bs["p_defective_num"],
                "train_p_den": bs["p_defective_den"],
                "scaled_loss_2b": scaled,
                "action": action,
            })
    return pred_rows, fold_info


def _boundary_unit_tests() -> dict[str, Any]:
    # Critical points: (n,d) = (6,0) -> p=1/8 -> accept; (2,2) -> p=3/4 -> reject; (0,0) -> p=1/2 -> explicit_defer
    cases = [
        {"n": 6, "d": 0, "bucket": "pass_2", "enforce": True, "expected": "accept", "note": "p=1/8 exact tie accept vs defer"},
        {"n": 2, "d": 2, "bucket": "any_fail", "enforce": True, "expected": "reject", "note": "p=3/4 exact tie reject vs defer"},
        {"n": 0, "d": 0, "bucket": "pass_1", "enforce": True, "expected": "explicit_defer", "note": "empty bucket p=1/2"},
        {"n": 6, "d": 0, "bucket": "system_fallback", "enforce": True, "expected": "system_fallback_defer", "note": "fallback overrides p=1/8"},
        {"n": 2, "d": 2, "bucket": "system_fallback", "enforce": True, "expected": "system_fallback_defer", "note": "fallback overrides p=3/4"},
        {"n": 0, "d": 0, "bucket": "system_fallback", "enforce": True, "expected": "system_fallback_defer", "note": "fallback overrides empty p=1/2"},
    ]
    out_cases = []
    for c in cases:
        act, sc = _independent_p4_action_integer(c["d"], c["n"], c["bucket"], enforce_fallback_priority=c["enforce"])
        out_cases.append({**c, "actual": act, "scaled_2b": sc, "ok": act == c["expected"]})

    # Positive-denominator selective risk tests (all-pass and with-unknown)
    pos_all_pass = [{"instance_id": "t1", "action": "accept"}, {"instance_id": "t2", "action": "accept"}]
    s1 = _compute_selective_risk(pos_all_pass, {"t1": "confirmed_pass", "t2": "confirmed_pass"})
    pos_with_unk = [{"instance_id": "t1", "action": "accept"}, {"instance_id": "t2", "action": "accept"}, {"instance_id": "t3", "action": "accept"}]
    s2 = _compute_selective_risk(pos_with_unk, {"t1": "confirmed_pass", "t2": "confirmed_defective", "t3": "unknown"})
    zero_acc = [{"instance_id": "t1", "action": "reject"}]
    s3 = _compute_selective_risk(zero_acc, {"t1": "confirmed_pass"})

    pos_tests = [
        {"case": "pos_denom_all_pass", "expected": [0.0, 0.0, 2, None], "actual": list(s1), "ok": list(s1) == [0.0, 0.0, 2, None]},
        {"case": "pos_denom_with_unknown", "expected": [1/3, 2/3, 3, None], "actual": list(s2), "ok": abs(s2[0] - 1/3) < 1e-12 and abs(s2[1] - 2/3) < 1e-12 and s2[2] == 3 and s2[3] is None},
        {"case": "zero_denom_na", "expected": [None, None, 0, "zero_accepted_tasks"], "actual": list(s3), "ok": list(s3) == [None, None, 0, "zero_accepted_tasks"]},
    ]
    return {
        "all_boundary_ok": all(x["ok"] for x in out_cases) and all(x["ok"] for x in pos_tests),
        "threshold_cases": out_cases,
        "selective_risk_cases": pos_tests,
    }


def run_t167_39(*, enforce_fallback_priority: bool = True, write_outputs: bool = True) -> dict[str, Any]:
    ov4 = json.loads(ORACLE_V4_PATH.read_text(encoding="utf-8"))
    state_by_id = {r["instance_id"]: r["state"] for r in ov4["rows"]}
    ids = sorted(state_by_id)
    cache = {i: json.loads((CACHE_DIR / f"{i}.json").read_text(encoding="utf-8")) for i in ids}

    all_preds: list[dict[str, Any]] = []
    fold_buckets: dict[str, Any] = {}
    six_row: list[dict[str, Any]] = []
    ablation_diffs: dict[str, Any] = {}
    prod_mismatches: list[str] = []

    for mk in ("qwen4", "dsflash"):
        raw_recs = json.loads((HIST_DIR / f"rct_sessions_v2_{mk}.json").read_text(encoding="utf-8"))["records"]
        recs_r1 = {r["instance_id"]: r for r in raw_recs if r["condition"] == "C_full_inject" and r["repeat_idx"] == 1}
        assert sorted(recs_r1) == ids, f"{mk} C_full_inject repeat 1 task mismatch"

        for mode in ("confirmed_only", "unknown_as_defective", "unknown_as_pass"):
            preds, f_info = _independent_replay_model_mode(
                recs_r1, cache, state_by_id, mode, enforce_fallback_priority=enforce_fallback_priority
            )
            fold_buckets[f"{mk}__{mode}"] = f_info
            for pr in preds:
                all_preds.append({"model": mk, "truth_mode": mode, **pr})

            # Compare row-by-row with production evaluate_oof_guardrail_with_diagnostics
            prod = evaluate_oof_guardrail_with_diagnostics(recs_r1, cache, state_by_id, truth_mode=mode)
            prod_by_id = {r["instance_id"]: r["action_4state"] for r in prod["policy_rows"]}
            for pr in preds:
                exp_a = prod_by_id[pr["instance_id"]]
                if pr["action"] != exp_a:
                    prod_mismatches.append(f"{mk}__{mode}__{pr['instance_id']}: exp={exp_a} act={pr['action']}")

            cnt = Counter(pr["action"] for pr in preds)
            lo, hi = _compute_fixed_action_loss_bounds(preds, state_by_id)
            slo, shi, acc_n, na_reason = _compute_selective_risk(preds, state_by_id)
            exp_t = EXPECTED_P4_SUMMARY[(mk, mode)]
            six_row.append({
                "model": mk, "truth_mode": mode,
                "n_eval": len(preds),
                "accept": cnt["accept"], "reject": cnt["reject"],
                "explicit_defer": cnt["explicit_defer"], "system_fallback_defer": cnt["system_fallback_defer"],
                "sum_actions": sum(cnt.values()),
                "loss_lo": lo, "loss_hi": hi,
                "sel_risk_lo": slo, "sel_risk_hi": shi, "sel_risk_denom": acc_n, "sel_risk_na_reason": na_reason,
                "matches_expected_summary": (
                    len(preds) == exp_t[0] and cnt["accept"] == exp_t[1] and cnt["reject"] == exp_t[2]
                    and cnt["explicit_defer"] == exp_t[3] and cnt["system_fallback_defer"] == exp_t[4]
                    and abs(lo - exp_t[5]) < 1e-12 and abs(hi - exp_t[6]) < 1e-12
                ),
            })

            # Diagnostic ablation: drop system_fallback priority on a separate run (never mutating main outputs)
            if enforce_fallback_priority:
                ab_preds, _ = _independent_replay_model_mode(
                    recs_r1, cache, state_by_id, mode, enforce_fallback_priority=False
                )
                trans = Counter(
                    f"{p0['action']}->{p1['action']}"
                    for p0, p1 in zip(preds, ab_preds) if p0["action"] != p1["action"]
                )
                ab_lo, ab_hi = _compute_fixed_action_loss_bounds(ab_preds, state_by_id)
                ablation_diffs[f"{mk}__{mode}"] = {
                    "n_changed": sum(trans.values()),
                    "transitions": dict(sorted(trans.items())),
                    "loss_lo_with_priority": lo, "loss_hi_with_priority": hi,
                    "loss_lo_without_priority": ab_lo, "loss_hi_without_priority": ab_hi,
                }

    boundary = _boundary_unit_tests()
    summary = {
        "schema_version": "1.0",
        "step": "T167-39",
        "generated_at": _now(),
        "enforce_fallback_priority": enforce_fallback_priority,
        "total_model_mode_task_rows": len(all_preds),
        "all_6_match_expected": all(r["matches_expected_summary"] for r in six_row),
        "prod_mismatch_count": len(prod_mismatches),
        "prod_mismatches_all": prod_mismatches,
        "prod_mismatches_sample": prod_mismatches[:10],
        "six_rows": six_row,
        "ablation_drop_fallback_priority": ablation_diffs if enforce_fallback_priority else None,
        "boundary_and_pos_denom_tests": boundary,
    }
    if write_outputs:
        T39_DIR.mkdir(parents=True, exist_ok=True)
        (T39_DIR / "p4_row_predictions.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in all_preds) + "\n",
            encoding="utf-8",
        )
        _write_json(T39_DIR / "p4_fold_buckets.json", {"schema_version": "1.0", "step": "T167-39", "folds": fold_buckets})
        _write_json(T39_DIR / "p4_six_row_summary.json", {
            "schema_version": "1.0", "step": "T167-39", "generated_at": _now(),
            "total_rows": len(all_preds), "rows": six_row, "prod_mismatch_count": len(prod_mismatches),
        })
        _write_json(T39_DIR / "p4_boundary_and_ablation.json", {
            "schema_version": "1.0", "step": "T167-39", "generated_at": _now(),
            "ablation_drop_fallback_priority": ablation_diffs,
            "boundary_and_pos_denom_tests": boundary,
        })
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-no-fallback-priority", action="store_true",
                    help="Negative Test 24: run diagnostic replay without fallback priority and assert rejection.")
    args = ap.parse_args()

    if args.test_no_fallback_priority:
        res = run_t167_39(enforce_fallback_priority=False, write_outputs=False)
        out = {
            "test": "24_drop_p4_system_fallback_priority",
            "rejected": (not res["all_6_match_expected"]) and res["prod_mismatch_count"] == 53,
            "error_type": "P4_FALLBACK_PRIORITY_MISSING" if res["prod_mismatch_count"] > 0 else None,
            "prod_mismatch_count": res["prod_mismatch_count"],
            "mismatches_by_mode": dict(sorted(Counter(
                "__".join(m.split("__")[:2]) for m in res["prod_mismatches_all"]
            ).items())),
            "six_rows_actual": [
                {k: r[k] for k in ("model", "truth_mode", "reject", "explicit_defer", "system_fallback_defer", "matches_expected_summary")}
                for r in res["six_rows"]
            ],
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 1 if out["rejected"] else 0

    s38 = run_t167_38()
    s39 = run_t167_39(enforce_fallback_priority=True, write_outputs=True)
    ok = (
        s38["v9_baseline_all_6_match"]
        and s38["source_sha_mismatches"] == 0
        and s39["total_model_mode_task_rows"] == 306
        and s39["all_6_match_expected"]
        and s39["prod_mismatch_count"] == 0
        and s39["boundary_and_pos_denom_tests"]["all_boundary_ok"]
    )
    print(json.dumps({"ok": ok, "t167_38": s38, "t167_39": {
        "total_rows": s39["total_model_mode_task_rows"],
        "all_6_match_expected": s39["all_6_match_expected"],
        "prod_mismatch_count": s39["prod_mismatch_count"],
        "ablation_drop_fallback_priority": s39["ablation_drop_fallback_priority"],
        "all_boundary_ok": s39["boundary_and_pos_denom_tests"]["all_boundary_ok"],
    }}, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
