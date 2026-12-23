"""T200: 闭环终点指标、Always_Defer 对照、同对照损失恒等式与单槽反事实三对照模块。

解决 EMSE-04 / EMSE-06 / EMSE-07：
1. T200-01: 固定动作与分母字典，严格区分候选正确（candidate_correct）与实际正确提交（auto_submitted_correct），
   以及误放（FA）、错拒（FR）、暂缓（defer）、二轮触发与二轮修复成功；
2. T200-02: 引入 Always_Defer 基线，零接受时条件选择风险记为 None ("NA")，绝不记为 0.0%；
3. T200-04: 在同一对照内分列平均 Jaccard 距离、集合变化率、仅顺序变化率与动作转移率，并验证总损失恒等式；
4. T200-05: 区分全部有害转移与单槽可操作子集，比较恢复原检查、等预算任一通过检查与不恢复；缺失 srog_map 标 NA。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum
from random import Random
from typing import Any, Callable, Mapping, Sequence


METRIC_DICTIONARY: dict[str, dict[str, str]] = {
    "candidate_correct_count": {
        "definition": "Number of tasks whose round-1 candidate patch is correct under the oracle (independent of policy action).",
        "denominator": "N (total enrolled tasks)",
    },
    "auto_submitted_correct_count": {
        "definition": "Number of tasks where policy action == 'accept' AND candidate patch is correct.",
        "denominator": "N (total enrolled tasks)",
    },
    "false_accept_total": {
        "definition": "Number of tasks where policy action == 'accept' AND candidate patch is NOT confirmed correct.",
        "denominator": "N (total enrolled tasks)",
    },
    "false_accept_among_defective": {
        "definition": "false_accept_total divided by number of defective tasks.",
        "denominator": "N_defective (or NA if 0)",
    },
    "conditional_selective_risk": {
        "definition": "false_accept_total / accepted_count; strictly undefined (None / 'NA') when accepted_count == 0.",
        "denominator": "accepted_count (NA if 0)",
    },
    "false_reject_count": {
        "definition": "Number of tasks where policy action == 'reject' AND candidate patch is correct.",
        "denominator": "N (total enrolled tasks)",
    },
    "defer_count": {
        "definition": "Number of tasks where policy action == 'defer' (human review cost unmeasured unless explicitly metered).",
        "denominator": "N (total enrolled tasks)",
    },
    "round2_triggered_count": {
        "definition": "Number of tasks that entered budgeted round-2 repair.",
        "denominator": "N (total enrolled tasks)",
    },
    "round2_resolved_count": {
        "definition": "Number of tasks that entered round-2 AND newly achieved confirmed_pass.",
        "denominator": "round2_triggered_count (or N)",
    },
    "effective_end_to_end_resolved_count": {
        "definition": "auto_submitted_correct_count + round2_resolved_count (NEVER inherits r1_resolved for deferred/rejected tasks).",
        "denominator": "N (total enrolled tasks)",
    },
}


def compute_decision_loss_value(
    action: str,
    is_defective: bool,
    *,
    w_fa: float = 4.0,
    w_fr: float = 2.0,
    w_defer: float = 0.5,
) -> float:
    act = str(action).lower()
    if act == "defer":
        return float(w_defer)
    if act == "accept":
        return float(w_fa) if is_defective else 0.0
    if act == "reject":
        return 0.0 if is_defective else float(w_fr)
    raise ValueError(f"unknown action: {action!r}")


def evaluate_policy_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    policy_name: str,
    w_fa: float = 4.0,
    w_fr: float = 2.0,
    w_defer: float = 0.5,
    three_state_by_id: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """T200-01/02/03: 用严格分离的终点定义评估单个策略的逐题动作列表。"""
    n = len(rows)
    if n == 0:
        raise ValueError("empty policy rows")

    cand_correct = 0
    accepted = 0
    auto_submitted_correct = 0
    false_accept = 0
    rejected = 0
    false_reject = 0
    deferred = 0
    r2_triggered = 0
    r2_resolved = 0
    loss_sum = 0.0
    legacy_final_resolved_count = 0
    wall_s_sum = 0.0
    r2_wall_s_sum = 0.0
    tokens_sum = 0
    usd_sum = 0.0

    # 三态边界统计（若提供 T199 三态表）
    accepted_confirmed_pass = 0
    accepted_confirmed_defective = 0
    accepted_unknown = 0

    for r in rows:
        iid = str(r.get("instance_id") or "")
        act = str(r.get("r1_decision") or r.get("action") or "").lower()
        r1_ok = bool(r.get("r1_resolved"))
        is_defective = not r1_ok
        r2_trig = bool(r.get("r2_triggered"))
        r2_ok = bool(r.get("r2_resolved")) if "r2_resolved" in r else (r2_trig and bool(r.get("final_resolved")) and not r1_ok)

        if r1_ok:
            cand_correct += 1
        if bool(r.get("final_resolved")):
            legacy_final_resolved_count += 1

        if act == "accept":
            accepted += 1
            if r1_ok:
                auto_submitted_correct += 1
            else:
                false_accept += 1
            if three_state_by_id and iid in three_state_by_id:
                st = three_state_by_id[iid]
                if st == "confirmed_pass":
                    accepted_confirmed_pass += 1
                elif st == "confirmed_defective":
                    accepted_confirmed_defective += 1
                else:
                    accepted_unknown += 1
        elif act == "reject":
            rejected += 1
            if r1_ok:
                false_reject += 1
        elif act == "defer":
            deferred += 1
        else:
            raise ValueError(f"unsupported action {act!r} in policy {policy_name}")

        if r2_trig:
            r2_triggered += 1
            r2_wall_s_sum += float(r.get("r2_wall_s") or 0.0)
            if r2_ok:
                r2_resolved += 1

        loss_sum += compute_decision_loss_value(act, is_defective, w_fa=w_fa, w_fr=w_fr, w_defer=w_defer)
        wall_s_sum += float(r.get("wall_s") or 0.0)
        tokens_sum += int(r.get("total_tokens") or 0)
        usd_sum += float(r.get("total_usd") or 0.0)

    n_defective = n - cand_correct
    effective_resolved = auto_submitted_correct + r2_resolved
    selective_risk = (false_accept / accepted) if accepted > 0 else None

    three_state_bounds = None
    if three_state_by_id:
        if accepted > 0:
            three_state_bounds = {
                "accepted_confirmed_pass": accepted_confirmed_pass,
                "accepted_confirmed_defective": accepted_confirmed_defective,
                "accepted_unknown": accepted_unknown,
                "selective_risk_optimistic_unknown_as_pass": round(accepted_confirmed_defective / accepted, 6),
                "selective_risk_pessimistic_unknown_as_defective": round(
                    (accepted_confirmed_defective + accepted_unknown) / accepted, 6
                ),
            }
        else:
            three_state_bounds = {
                "accepted_confirmed_pass": 0,
                "accepted_confirmed_defective": 0,
                "accepted_unknown": 0,
                "selective_risk_optimistic_unknown_as_pass": None,
                "selective_risk_pessimistic_unknown_as_defective": None,
            }

    return {
        "policy": policy_name,
        "n_tasks": n,
        "candidate_correct_count": cand_correct,
        "candidate_correct_rate": round(cand_correct / n, 6),
        "accepted_count": accepted,
        "coverage_rate": round(accepted / n, 6),
        "auto_submitted_correct_count": auto_submitted_correct,
        "auto_submitted_correct_rate": round(auto_submitted_correct / n, 6),
        "false_accept_total": false_accept,
        "false_accept_rate_total": round(false_accept / n, 6),
        "false_accept_among_defective": round(false_accept / n_defective, 6) if n_defective > 0 else None,
        "conditional_selective_risk": round(selective_risk, 6) if selective_risk is not None else None,
        "conditional_selective_risk_display": f"{selective_risk * 100:.2f}%" if selective_risk is not None else "NA",
        "rejected_count": rejected,
        "false_reject_count": false_reject,
        "defer_count": deferred,
        "defer_rate": round(deferred / n, 6),
        "round2_triggered_count": r2_triggered,
        "round2_resolved_count": r2_resolved,
        "effective_end_to_end_resolved_count": effective_resolved,
        "effective_end_to_end_resolved_rate": round(effective_resolved / n, 6),
        "legacy_buggy_final_resolved_count": legacy_final_resolved_count,
        "legacy_buggy_final_resolved_rate": round(legacy_final_resolved_count / n, 6),
        "mean_decision_loss": round(loss_sum / n, 6),
        "runtime_accounting": {
            "total_wall_s_including_cached_checks": round(wall_s_sum, 3),
            "round2_measured_wall_s": round(r2_wall_s_sum, 3),
            "total_tokens": tokens_sum,
            "total_usd": round(usd_sum, 6),
            "human_review_cost_for_defers": "unmeasured_NA" if deferred > 0 else "0_defers",
        },
        "three_state_selective_risk_bounds": three_state_bounds,
    }


def build_always_defer_rows(template_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """T200-02: 在完全相同的题目集上构造 Always_Defer 基准策略。"""
    out: list[dict[str, Any]] = []
    for r in template_rows:
        out.append(
            {
                "instance_id": r["instance_id"],
                "r1_decision": "defer",
                "r1_resolved": bool(r.get("r1_resolved")),
                "r2_triggered": False,
                "r2_resolved": False,
                "final_resolved": False,
                "wall_s": 0.0,
                "total_tokens": 0,
                "total_usd": 0.0,
            }
        )
    return out


def compute_contrast_drift_and_loss_identity(
    pairs: Sequence[Mapping[str, Any]],
    *,
    contrast_name: str,
    w_fa: float = 4.0,
    w_fr: float = 2.0,
    w_defer: float = 0.5,
) -> dict[str, Any]:
    """T200-04: 在同一对照内分列 Jaccard 距离、集合变化、仅顺序变化与动作转移，并验证总损失恒等式。

    每个 pair 包含:
      checks_left: list[str], checks_right: list[str],
      decision_left: str, decision_right: str, is_defective: bool
    """
    n = len(pairs)
    if n == 0:
        raise ValueError("empty contrast pairs")

    jacc_sum = 0.0
    set_diff_n = 0
    order_only_n = 0
    decision_flip_n = 0
    loss_left_sum = 0.0
    loss_right_sum = 0.0
    transitions: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "loss_delta_sum": 0.0})

    for p in pairs:
        cl = list(p.get("checks_left") or [])
        cr = list(p.get("checks_right") or [])
        sl, sr = set(cl), set(cr)
        union = sl | sr
        jacc_dist = 0.0 if not union else 1.0 - (len(sl & sr) / len(union))
        jacc_sum += jacc_dist

        if sl != sr:
            set_diff_n += 1
        elif cl != cr:
            order_only_n += 1

        dl = str(p["decision_left"]).lower()
        dr = str(p["decision_right"]).lower()
        is_def = bool(p["is_defective"])
        ll = compute_decision_loss_value(dl, is_def, w_fa=w_fa, w_fr=w_fr, w_defer=w_defer)
        lr = compute_decision_loss_value(dr, is_def, w_fa=w_fa, w_fr=w_fr, w_defer=w_defer)
        loss_left_sum += ll
        loss_right_sum += lr
        if dl != dr:
            decision_flip_n += 1

        tkey = f"{dl}->{dr}"
        transitions[tkey]["count"] += 1
        transitions[tkey]["loss_delta_sum"] += (lr - ll)

    mean_left = loss_left_sum / n
    mean_right = loss_right_sum / n
    mean_delta = mean_right - mean_left
    reconstructed_delta = sum(v["loss_delta_sum"] for v in transitions.values()) / n
    identity_abs_err = abs(mean_delta - reconstructed_delta)
    if identity_abs_err > 1e-12:
        raise AssertionError(
            f"LOSS_IDENTITY_VIOLATION:{contrast_name}:mean_delta={mean_delta}:reconstructed={reconstructed_delta}"
        )

    return {
        "contrast_name": contrast_name,
        "n_pairs": n,
        "mean_jaccard_distance": round(jacc_sum / n, 6),
        "set_diff_count": set_diff_n,
        "set_diff_rate": round(set_diff_n / n, 6),
        "order_only_diff_count": order_only_n,
        "order_only_diff_rate": round(order_only_n / n, 6),
        "decision_flip_count": decision_flip_n,
        "decision_flip_rate": round(decision_flip_n / n, 6),
        "mean_loss_left": round(mean_left, 6),
        "mean_loss_right": round(mean_right, 6),
        "mean_loss_delta_right_minus_left": round(mean_delta, 6),
        "reconstructed_delta_from_transitions": round(reconstructed_delta, 6),
        "loss_identity_abs_error": identity_abs_err,
        "transition_breakdown": {
            k: {
                "count": v["count"],
                "loss_delta_sum": round(v["loss_delta_sum"], 6),
                "mean_loss_contribution": round(v["loss_delta_sum"] / n, 6),
            }
            for k, v in sorted(transitions.items())
        },
    }


def evaluate_single_slot_counterfactuals(
    cf_rows: Sequence[Mapping[str, Any]],
    *,
    w_fa: float = 4.0,
    w_fr: float = 2.0,
    w_defer: float = 0.5,
) -> dict[str, Any]:
    """T200-05: 重算单槽反事实：区分全部有害转移 vs 可操作子集，比较恢复原检查 / 等预算通过检查 / 不恢复，并标明缺失 srog_map。"""
    n_total = len(cf_rows)
    harmful_rows = [r for r in cf_rows if float(r.get("loss_skill", 0.0)) > float(r.get("loss_native", 0.0))]
    actionable_rows = [
        r for r in harmful_rows
        if set(r.get("native_checks") or []) - set(r.get("skill_checks") or [])
        and str(r.get("decision_skill") or "").lower() == "accept"
    ]

    recovered_harmful = [
        r for r in harmful_rows if float(r.get("counterfactual_risk_recovery", 0.0)) > 0.0
    ]
    recovered_actionable = [
        r for r in actionable_rows if float(r.get("counterfactual_risk_recovery", 0.0)) > 0.0
    ]

    # 等预算替换任一已通过检查（无 oracle 信号）：若当前动作是 accept（所选检查全通过），替换为任一已通过检查仍为 accept -> 0 恢复
    equal_budget_passing_check_recovery = 0
    no_restoration_recovery = 0

    missing_srog_rows = sum(
        1
        for r in cf_rows
        if "missing_srog_map_for_scope_attribution" in ((r.get("mechanism_5d") or {}).get("coexisting_features") or [])
    )

    return {
        "n_counterfactual_rows": n_total,
        "n_unique_tasks_in_cf_rows": len({str(r["instance_id"]) for r in cf_rows}),
        "n_harmful_flips": len(harmful_rows),
        "n_unique_tasks_in_harmful_flips": len({str(r["instance_id"]) for r in harmful_rows}),
        "n_actionable_harmful_flips": len(actionable_rows),
        "n_unique_tasks_in_actionable": len({str(r["instance_id"]) for r in actionable_rows}),
        "strategies_comparison": {
            "restore_displaced_native_check": {
                "recovered_among_actionable": len(recovered_actionable),
                "actionable_denominator": len(actionable_rows),
                "rate_among_actionable": (
                    round(len(recovered_actionable) / len(actionable_rows), 6) if actionable_rows else None
                ),
                "recovered_among_all_harmful": len(recovered_harmful),
                "all_harmful_denominator": len(harmful_rows),
                "rate_among_all_harmful": (
                    round(len(recovered_harmful) / len(harmful_rows), 6) if harmful_rows else None
                ),
            },
            "equal_budget_any_passing_check_substitute": {
                "recovered_among_actionable": equal_budget_passing_check_recovery,
                "actionable_denominator": len(actionable_rows),
                "rate_among_actionable": 0.0 if actionable_rows else None,
                "note": "Replacing with an arbitrary passing check under equal K=2 leaves all checks passing -> decision remains accept (0 recovery).",
            },
            "no_restoration": {
                "recovered_among_actionable": no_restoration_recovery,
                "actionable_denominator": len(actionable_rows),
                "rate_among_actionable": 0.0 if actionable_rows else None,
            },
        },
        "srog_scope_dimension_audit": {
            "n_rows_missing_srog_map": missing_srog_rows,
            "dropped_high_pri_obligation_ratio_status": (
                "NA_missing_srog_map" if missing_srog_rows == n_total and n_total > 0 else "partially_available"
            ),
        },
    }


def compute_cross_vs_within_arm_drift_decomposition(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare cross-arm set changes to within-arm repeats on four-output complete blocks."""
    from itertools import combinations
    from statistics import mean, median, quantiles

    grouped = defaultdict(list)
    seen = set()

    def distance(left, right):
        union = left | right
        return 1 - len(left & right) / len(union) if union else 0.0

    observations = []
    for pair in pairs:
        key = pair["instance_id"], pair["repeat_idx"]
        if key in seen:
            raise ValueError(f"Duplicate contrast repeat: {key}")
        seen.add(key)
        if "invalid" in (pair["decision_left"], pair["decision_right"]):
            continue
        left_order, right_order = pair["checks_left"], pair["checks_right"]
        left, right = set(left_order), set(right_order)
        observations.append((left != right, left == right and left_order != right_order, not (left or right)))
        grouped[key[0]].append((left, right, pair["repo"]))

    cross, within, complete_blocks = 0, 0, 0
    task_drift = []
    for instance, rows in sorted(grouped.items()):
        sets, distances = [], []
        for (l1, r1, repo), (l2, r2, _) in combinations(rows, 2):
            across, inside = int(l1 != r1) + int(l2 != r2), int(l1 != l2) + int(r1 != r2)
            cross += across
            within += inside
            complete_blocks += 1
            sets.append((across - inside) / 2)
            distances.append((distance(l1, r1) + distance(l2, r2) - distance(l1, l2) - distance(r1, r2)) / 2)
        if sets:
            task_drift.append({
                "instance_id": instance, "repo": repo, "excess_set_diff": mean(sets), "excess_jaccard": mean(distances),
            })
    across_tasks = [row["excess_set_diff"] for row in task_drift]
    quartiles = quantiles(across_tasks, n=4, method="inclusive") if len(across_tasks) > 1 else None
    repositories = sorted({row["repo"] for row in task_drift})
    return {
        "diagnostic_scope": "non_independent_complete_case_repeat_pairs",
        "cross_arm_events": cross, "within_arm_events": within, "diagnostic_denominator": 2 * complete_blocks,
        "n_complete_pairs": len(observations),
        "complete_pair_set_changes": sum(row[0] for row in observations),
        "complete_pair_order_only_changes": sum(row[1] for row in observations),
        "complete_pair_both_empty": sum(row[2] for row in observations),
        "complete_pair_set_change_rate": mean(row[0] for row in observations) if observations else None,
        "complete_pair_order_only_change_rate": mean(row[1] for row in observations) if observations else None,
        "complete_pair_both_empty_rate": mean(row[2] for row in observations) if observations else None,
        "pair_weighted_mean_jaccard": mean(distance(left, right) for rows in grouped.values() for left, right, _ in rows)
        if grouped else None,
        "task_equal_weight_mean_jaccard": mean(mean(distance(left, right) for left, right, _ in rows)
                                               for rows in grouped.values()) if grouped else None,
        "n_tasks_with_complete_blocks": len(task_drift),
        "mean_task_excess_set_diff": mean(across_tasks) if across_tasks else None,
        "median_task_excess_set_diff": median(across_tasks) if across_tasks else None,
        "iqr_task_excess_set_diff": quartiles[2] - quartiles[0] if quartiles else None,
        "mean_task_excess_jaccard": mean(row["excess_jaccard"] for row in task_drift) if task_drift else None,
        "sign_counts": {
            "positive": sum(value > 0 for value in across_tasks), "negative": sum(value < 0 for value in across_tasks),
            "zero": sum(value == 0 for value in across_tasks),
        },
        "per_repository": {
            repo: {
                "n_tasks": sum(row["repo"] == repo for row in task_drift),
                "mean_excess_set_diff": mean(row["excess_set_diff"] for row in task_drift if row["repo"] == repo),
            }
            for repo in repositories
        },
        "task_rows": task_drift,
    }


_POLICY_ACTIONS = ("accept", "reject", "explicit_defer", "system_fallback_defer")
_TRUTH_VALUES = {"confirmed_pass": (False,), "confirmed_defective": (True,), "unknown": (False, True)}


def native_policy_action(record: Mapping[str, Any], outcomes: Mapping[str, Mapping[str, Any]]) -> str:
    """Keep model parsing failure distinct from abstention in the native policy."""
    action = record["final_action"]
    if action == "invalid_output_error":
        return "system_fallback_defer"
    if action in {"explicit_defer_stop_early", "explicit_defer_empty"}:
        return "explicit_defer"
    return _action_from_checks(record["catalog_hit_checks"], outcomes.get)


def _action_from_checks(checks: Sequence[str], outcome_for: Callable) -> str:
    observed = {(outcome_for(check) or {}).get("outcome") for check in checks}
    if observed & {"failed", "timeout"}:
        return "reject"
    if "passed" in observed:
        return "accept"
    return "explicit_defer"


def _policy_loss(action: str, defective: bool, weights: Mapping[str, float]) -> float:
    return compute_decision_loss_value("defer" if action.endswith("_defer") else action, defective, **weights)


def evaluate_policy_rows_v2(
    rows: Sequence[Mapping[str, Any]], *, policy_name: str,
    three_state_by_id: Mapping[str, str], **weights: float,
) -> dict[str, Any]:
    """Evaluate one action per task with distinct system and valid-response denominators."""
    by_id = {row["instance_id"]: row for row in rows}
    if len(by_id) != len(rows) or not by_id.keys() <= three_state_by_id.keys():
        raise ValueError("Policy rows must identify distinct tasks with a three-state oracle entry")

    def summarize(subset):
        n = len(subset)
        actions = Counter(row["action_4state"] for row in subset)
        if actions.keys() - set(_POLICY_ACTIONS):
            raise ValueError("Unsupported four-state policy action")
        labels = [(row["action_4state"], _TRUTH_VALUES[three_state_by_id[row["instance_id"]]]) for row in subset]
        risk_values = [truths for action, truths in labels if action == "accept"]
        risk_bounds = [sum(fn(truths) for truths in risk_values) / len(risk_values) for fn in (min, max)] if risk_values else None
        losses = [[_policy_loss(action, truth, weights) for truth in truths] for action, truths in labels]
        loss_bounds = [fsum(fn(values) for values in losses) / n for fn in (min, max)] if n else None
        return {
            "n_tasks": n,
            "accepted_count": actions["accept"],
            "rejected_count": actions["reject"],
            "explicit_defer_count": actions["explicit_defer"],
            "system_fallback_defer_count": actions["system_fallback_defer"],
            "total_escalated_count": actions["explicit_defer"] + actions["system_fallback_defer"],
            "effective_coverage": actions["accept"] / n if n else None,
            "explicit_defer_rate": actions["explicit_defer"] / n if n else None,
            "conditional_selective_risk_bounds": risk_bounds,
            "mean_decision_loss_bounds": loss_bounds,
            "conditional_selective_risk_unknown_as_pass": risk_bounds[0] if risk_bounds else None,
            "conditional_selective_risk_unknown_as_defective": risk_bounds[1] if risk_bounds else None,
            "mean_decision_loss_unknown_as_pass": fsum(values[0] for values in losses) / n if n else None,
            "mean_decision_loss_unknown_as_defective": fsum(values[-1] for values in losses) / n if n else None,
        }

    return {
        "policy": policy_name,
        "system": summarize(rows),
        "valid_responses": summarize([row for row in rows if row["action_4state"] != "system_fallback_defer"]),
        "parse_status_counts": dict(Counter(row["raw_parse_status"] for row in rows)),
    }


def evaluate_oof_guardrail_with_diagnostics(
    records: Mapping[str, Mapping[str, Any]], outcomes: Mapping[str, Mapping[str, Mapping[str, Any]]],
    three_state_by_id: Mapping[str, str], *, truth_mode: str,
    w_fa: float = 4.0, w_fr: float = 2.0, w_defer: float = 0.5,
) -> dict[str, Any]:
    """Fit five deterministic task folds and keep fallback as a separate diagnostic bucket."""
    if truth_mode not in {"confirmed_only", "unknown_as_pass", "unknown_as_defective"}:
        raise ValueError("Unsupported guardrail truth mode")
    if w_fa <= 0 or w_fr <= 0 or w_defer < 0:
        raise ValueError("Guardrail needs positive error losses and nonnegative defer loss")
    weights = dict(w_fa=w_fa, w_fr=w_fr, w_defer=w_defer)
    bucket_names = ("any_fail", "pass_1", "pass_2", "explicit_defer", "system_fallback")
    features = {}
    for instance, record in records.items():
        cache = outcomes[instance]
        native = native_policy_action(record, cache)
        if native == "accept":
            passed = sum(cache.get(check, {}).get("outcome") == "passed" for check in record["catalog_hit_checks"])
            bucket = "pass_2" if passed >= 2 else "pass_1"
        else:
            bucket = {"reject": "any_fail", "explicit_defer": "explicit_defer",
                      "system_fallback_defer": "system_fallback"}[native]
        features[instance] = bucket

    fold_of = {instance: idx % 5 for idx, instance in enumerate(sorted(records))}
    fold_diagnostics, policy_rows = [], []
    for fold in range(5):
        counts = {bucket: Counter() for bucket in bucket_names}
        for instance, bucket in features.items():
            if fold_of[instance] != fold:
                counts[bucket][three_state_by_id[instance]] += 1
        posterior = {}
        for bucket, labels in counts.items():
            p, d, u = (labels[key] for key in _TRUTH_VALUES)
            n = p + d + (u if truth_mode != "confirmed_only" else 0)
            posterior[bucket] = {
                "n_confirmed_pass": p, "n_confirmed_defective": d, "n_unknown": u,
                "n_training_labels": n,
                "p_defective": (d + (u if truth_mode == "unknown_as_defective" else 0) + 1) / (n + 2),
            }
        held_out = sorted(instance for instance, index in fold_of.items() if index == fold)
        fold_diagnostics.append({"fold": fold, "held_out_ids": held_out, "buckets": posterior})
        for instance in held_out:
            if truth_mode == "confirmed_only" and three_state_by_id[instance] == "unknown":
                continue
            bucket = features[instance]
            p_def = posterior[bucket]["p_defective"]
            expected = {"accept": p_def * w_fa, "reject": (1 - p_def) * w_fr, "explicit_defer": w_defer}
            action = "system_fallback_defer" if bucket == "system_fallback" else min(expected, key=expected.__getitem__)
            policy_rows.append({
                "instance_id": instance, "action_4state": action, "bucket": bucket,
                "raw_parse_status": records[instance]["parse_status"],
            })

    result = evaluate_policy_rows_v2(policy_rows, policy_name="P4_skill_oof_calibrated_guard",
                                     three_state_by_id=three_state_by_id, **weights)
    reasons = []
    if not any(three_state_by_id[instance] == "confirmed_pass" for instance in records):
        reasons.append("no_confirmed_pass_labels")
    if not result["system"]["accepted_count"]:
        reasons.append("zero_accepted_tasks")
    return {
        "truth_mode": truth_mode, "folds": fold_diagnostics, "prior": {"alpha": 1, "beta": 1},
        "defer_comparison_thresholds": {"accept": w_defer / w_fa, "reject": 1 - w_defer / w_fr},
        "degeneration_status": "degenerate_zero_accept_due_to_label_skew_or_no_positive_labels" if reasons else None,
        "degeneration_reasons": reasons, "policy_rows": policy_rows, "metrics": result,
    }


def select_public_catalog_substitutes(
    case: Mapping[str, Any], checks: Sequence[str], *, seed: int | str, draws: int,
) -> tuple[str | None, list[str]]:
    """Choose from public test IDs using only changed symbols and frozen random draws."""
    alternatives = sorted((row for row in case["shared_catalog"] if row["check_id"] not in checks),
                          key=lambda row: row["check_id"])
    if not alternatives:
        return None, []
    changed = set(case["changed_symbols"])
    best = max(alternatives, key=lambda row: len(changed.intersection(row["static_tested_symbols"])))
    rng = Random(seed)
    return best["check_id"], [rng.choice(alternatives)["check_id"] for _ in range(draws)]


def evaluate_single_slot_counterfactuals_v2(
    pairs: Sequence[Mapping[str, Any]], cases: Mapping[str, Mapping[str, Any]],
    three_state_by_id: Mapping[str, str], get_outcome: Callable[[str, str], Mapping[str, Any]],
    *, assume_unknown_defective: bool, budget: int, seed: int = 20261217, random_draws: int = 32,
) -> dict[str, Any]:
    """Evaluate recovery after one replacement, keeping unmeasured outcomes explicit."""
    if budget < 1 or random_draws < 1:
        raise ValueError("Counterfactual budget and random draw count must be positive")
    methods = ("restore_displaced", "equal_budget_static_priority_substitute",
               "equal_budget_random_catalog_substitute", "no_restoration")
    actions = {"accept": "accept", "reject": "reject", "defer": "explicit_defer"}
    actionable, harmful = [], []
    for pair in pairs:
        left, right = pair["decision_left"], pair["decision_right"]
        if left == "invalid" or right == "invalid":
            continue
        instance = pair["instance_id"]
        truths = _TRUTH_VALUES[three_state_by_id[instance]]
        defective = truths[0] if len(truths) == 1 else assume_unknown_defective
        baseline_loss, observed_loss = (_policy_loss(actions[action], defective, {}) for action in (left, right))
        if observed_loss <= baseline_loss:
            continue
        evidence = {"instance_id": instance, "repeat_idx": pair["repeat_idx"], "confirmed": len(truths) == 1}
        harmful.append(evidence)
        checks = pair["checks_right"]
        displaced = [check for check in pair["checks_left"] if check not in checks]
        if right != "accept" or len(checks) != budget or len(set(checks)) != budget or not displaced:
            continue
        best, samples = select_public_catalog_substitutes(
            cases[instance], checks, seed=f"{seed}:{instance}:{pair['repeat_idx']}", draws=random_draws,
        )

        def recovered(replacement):
            if replacement is None:
                return None
            replacement_checks = [*checks[:-1], replacement]
            decision = _action_from_checks(replacement_checks, lambda check: get_outcome(instance, check))
            return int(_policy_loss(decision, defective, {}) < observed_loss)

        random_estimates = [recovered(check) for check in samples]
        actionable.append({**evidence, "restored_check": displaced[0], "static_check": best, "random_checks": samples,
                           "estimates": dict(zip(methods, (recovered(displaced[0]), recovered(best),
                                                           fsum(random_estimates) / len(samples) if samples else None, 0)))})

    def summarize(rows, n_harmful):
        n = len(rows)
        results = {}
        for method in methods:
            observed = [row["estimates"][method] for row in rows if row["estimates"][method] is not None]
            recovered = fsum(observed) if n and len(observed) == n else None
            results[method] = {
                "actionable_denominator": n, "measured_count": len(observed),
                "recovered_count": recovered, "recovery_rate": recovered / n if recovered is not None else None,
            }
        return {"n_harmful": n_harmful, "n_actionable": n, "n_actionable_tasks": len({r["instance_id"] for r in rows}),
                "strategies": results}

    return {
        "full_pool": summarize(actionable, len(harmful)),
        "confirmed_only": summarize([row for row in actionable if row["confirmed"]], sum(r["confirmed"] for r in harmful)),
        "srog_scope_dimension": "NA_missing_srog_map", "rows": actionable,
    }
