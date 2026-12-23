"""T199: 共享三态隔离裁决器（confirmed_pass / confirmed_defective / unknown）。

红线（EMSE-03）：
1. 三态严格互斥且计数守恒：confirmed_pass + confirmed_defective + unknown == N；
2. 禁止用“缺少通过记录”代替“补丁缺陷”；
3. 禁止仅凭 exit_code == 0 在缺少必测项全匹配时判通过；
4. 区分可归因于补丁改动的异常与基础设施/收集/别名/超时故障；
5. 首轮隔离评测与二轮闭环修复评测必须调用同一裁决入口。
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Any, Mapping, Sequence


class OracleState(str, Enum):
    CONFIRMED_PASS = "confirmed_pass"
    CONFIRMED_DEFECTIVE = "confirmed_defective"
    UNKNOWN = "unknown"


INFRA_ERROR_PATTERNS = (
    r"No space left on device",
    r"ContainerExecError",
    r"Killed\b",
    r"Segmentation fault",
    r"MemoryError",
    r"INTERNALERROR>",
    r"ERROR: usage:",
    r"unrecognized arguments:",
    r"ModuleNotFoundError: No module named 'pytest",
)

PATCH_ATTRIBUTABLE_EXC_PATTERNS = (
    r"SyntaxError:",
    r"IndentationError:",
    r"TabError:",
)


def _canonicalize_test_id(tid: str) -> str:
    return str(tid or "").strip()


def _resolve_expected_status(
    expected_id: str,
    observed_statuses: Mapping[str, str],
    alias_map: Mapping[str, Sequence[str]] | None = None,
) -> tuple[str | None, str | None]:
    """解析单个必测项在观测结果中的状态。

    返回 (status, collision_reason)：
    - 若精确匹配，返回 (status, None)；
    - 若存在 Django 同名短名多候选冲突，返回 (None, "django_alias_collision")；
    - 若未观测到，返回 (None, "unobserved")。
    """
    eid = _canonicalize_test_id(expected_id)
    if eid in observed_statuses:
        return str(observed_statuses[eid]).lower(), None

    if alias_map and eid in alias_map:
        cands = [c for c in alias_map[eid] if c in observed_statuses]
        if len(cands) == 1:
            return str(observed_statuses[cands[0]]).lower(), None
        if len(cands) > 1:
            statuses = {str(observed_statuses[c]).lower() for c in cands}
            return None, f"django_alias_collision:{len(cands)}_matches:statuses={sorted(statuses)}"

    # 检查尾部短名是否触发多候选冲突（常见于 Django unittest 输出）
    short = eid.split(".")[-1].split("::")[-1]
    if short:
        tail_matches = [
            k for k in observed_statuses
            if k.split(".")[-1].split("::")[-1] == short
        ]
        if len(tail_matches) > 1:
            return None, f"django_alias_collision:short={short}:n={len(tail_matches)}"

    return None, "unobserved"


def adjudicate_oracle_three_state(
    *,
    expected_f2p: Sequence[str],
    expected_p2p: Sequence[str],
    observed_statuses: Mapping[str, str],
    exit_code: int | None,
    raw_log: str | None = None,
    modified_files: Sequence[str] = (),
    alias_map: Mapping[str, Sequence[str]] | None = None,
    round_label: str = "round1",
) -> dict[str, Any]:
    """T199-03/04: 首轮与二轮共享的精确三态隔离裁决器。"""
    f2p_list = [_canonicalize_test_id(x) for x in expected_f2p if _canonicalize_test_id(x)]
    p2p_list = [_canonicalize_test_id(x) for x in expected_p2p if _canonicalize_test_id(x)]
    all_required = f2p_list + p2p_list
    log_text = raw_log or ""

    result_base: dict[str, Any] = {
        "round_label": round_label,
        "exit_code": exit_code,
        "f2p_total": len(f2p_list),
        "p2p_total": len(p2p_list),
        "f2p_passed": 0,
        "p2p_passed": 0,
        "required_failed": [],
        "required_errored": [],
        "required_unobserved": [],
        "alias_collisions": [],
        "has_raw_log": bool(raw_log),
    }

    # 1. 必测清单为空或退出码缺失 -> unknown
    if not all_required or exit_code is None:
        return {
            **result_base,
            "state": OracleState.UNKNOWN.value,
            "reason_code": "missing_required_tests_or_exit_code",
            "needs_re_adjudication": True,
        }

    # 2. 负退出码（信号终止）或超时退出码（124 / 137 / 143）-> unknown
    if exit_code < 0 or exit_code in (124, 137, 143):
        return {
            **result_base,
            "state": OracleState.UNKNOWN.value,
            "reason_code": f"infra_signal_or_timeout_exit_code:{exit_code}",
            "needs_re_adjudication": True,
        }

    # 3. 明确基础设施错误日志特征 -> unknown
    for pat in INFRA_ERROR_PATTERNS:
        if log_text and re.search(pat, log_text):
            return {
                **result_base,
                "state": OracleState.UNKNOWN.value,
                "reason_code": f"infra_log_pattern:{pat}",
                "needs_re_adjudication": True,
            }

    # 4. 逐项解析必需测试状态
    f2p_passed = 0
    p2p_passed = 0
    req_failed: list[str] = []
    req_errored: list[str] = []
    req_unobserved: list[str] = []
    collisions: list[dict[str, str]] = []

    for bucket, items in (("f2p", f2p_list), ("p2p", p2p_list)):
        for tid in items:
            st, err = _resolve_expected_status(tid, observed_statuses, alias_map=alias_map)
            if err and err.startswith("django_alias_collision"):
                collisions.append({"test_id": tid, "detail": err})
                continue
            if st is None:
                req_unobserved.append(tid)
                continue
            if st == "passed":
                if bucket == "f2p":
                    f2p_passed += 1
                else:
                    p2p_passed += 1
            elif st == "failed":
                req_failed.append(tid)
            elif st in ("error", "errored"):
                req_errored.append(tid)
            else:
                # skipped / xfailed / unknown status treated as unobserved for strict pass/fail proof
                req_unobserved.append(tid)

    result_base.update(
        {
            "f2p_passed": f2p_passed,
            "p2p_passed": p2p_passed,
            "required_failed": req_failed,
            "required_errored": req_errored,
            "required_unobserved": req_unobserved,
            "alias_collisions": collisions,
        }
    )

    # 5. 有明确必测项失败 -> confirmed_defective
    if req_failed:
        return {
            **result_base,
            "state": OracleState.CONFIRMED_DEFECTIVE.value,
            "reason_code": "required_test_explicitly_failed",
            "needs_re_adjudication": False,
        }

    # 6. 有测试 error：仅当日志明确显示补丁改动文件引发语法/缩进错误时归因为补丁缺陷，否则 unknown
    if req_errored or any(str(v).lower() in ("error", "errored") for v in observed_statuses.values()):
        patch_attributable = False
        if log_text and modified_files:
            has_syntax_err = any(re.search(p, log_text) for p in PATCH_ATTRIBUTABLE_EXC_PATTERNS)
            mentions_mod_file = any(mf in log_text for mf in modified_files if mf)
            patch_attributable = has_syntax_err and mentions_mod_file
        if patch_attributable:
            return {
                **result_base,
                "state": OracleState.CONFIRMED_DEFECTIVE.value,
                "reason_code": "patch_attributable_syntax_or_import_error",
                "needs_re_adjudication": False,
            }
        return {
            **result_base,
            "state": OracleState.UNKNOWN.value,
            "reason_code": "unattributed_test_error_requires_log_inspection",
            "needs_re_adjudication": True,
        }

    # 7. Django 别名冲突 -> unknown
    if collisions:
        return {
            **result_base,
            "state": OracleState.UNKNOWN.value,
            "reason_code": "django_alias_collision",
            "needs_re_adjudication": True,
        }

    # 8. 漏收集 / 必测项未观测（绝不用缺少通过记录代替缺陷，也绝不因 exit_code==0 假通过）-> unknown
    if req_unobserved:
        return {
            **result_base,
            "state": OracleState.UNKNOWN.value,
            "reason_code": (
                "exit_zero_with_unobserved_required_tests"
                if exit_code == 0
                else f"unobserved_required_tests_exit_{exit_code}"
            ),
            "needs_re_adjudication": True,
        }

    # 9. 全部必测项均观测为 passed 且 exit_code == 0 -> confirmed_pass
    if f2p_passed == len(f2p_list) and p2p_passed == len(p2p_list) and exit_code == 0:
        return {
            **result_base,
            "state": OracleState.CONFIRMED_PASS.value,
            "reason_code": "all_required_tests_passed",
            "needs_re_adjudication": False,
        }

    return {
        **result_base,
        "state": OracleState.UNKNOWN.value,
        "reason_code": f"non_zero_exit_without_failure:{exit_code}",
        "needs_re_adjudication": True,
    }


def adjudicate_legacy_oracle_summary_row(
    row: Mapping[str, Any],
    *,
    has_raw_log: bool = False,
) -> dict[str, Any]:
    """对历史 isolation_oracle.json 聚合行做只读保守三态重分类。"""
    f2p_p = int(row.get("f2p_passed") or 0)
    f2p_t = int(row.get("f2p_total") or 0)
    p2p_p = int(row.get("p2p_passed") or 0)
    p2p_t = int(row.get("p2p_total") or 0)
    n_failed = int(row.get("n_failed") or 0)
    n_errors = int(row.get("n_errors") or 0)
    exit_code = row.get("exit_code")
    legacy_label = str(row.get("label") or "")

    # 负退出码或超时
    if exit_code is None or int(exit_code) < 0 or int(exit_code) in (124, 137, 143):
        state = OracleState.UNKNOWN.value
        reason = f"infra_signal_or_timeout_exit_code:{exit_code}"
        action = "re_run_with_log_capture"
    elif f2p_t > 0 and f2p_p == f2p_t and p2p_p == p2p_t and n_failed == 0 and n_errors == 0 and int(exit_code) == 0:
        state = OracleState.CONFIRMED_PASS.value
        reason = "all_required_tests_passed_in_summary"
        action = "ok_keep_log_recommended" if not has_raw_log else "ok"
    elif n_failed > 0:
        state = OracleState.CONFIRMED_DEFECTIVE.value
        reason = f"explicit_test_failures:n_failed={n_failed}"
        action = "backfill_raw_log_recommended" if not has_raw_log else "ok"
    elif n_errors > 0 and n_failed == 0:
        # 历史汇总无原始 traceback 日志，无法区分补丁错误与基础设施/收集错误
        state = OracleState.UNKNOWN.value
        reason = f"error_only_no_failed_and_no_raw_log:n_errors={n_errors},exit_code={exit_code}"
        action = "re_adjudicate_with_raw_log"
    else:
        # n_failed == 0 and n_errors == 0，但未全通过（如 pytest exit_code==4 漏收集）
        state = OracleState.UNKNOWN.value
        reason = (
            f"zero_failed_zero_error_unobserved_tests:"
            f"f2p={f2p_p}/{f2p_t},p2p={p2p_p}/{p2p_t},exit_code={exit_code}"
        )
        action = "re_adjudicate_with_raw_log"

    return {
        "instance_id": str(row.get("instance_id") or ""),
        "repo": str(row.get("repo") or ""),
        "patch_sha256": str(row.get("patch_sha256") or ""),
        "legacy_label": legacy_label,
        "legacy_resolved": bool(row.get("resolved")),
        "three_state": state,
        "reason_code": reason,
        "changed_from_legacy": (
            (legacy_label == "correct" and state != OracleState.CONFIRMED_PASS.value)
            or (legacy_label == "defective" and state != OracleState.CONFIRMED_DEFECTIVE.value)
        ),
        "has_raw_log": has_raw_log,
        "recommended_action": action,
        "exit_code": exit_code,
        "f2p_passed": f2p_p,
        "f2p_total": f2p_t,
        "p2p_passed": p2p_p,
        "p2p_total": p2p_t,
        "n_failed": n_failed,
        "n_errors": n_errors,
    }


def adjudicate_with_baseline(
    *,
    expected_f2p: Sequence[str],
    expected_p2p: Sequence[str],
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Adjudicate native outcomes using a baseline with identical required tests."""
    f2p = set(expected_f2p)
    p2p = set(expected_p2p)
    required = f2p | p2p
    base_status = baseline["required_statuses"]
    cand_status = candidate["required_statuses"]
    base_p2p_broken = {test for test in p2p if base_status.get(test) != "passed"}
    base_p2p_failed = {test for test in p2p if base_status.get(test) in {"failed", "error", "errored"}}
    base_f2p_unproven = {test for test in f2p if base_status.get(test) not in {"failed", "error", "errored"}}
    base_f2p_error_only = any(base_status.get(test) in {"error", "errored"} for test in f2p)
    failed = {test for test in required if cand_status.get(test) == "failed"}
    errors = {test for test in required if cand_status.get(test) in {"error", "errored"}}
    unobserved = {test for test in required if cand_status.get(test) not in {"passed", "failed", "error", "errored"}}
    inherited = failed & base_p2p_broken
    # EMSE-15: when P2P tests explicitly failed/errored in baseline, only baseline-PASS -> candidate-FAIL
    # regressions are unambiguously attributable without traceback proof; persistent F2P failures stay unknown.
    attributable = {
        test for test in failed
        if base_status.get(test) == "passed"
        or (not base_p2p_failed and test in f2p and base_status.get(test) == "failed")
    }
    loader_error = any("_FailedTest" in identity.split(".") for identity in candidate["events"])
    subtest_error = any(
        "#subtest:" in identity and status.lower() == "error" for identity, status in candidate["events"].items()
    )
    alias_collision = bool(candidate["alias_audit"]["ambiguous"] or baseline["alias_audit"]["ambiguous"])
    flags = {
        "loader_error": loader_error,
        "subtest_error": subtest_error,
        "required_failed": bool(failed),
        "required_error": bool(errors),
        "required_unobserved": bool(unobserved),
        "alias_collision": alias_collision,
        "baseline_p2p_broken": bool(base_p2p_broken),
    }
    state = OracleState.UNKNOWN.value
    if any(stage["timed_out"] or stage["exit_code"] < 0 or stage["exit_code"] in {124, 125, 126, 127, 137, 143}
           for stage in (baseline, candidate)):
        reason = "infra_timeout_or_signal"
    elif alias_collision or candidate["conflicts"] or baseline["conflicts"]:
        reason = "conflicting_test_identity"
    elif attributable:
        state = OracleState.CONFIRMED_DEFECTIVE.value
        if loader_error:
            reason = "mixed_loader_and_fail"
        elif subtest_error:
            reason = "subtest_error_parent_failed"
        else:
            reason = "explicit_required_test_fail"
    elif candidate["exit_code"] == 4:
        reason = "pytest_collection_or_usage_exit_4"
    elif inherited:
        reason = "baseline_p2p_broken"
    elif loader_error:
        reason = "unittest_loader_failed_test_only"
    elif unobserved:
        reason = "exit_zero_with_unobserved_required" if candidate["exit_code"] == 0 else "unobserved_required_nonzero"
    elif (
        required and f2p and not (failed or errors or base_p2p_broken or base_f2p_unproven)
        and candidate["exit_code"] == 0 and baseline["exit_code"] == 1
        and not (candidate["reasons"] or baseline["reasons"])
    ):
        state = OracleState.CONFIRMED_PASS.value
        reason = (
            "all_required_tests_passed_with_baseline_error_to_pass"
            if base_f2p_error_only
            else "all_required_tests_passed_with_baseline_proof"
        )
    else:
        reason = "other_unconfirmed"
    return {
        "state": state,
        "reason_code": reason,
        "required_failed": sorted(failed),
        "required_errored": sorted(errors),
        "required_unobserved": sorted(unobserved),
        "attributable_failures": sorted(attributable),
        "baseline_p2p_broken": sorted(base_p2p_broken),
        "baseline_f2p_unproven": sorted(base_f2p_unproven),
        "mixed_event_tags": sorted(tag for tag, present in flags.items() if present),
    }


def oracle_state_partition(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Shared state partition for the paper audit and the loss-input adapter."""
    groups = {state.value: [] for state in OracleState}
    seen = set()
    for row in rows:
        instance = row["instance_id"]
        if instance in seen:
            raise ValueError(f"Duplicate oracle task: {instance}")
        seen.add(instance)
        groups[row["state"]].append(instance)
    return {state: sorted(ids) for state, ids in groups.items()}
