"""EMSE v11 independent verifier: closes both remaining EMSE-08 technical checks
from the v10 EIC review:
  1. Table 5 Restore / Static Sub column checks BOTH left and right sides
     (full rendered cell text + both null_informative IDs + actionable denominator 0).
     Adds 2 direct rendered-body negative tests (24_tab5_left_0_na and
     25_tab5_right_na_0) that mutate the rendered .tex body directly without
     changing cell_source_map.jsonl (keeping artifact SHA synced in temp copy so
     the rendered-table check MUST fire RENDERED_TAB5_MISMATCH!).
  2. Reverse-verifies ALL rendered LaTeX positions: macros + ALL 6 tables (Tables 1..6),
     leaving only the 6 figure series to array/metadata verification.
  3. Per-artifact provenance audit checks mapped_cell_result_ids == map IDs for THAT
     artifact, auxiliary_label_result_ids explicitly explained, validation_only == [],
     and consumed == union of all three.
  4. Runs 25 artifact-verifier negative tests (01..23 baseline + 24..25 Table 5 left/right).
     P4 fallback-priority diagnostic test stays separate in run_emse_v10_t167_38_39.py.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any

PAPER = Path(__file__).resolve().parents[2]
if str(PAPER) not in sys.path:
    sys.path.insert(0, str(PAPER))

from experiments.runner.t199_three_state_oracle import adjudicate_with_baseline
from experiments.runner.t200_closed_loop_metrics import native_policy_action

DEFAULT_OUT = PAPER / "paper/derived/g18_emse_v11"
DEFAULT_REG = PAPER / "experiments/registry/result_registry.jsonl"
ORACLE_V4_PATH = PAPER / "experiments/derived/emse_remediation_v4/t167_12/oracle_structured_record_v4.json"
LOGS_V3 = PAPER / "experiments/derived/emse_remediation_v3/oracle/logs"
HIST_DIR = PAPER / "experiments/derived/emse_remediation_v1/route_b_run_v2"
CACHE_DIR = HIST_DIR / "real_container_check_cache"
P0_ACTIVE = {
    "train": PAPER / "experiments/runs/RUN-20261221T090305Z-c8fbcb/raw/p0_env_verification.json",
    "dev": PAPER / "experiments/runs/RUN-20261221T085654Z-d60ede/raw/p0_env_verification.json",
    "final": PAPER / "experiments/runs/RUN-20261220T074954Z-4f3a86/raw/p0_env_verification.json",
}

EXPECTED_ARTIFACTS = [
    "g18_v11_macros.tex",
    "tables/tab1_oracle_progression.tex",
    "tables/tab2_selection_action_transitions.tex",
    "tables/tab3_task_level_rct_and_bounds.tex",
    "tables/tab4_cache_binding_and_sensitivity.tex",
    "tables/tab5_drift_decomp_and_counterfactuals.tex",
    "tables/tab6_four_action_policy_and_p4.tex",
    "figures/fig_g18_v11_1_oracle_progression.pdf",
    "figures/fig_g18_v11_2_estimands_and_bounds.pdf",
    "figures/fig_g18_v11_3_drift_and_four_actions.pdf",
]

INDEPENDENT_SEMANTIC_BINDINGS: dict[str, dict[str, Any]] = {
    "g18_v11_macros.tex::DsPrimaryTaskLoss::macro_value": {
        "result_ids": ["RQ2_G18_EMSE_V7_DSFLASH_PRIMARY_TASK_DELTA_LOSS"],
        "source_fields": ["value"],
        "rounding_rule": "signed_4",
    },
    "g18_v11_macros.tex::DsPrimaryPairLoss::macro_value": {
        "result_ids": ["RQ2_G18_EMSE_V7_DSFLASH_PRIMARY_PAIR_DELTA_LOSS"],
        "source_fields": ["value"],
        "rounding_rule": "signed_4",
    },
    "g18_v11_macros.tex::QwenPrimaryTaskLoss::macro_value": {
        "result_ids": ["RQ2_G18_EMSE_V7_QWEN4_PRIMARY_TASK_DELTA_LOSS"],
        "source_fields": ["value"],
        "rounding_rule": "signed_4",
    },
    "g18_v11_macros.tex::QwenPrimaryPairLoss::macro_value": {
        "result_ids": ["RQ2_G18_EMSE_V7_QWEN4_PRIMARY_PAIR_DELTA_LOSS"],
        "source_fields": ["value"],
        "rounding_rule": "signed_4",
    },
    "tables/tab3_task_level_rct_and_bounds.tex::QWEN4_PRIMARY::Nt_Np": {
        "result_ids": ["RQ2_G18_EMSE_V7_QWEN4_PRIMARY_NT", "RQ2_G18_EMSE_V7_QWEN4_PRIMARY_NP"],
        "source_fields": ["value", "value"],
        "rounding_rule": "pair_slash",
    },
}

for _mk in ("QWEN4", "DSFLASH"):
    INDEPENDENT_SEMANTIC_BINDINGS[f"tables/tab4_cache_binding_and_sensitivity.tex::{_mk}::Unexposed"] = {
        "result_ids": [f"RQ2_G18_EMSE_V8_{_mk}_PRIM_UNEXPOSED_PAIRS", f"RQ2_G18_EMSE_V8_{_mk}_PRIM_UNEXPOSED_TASKS"],
        "source_fields": ["value", "value"],
        "rounding_rule": "count_paren_n",
    }
    INDEPENDENT_SEMANTIC_BINDINGS[f"tables/tab4_cache_binding_and_sensitivity.tex::{_mk}::Single_Flip_Cross_TP"] = {
        "result_ids": [f"RQ2_G18_EMSE_V8_{_mk}_SINGLE_FLIP_CROSS_TASK", f"RQ2_G18_EMSE_V8_{_mk}_SINGLE_FLIP_CROSS_PAIR", f"RQ3_G18_EMSE_V9_2TO2_{_mk}_KEYS"],
        "source_fields": ["value", "value", "value"],
        "rounding_rule": "tp_ratio_semicolon",
    }
    INDEPENDENT_SEMANTIC_BINDINGS[f"tables/tab5_drift_decomp_and_counterfactuals.tex::{_mk}::Set_Diff"] = {
        "result_ids": [f"RQ2_G18_EMSE_V7_{_mk}_DRIFT_PAIR_RATE", f"RQ2_G18_EMSE_V7_{_mk}_DRIFT_PAIR_CHANGES", f"RQ2_G18_EMSE_V7_{_mk}_DRIFT_PAIR_RATE"],
        "source_fields": ["value", "value", "stats.n"],
        "rounding_rule": "pct_paren_ratio",
    }
    INDEPENDENT_SEMANTIC_BINDINGS[f"tables/tab5_drift_decomp_and_counterfactuals.tex::{_mk}::Excess_Diff"] = {
        "result_ids": [f"RQ2_G18_EMSE_V7_{_mk}_DRIFT_EXCESS_DIFF", f"RQ2_G18_EMSE_V7_{_mk}_DRIFT_BLOCK_TASKS"],
        "source_fields": ["value", "value"],
        "rounding_rule": "signed3_paren_tasks",
    }
    INDEPENDENT_SEMANTIC_BINDINGS[f"tables/tab5_drift_decomp_and_counterfactuals.tex::{_mk}::Restore_StaticSub"] = {
        "result_ids": [f"RQ3_G18_EMSE_V7_{_mk}_SINGLE_SLOT_RESTORE_RATE", f"RQ3_G18_EMSE_V11_{_mk}_STATIC_SUB_RATE"],
        "source_fields": ["value", "value"],
        "rounding_rule": "na_pair_pct_1_slash",
        "expect_null_zero_denom": True,
        "denominator_result_id": f"RQ3_G18_EMSE_V7_{_mk}_CF_ACTIONABLE",
        "expected_na_reason": "zero_actionable_flips",
        "expected_na_text": "NA / NA",
    }
    for _mtag in ("CONF", "PESS", "OPT"):
        INDEPENDENT_SEMANTIC_BINDINGS[f"tables/tab6_four_action_policy_and_p4.tex::{_mk}_P4_{_mtag}::Sel_Risk"] = {
            "result_ids": [f"RQ4_G18_EMSE_V10_{_mk}_P4_{_mtag}_SEL_RISK_LO", f"RQ4_G18_EMSE_V10_{_mk}_P4_{_mtag}_SEL_RISK_HI"],
            "source_fields": ["value", "value"],
            "rounding_rule": "na_if_null_else_bounds_loss_3",
            "expect_null_zero_denom": True,
            "denominator_result_id": f"RQ4_G18_EMSE_V7_{_mk}_P4_{_mtag}_ACCEPT",
            "expected_na_reason": "zero_accepted_tasks",
            "expected_na_text": "NA",
        }

EXPECTED_FIG_SPECS: dict[tuple[str, str, str], dict[str, Any]] = {
    ("figures/fig_g18_v11_1_oracle_progression.pdf", "panel_a", "stacked_counts"): {
        "series_names": ["Confirmed Pass", "Confirmed Defective", "Unknown"],
        "category_order": ["V1", "V2", "V3", "V4"],
        "display_precision": "exact_int",
    },
    ("figures/fig_g18_v11_1_oracle_progression.pdf", "panel_b", "stacked_counts"): {
        "series_names": ["P0 Valid", "Infra Invalid", "Undetermined"],
        "category_order": ["TRAIN", "DEV", "FINAL", "POOLED"],
        "display_precision": "exact_int",
    },
    ("figures/fig_g18_v11_2_estimands_and_bounds.pdf", "panel_a", "estimands"): {
        "series_names": ["Task Delta L", "Pair Delta L", "Tight Lo", "Tight Hi"],
        "category_order": ["QWEN4_PRIMARY", "DSFLASH_PRIMARY", "QWEN4_CVSA", "DSFLASH_CVSA"],
        "display_precision": "float_exact",
    },
    ("figures/fig_g18_v11_2_estimands_and_bounds.pdf", "panel_b", "bounds_compare"): {
        "series_names": ["Manski Lo", "Manski Hi", "DP Lo", "DP Hi"],
        "category_order": ["QWEN4", "DSFLASH"],
        "display_precision": "float_exact",
    },
    ("figures/fig_g18_v11_3_drift_and_four_actions.pdf", "panel_a", "drift_rates"): {
        "series_names": ["Cross-arm drift", "Within-arm repeat noise"],
        "category_order": ["QWEN4", "DSFLASH"],
        "display_precision": "pct_1",
    },
    ("figures/fig_g18_v11_3_drift_and_four_actions.pdf", "panel_b", "action_counts"): {
        "series_names": ["Accept", "Reject", "Explicit Defer", "System Fallback"],
        "category_order": ["QWEN4_A_NO_SKILL", "QWEN4_C_FULL_INJECT", "QWEN4_P4_PESS", "DSFLASH_A_NO_SKILL", "DSFLASH_C_FULL_INJECT", "DSFLASH_P4_PESS"],
        "display_precision": "exact_int",
    },
}


def _sha_bytes(b: bytes) -> str: return sha256(b).hexdigest()
def _sha_file(p: Path) -> str: return _sha_bytes(p.read_bytes())


def _extract_field(rec: dict[str, Any], field: str) -> Any:
    if field == "value": return rec["value"]
    if field == "ci_lower": return rec["stats"].get("ci_lower")
    if field == "ci_upper": return rec["stats"].get("ci_upper")
    if field == "stats.n": return rec["stats"]["n"]
    raise ValueError(f"UNKNOWN_SOURCE_FIELD {field}")


def _apply_rounding(raw: Any, rule: str) -> str:
    if rule == "exact_int": return str(int(raw))
    if rule == "int_comma": return f"{int(raw):,}"
    if rule == "signed_4": return "NA" if raw is None else f"{float(raw):+.4f}"
    if rule == "signed_3": return "NA" if raw is None else f"{float(raw):+.3f}"
    if rule == "float_3": return "NA" if raw is None else f"{float(raw):.3f}"
    if rule == "float_2": return "NA" if raw is None else f"{float(raw):.2f}"
    if rule in ("pct_1", "na_if_null_else_pct_1"): return "NA" if raw is None else f"{float(raw) * 100:.1f}\\%"
    if rule == "bounds_signed_4": return "NA" if (not raw or raw[0] is None or raw[1] is None) else f"[{float(raw[0]):+.4f}, {float(raw[1]):+.4f}]"
    if rule in ("bounds_loss_3", "na_if_null_else_bounds_loss_3"): return "NA" if (not raw or raw[0] is None or raw[1] is None) else f"[{float(raw[0]):.3f}, {float(raw[1]):.3f}]"
    if rule in ("pair_slash", "ratio_slash"): return f"{int(raw[0])}/{int(raw[1])}"
    if rule == "pair_spaced_slash": return f"{int(raw[0])} / {int(raw[1])}"
    if rule == "count_paren_n": return f"{int(raw[0])} ($n={int(raw[1])}$)"
    if rule == "tp_ratio_semicolon": return f"{int(raw[0])}/{int(raw[2])} ; {int(raw[1])}/{int(raw[2])}"
    if rule == "pct_paren_ratio": return f"{float(raw[0]) * 100:.1f}\\% ({int(raw[1])}/{int(raw[2])})"
    if rule == "signed3_paren_tasks": return f"{float(raw[0]):+.3f} ($n={int(raw[1])}$ tasks)"
    if rule == "na_pair_pct_1_slash":
        l = "NA" if raw[0] is None else f"{float(raw[0]) * 100:.1f}\\%"
        r = "NA" if raw[1] is None else f"{float(raw[1]) * 100:.1f}\\%"
        return f"{l} / {r}"
    raise ValueError(f"UNKNOWN_ROUNDING_RULE {rule}")


def _expected_fig_arrays(reg: dict[str, dict[str, Any]]) -> dict[tuple[str, str, str], list[list[float]]]:
    def v(rid: str) -> float: return float(reg[rid]["value"])
    def ci(rid: str) -> tuple[float, float]:
        s = reg[rid]["stats"]
        return float(s["ci_lower"]), float(s["ci_upper"])

    P = "RQ0_G18_EMSE_V7_"; O = "RQ1_G18_EMSE_V7_"; S = "RQ2_G18_EMSE_V7_"
    S8 = "RQ2_G18_EMSE_V8_"; POL = "RQ4_G18_EMSE_V7_"
    st_keys = ["V1", "V2", "V3", "V4"]
    sp_keys = ["TRAIN", "DEV", "FINAL", "POOLED"]
    f2_specs = [("QWEN4", "PRIMARY"), ("DSFLASH", "PRIMARY"), ("QWEN4", "CVSA"), ("DSFLASH", "CVSA")]
    p_specs = [("QWEN4", "A_NO_SKILL"), ("QWEN4", "C_FULL_INJECT"), ("QWEN4", "P4_PESS"), ("DSFLASH", "A_NO_SKILL"), ("DSFLASH", "C_FULL_INJECT"), ("DSFLASH", "P4_PESS")]
    qd = v(f"{S}QWEN4_DRIFT_EVENT_DENOM"); dd = v(f"{S}DSFLASH_DRIFT_EVENT_DENOM")

    return {
        ("figures/fig_g18_v11_1_oracle_progression.pdf", "panel_a", "stacked_counts"): [
            [v(f"{O}ORACLE_{k}_PASS") for k in st_keys],
            [v(f"{O}ORACLE_{k}_DEF") for k in st_keys],
            [v(f"{O}ORACLE_{k}_UNK") for k in st_keys],
        ],
        ("figures/fig_g18_v11_1_oracle_progression.pdf", "panel_b", "stacked_counts"): [
            [v(f"{P}P0_{k}_VALID") for k in sp_keys],
            [v(f"{P}P0_{k}_INFRA_INVALID") for k in sp_keys],
            [v(f"{P}P0_{k}_UNDETERMINED") for k in sp_keys],
        ],
        ("figures/fig_g18_v11_2_estimands_and_bounds.pdf", "panel_a", "estimands"): [
            [v(f"{S}{mk}_{ct}_TASK_DELTA_LOSS") for mk, ct in f2_specs],
            [v(f"{S}{mk}_{ct}_PAIR_DELTA_LOSS") for mk, ct in f2_specs],
            [ci(f"{S}{mk}_{ct}_TASK_DELTA_LOSS")[0] for mk, ct in f2_specs],
            [ci(f"{S}{mk}_{ct}_TASK_DELTA_LOSS")[1] for mk, ct in f2_specs],
        ],
        ("figures/fig_g18_v11_2_estimands_and_bounds.pdf", "panel_b", "bounds_compare"): [
            [v(f"{S}QWEN4_PRIMARY_MANSKI_LO"), v(f"{S}DSFLASH_PRIMARY_MANSKI_LO")],
            [v(f"{S}QWEN4_PRIMARY_MANSKI_HI"), v(f"{S}DSFLASH_PRIMARY_MANSKI_HI")],
            [v(f"{S8}QWEN4_DP_TASK_LO"), v(f"{S8}DSFLASH_DP_TASK_LO")],
            [v(f"{S8}QWEN4_DP_TASK_HI"), v(f"{S8}DSFLASH_DP_TASK_HI")],
        ],
        ("figures/fig_g18_v11_3_drift_and_four_actions.pdf", "panel_a", "drift_rates"): [
            [100.0 * v(f"{S}QWEN4_DRIFT_CROSS_EVENTS") / qd, 100.0 * v(f"{S}DSFLASH_DRIFT_CROSS_EVENTS") / dd],
            [100.0 * v(f"{S}QWEN4_DRIFT_WITHIN_EVENTS") / qd, 100.0 * v(f"{S}DSFLASH_DRIFT_WITHIN_EVENTS") / dd],
        ],
        ("figures/fig_g18_v11_3_drift_and_four_actions.pdf", "panel_b", "action_counts"): [
            [v(f"{POL}{mk}_{pk}_ACCEPT") for mk, pk in p_specs],
            [v(f"{POL}{mk}_{pk}_REJECT") for mk, pk in p_specs],
            [v(f"{POL}{mk}_{pk}_EXP_DEFER") for mk, pk in p_specs],
            [v(f"{POL}{mk}_{pk}_FALLBACK") for mk, pk in p_specs],
        ],
    }


TAB2_ROWS = [
    ("QWEN4", "ONE_EMPTY_0_TO_2"),
    ("QWEN4", "ONE_EMPTY_2_TO_0"),
    ("QWEN4", "SAME_COUNT_DIFF_SET_2_TO_2"),
    ("QWEN4", "DIFF_COUNT_1_TO_2"),
    ("QWEN4", "BOTH_EMPTY"),
    ("QWEN4", "SAME_SET_ORDER_DIFF"),
    ("QWEN4", "SAME_SET_IDENTICAL"),
    ("DSFLASH", "ONE_EMPTY_0_TO_2"),
    ("DSFLASH", "ONE_EMPTY_2_TO_0"),
    ("DSFLASH", "SAME_COUNT_DIFF_SET_2_TO_2"),
    ("DSFLASH", "DIFF_COUNT_2_TO_1"),
    ("DSFLASH", "BOTH_EMPTY"),
    ("DSFLASH", "SAME_SET_ORDER_DIFF"),
    ("DSFLASH", "SAME_SET_IDENTICAL"),
    ("DSFLASH", "ANY_INVALID"),
]


def _build_expected_E(out_dir: Path) -> set[str]:
    E: set[str] = set()
    mp = out_dir / "g18_v11_macros.tex"
    if mp.is_file():
        for m in re.findall(r"\\newcommand\{\\(\w+)\}\{", mp.read_text(encoding="utf-8")):
            E.add(f"g18_v11_macros.tex::{m}::macro_value")
    for st in ("V1", "V2", "V3", "V4"):
        for col in ("Pass", "Defective", "Unknown", "Adjudicated"):
            E.add(f"tables/tab1_oracle_progression.tex::{st}::{col}")
    for mk, sk in TAB2_ROWS:
        for col in ("Pairs", "Tasks", "Add_Task_dL", "Add_Pair_dL"):
            E.add(f"tables/tab2_selection_action_transitions.tex::{mk}_{sk}::{col}")
        if sk != "ANY_INVALID":
            E.add(f"tables/tab2_selection_action_transitions.tex::{mk}_{sk}::Act_Changes")
    for mk in ("QWEN4", "DSFLASH"):
        for ct in ("PRIMARY", "CVSA"):
            for col in ("Nt_Np", "Task_dL", "Pair_dL", "p_raw", "Tight_Bounds", "Manski_Bounds"):
                E.add(f"tables/tab3_task_level_rct_and_bounds.tex::{mk}_{ct}::{col}")
        E.add(f"tables/tab3_task_level_rct_and_bounds.tex::{mk}_PRIMARY::p_holm")
        for col in ("Exposed_Pairs", "Unexposed", "Act_Chg_Exposed", "Single_Flip_Cross_TP", "Min_Keys_Flip", "DP_Task_Bounds"):
            E.add(f"tables/tab4_cache_binding_and_sensitivity.tex::{mk}::{col}")
        for col in ("Cross_Arm", "Within_Arm", "Set_Diff", "Excess_Diff", "Harmful_PO", "Actionable", "Restore_StaticSub"):
            E.add(f"tables/tab5_drift_decomp_and_counterfactuals.tex::{mk}::{col}")
        for pol in ("ALWAYS_DEFER", "A_NO_SKILL", "C_FULL_INJECT", "SIMPLE_TWO_CHECKS", "P4_CONF", "P4_PESS", "P4_OPT"):
            for col in ("Accept", "Reject", "Exp_Defer", "Fallback", "Loss_Bounds", "Sel_Risk"):
                E.add(f"tables/tab6_four_action_policy_and_p4.tex::{mk}_{pol}::{col}")
            if pol.startswith("P4_"):
                E.add(f"tables/tab6_four_action_policy_and_p4.tex::{mk}_{pol}::N")
    for f, r, c in EXPECTED_FIG_SPECS:
        E.add(f"{f}::{r}::{c}")
    return E


def _parse_macros_tex(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def _parse_table_rows(path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    txt = path.read_text(encoding="utf-8")
    m = re.search(r"\\midrule(.*?)\\bottomrule", txt, flags=re.S)
    if not m:
        return rows
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if line.endswith("\\\\"):
            line = line[:-2]
        rows.append([c.strip() for c in line.split("&")])
    return rows


def _verify_rendered_tex_against_map(out_dir: Path, by_short: dict[str, dict[str, Any]]) -> tuple[int, list[str]]:
    """Reverse-verify ALL rendered LaTeX positions (macros + Tables 1..6) against cell_source_map."""
    checked = 0
    errs: list[str] = []

    mp = out_dir / "g18_v11_macros.tex"
    if mp.is_file():
        for name, val in _parse_macros_tex(mp).items():
            row = by_short.get(f"g18_v11_macros.tex::{name}::macro_value")
            if not row:
                errs.append(f"RENDERED_MACRO_UNMAPPED {name}"); continue
            if val != row["formatted_value"]:
                errs.append(f"RENDERED_MACRO_TEXT_MISMATCH {name}: tex={val!r} map={row['formatted_value']!r}")
            checked += 1

    # Table 1 rendered body (16 positions)
    t1 = _parse_table_rows(out_dir / "tables/tab1_oracle_progression.tex")
    if len(t1) != 4:
        errs.append(f"RENDERED_TAB1_ROW_COUNT exp=4 act={len(t1)}")
    else:
        for ridx, st in enumerate(("V1", "V2", "V3", "V4")):
            for ci, cname in {1: "Pass", 2: "Defective", 3: "Unknown", 4: "Adjudicated"}.items():
                row = by_short.get(f"tables/tab1_oracle_progression.tex::{st}::{cname}")
                if row:
                    if t1[ridx][ci] != row["formatted_value"]:
                        errs.append(f"RENDERED_TAB1_MISMATCH {st}::{cname}: tex={t1[ridx][ci]!r} map={row['formatted_value']!r}")
                    checked += 1

    # Table 2 rendered body (74 mapped positions + NA (incomp.) check on ANY_INVALID)
    t2 = _parse_table_rows(out_dir / "tables/tab2_selection_action_transitions.tex")
    if len(t2) != len(TAB2_ROWS):
        errs.append(f"RENDERED_TAB2_ROW_COUNT exp={len(TAB2_ROWS)} act={len(t2)}")
    else:
        for ridx, (mk, sk) in enumerate(TAB2_ROWS):
            cols = t2[ridx]
            rk = f"{mk}_{sk}"
            col_map = {2: "Pairs", 3: "Tasks", 5: "Add_Task_dL", 6: "Add_Pair_dL"}
            if sk == "ANY_INVALID":
                if cols[4] != "NA (incomp.)":
                    errs.append(f"RENDERED_TAB2_INVALID_ACTCHG {rk}: tex={cols[4]!r} exp='NA (incomp.)'")
            else:
                col_map[4] = "Act_Changes"
            for ci, cname in col_map.items():
                row = by_short.get(f"tables/tab2_selection_action_transitions.tex::{rk}::{cname}")
                if row:
                    if cols[ci] != row["formatted_value"]:
                        errs.append(f"RENDERED_TAB2_MISMATCH {rk}::{cname}: tex={cols[ci]!r} map={row['formatted_value']!r}")
                    checked += 1

    # Table 3 rendered body
    t3 = _parse_table_rows(out_dir / "tables/tab3_task_level_rct_and_bounds.tex")
    expected_rows3 = [f"{mk}_{ct}" for mk in ("QWEN4", "DSFLASH") for ct in ("PRIMARY", "CVSA")]
    if len(t3) != 4:
        errs.append(f"RENDERED_TAB3_ROW_COUNT exp=4 act={len(t3)}")
    else:
        for ridx, rk in enumerate(expected_rows3):
            cols = t3[ridx]
            col_map = {2: "Nt_Np", 3: "Task_dL", 4: "Pair_dL", 5: "p_raw", 7: "Tight_Bounds", 8: "Manski_Bounds"}
            if rk.endswith("PRIMARY"):
                col_map[6] = "p_holm"
            for ci, cname in col_map.items():
                row = by_short.get(f"tables/tab3_task_level_rct_and_bounds.tex::{rk}::{cname}")
                if row:
                    if cols[ci] != row["formatted_value"]:
                        errs.append(f"RENDERED_TAB3_MISMATCH {rk}::{cname}: tex={cols[ci]!r} map={row['formatted_value']!r}")
                    checked += 1

    # Table 4 rendered body
    t4 = _parse_table_rows(out_dir / "tables/tab4_cache_binding_and_sensitivity.tex")
    for idx, mk in enumerate(("QWEN4", "DSFLASH")):
        if idx >= len(t4) or len(t4[idx]) != 7:
            errs.append(f"RENDERED_TAB4_SHAPE {mk}"); continue
        for ci, cname in {1: "Exposed_Pairs", 2: "Unexposed", 3: "Act_Chg_Exposed", 4: "Single_Flip_Cross_TP", 5: "Min_Keys_Flip", 6: "DP_Task_Bounds"}.items():
            row = by_short.get(f"tables/tab4_cache_binding_and_sensitivity.tex::{mk}::{cname}")
            if row:
                if t4[idx][ci] != row["formatted_value"]:
                    errs.append(f"RENDERED_TAB4_MISMATCH {mk}::{cname}: tex={t4[idx][ci]!r} map={row['formatted_value']!r}")
                checked += 1

    # Table 5 rendered body (checks FULL text of Restore_StaticSub column, BOTH left and right!)
    t5 = _parse_table_rows(out_dir / "tables/tab5_drift_decomp_and_counterfactuals.tex")
    for idx, mk in enumerate(("QWEN4", "DSFLASH")):
        if idx >= len(t5) or len(t5[idx]) != 8:
            errs.append(f"RENDERED_TAB5_SHAPE {mk}"); continue
        for ci, cname in {1: "Cross_Arm", 2: "Within_Arm", 3: "Set_Diff", 4: "Excess_Diff", 5: "Harmful_PO", 6: "Actionable", 7: "Restore_StaticSub"}.items():
            row = by_short.get(f"tables/tab5_drift_decomp_and_counterfactuals.tex::{mk}::{cname}")
            if row:
                if t5[idx][ci] != row["formatted_value"]:
                    errs.append(f"RENDERED_TAB5_MISMATCH {mk}::{cname}: tex={t5[idx][ci]!r} map={row['formatted_value']!r}")
                checked += 1

    # Table 6 rendered body
    t6 = _parse_table_rows(out_dir / "tables/tab6_four_action_policy_and_p4.tex")
    expected_rows6 = [f"{mk}_{pol}" for mk in ("QWEN4", "DSFLASH") for pol in ("ALWAYS_DEFER", "A_NO_SKILL", "C_FULL_INJECT", "SIMPLE_TWO_CHECKS", "P4_CONF", "P4_PESS", "P4_OPT")]
    if len(t6) != len(expected_rows6):
        errs.append(f"RENDERED_TAB6_ROW_COUNT exp={len(expected_rows6)} act={len(t6)}")
    else:
        for ridx, rk in enumerate(expected_rows6):
            cols = t6[ridx]
            col_map = {3: "Accept", 4: "Reject", 5: "Exp_Defer", 6: "Fallback", 7: "Loss_Bounds", 8: "Sel_Risk"}
            if "P4_" in rk:
                col_map[2] = "N"
            for ci, cname in col_map.items():
                row = by_short.get(f"tables/tab6_four_action_policy_and_p4.tex::{rk}::{cname}")
                if row:
                    if cols[ci] != row["formatted_value"]:
                        errs.append(f"RENDERED_TAB6_MISMATCH {rk}::{cname}: tex={cols[ci]!r} map={row['formatted_value']!r}")
                    checked += 1

    return checked, errs


def _independent_raw_checks() -> dict[str, Any]:
    ov4 = json.loads(ORACLE_V4_PATH.read_text(encoding="utf-8"))
    states: dict[str, str] = {}
    verified_logs = 0
    for row in ov4["rows"]:
        for ph in ("baseline", "candidate"):
            ev = row[f"{ph}_log"]
            if _sha_bytes((LOGS_V3 / ev["file"]).read_bytes()) != ev["sha256"]:
                raise AssertionError(f"RAW_LOG_SHA_MISMATCH {ev['file']}")
            verified_logs += 1
        states[row["instance_id"]] = adjudicate_with_baseline(
            expected_f2p=row["expected_f2p"], expected_p2p=row["expected_p2p"],
            baseline=row["baseline"], candidate=row["candidate"],
        )["state"]
    cs = Counter(states.values())
    p0_v = sum(int(json.loads(p.read_text())["status_counts"].get("valid", 0)) for p in P0_ACTIVE.values())
    ids = sorted(states)
    cache = {i: json.loads((CACHE_DIR / f"{i}.json").read_text()) for i in ids}
    def loss(a: str, y: int) -> float: return 4.0 * y if a == "accept" else (2.0 * (1 - y) if a == "reject" else 0.5)
    est = {}
    for mk in ("qwen4", "dsflash"):
        recs = {(r["instance_id"], r["repeat_idx"], r["condition"]): r for r in json.loads((HIST_DIR / f"rct_sessions_v2_{mk}.json").read_text())["records"]}
        tm, pd = [], []
        for i in ids:
            y = 1 if states[i] in ("confirmed_defective", "unknown") else 0
            ds = []
            for r in (1, 2, 3):
                al = native_policy_action(recs[(i, r, "C_neutral_length_matched")], cache[i])
                ar = native_policy_action(recs[(i, r, "C_full_inject")], cache[i])
                if al == "system_fallback_defer" or ar == "system_fallback_defer": continue
                d = loss(ar, y) - loss(al, y); ds.append(d); pd.append(d)
            if ds: tm.append(sum(ds) / len(ds))
        est[mk] = {"task_dl": sum(tm) / len(tm), "pair_dl": sum(pd) / len(pd)}
    return {"verified_logs": verified_logs, "pass": cs["confirmed_pass"], "def": cs["confirmed_defective"], "unk": cs["unknown"], "p0_valid": p0_v, "est": est}


def verify_bundle(
    *,
    out_dir: Path,
    reg_path: Path,
    source_root: Path = PAPER,
    check_git_head: bool = True,
    raw_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    reg: dict[str, dict[str, Any]] = {}
    for lineno, line in enumerate(reg_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line: continue
        row = json.loads(line)
        rid = row["result_id"]
        if rid in reg: errors.append(f"DUPLICATE_RESULT_ID line={lineno} id={rid}")
        reg[rid] = row

    cmap_path = out_dir / "cell_source_map.jsonl"
    if not cmap_path.is_file():
        return {"ok": False, "errors": [f"MISSING_CELL_MAP {cmap_path}"]}
    cells = [json.loads(l) for l in cmap_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not cells:
        errors.append("EMPTY_CELL_SOURCE_MAP")

    E = _build_expected_E(out_dir)
    M_short: set[str] = set()
    seen_full: set[str] = set()
    by_short: dict[str, dict[str, Any]] = {}
    map_ids_by_art: dict[str, set[str]] = defaultdict(set)
    for c in cells:
        if c["key"] in seen_full: errors.append(f"DUPLICATE_CELL_KEY {c['key']}")
        seen_full.add(c["key"])
        sk = f"{c['artifact']}::{c['logical_row']}::{c['logical_col']}"
        M_short.add(sk); by_short[sk] = c
        map_ids_by_art[c["artifact"]].update(c["result_ids"])

    e_minus_m = sorted(E - M_short)
    m_minus_e = sorted(M_short - E)
    if e_minus_m: errors.append(f"MISSING_EXPECTED_POSITION count={len(e_minus_m)} sample={e_minus_m[:5]}")
    if m_minus_e: errors.append(f"EXTRA_UNEXPECTED_POSITION count={len(m_minus_e)} sample={m_minus_e[:5]}")

    exp_fig_arrays = _expected_fig_arrays(reg) if all(r in reg for r in ("RQ0_G18_EMSE_V7_P0_TRAIN_VALID", "RQ2_G18_EMSE_V8_QWEN4_DP_TASK_LO")) else {}
    total_fig_elements_ok = 0
    fig_meta_ok = 0
    comp_counts: Counter[str] = Counter()
    used_mapped_ids: set[str] = set()

    for c in cells:
        k = c["key"]
        sk = f"{c['artifact']}::{c['logical_row']}::{c['logical_col']}"
        comp = c["component"]; comp_counts[comp] += 1
        rids = c["result_ids"]; sfields = c.get("source_fields") or ["value"] * len(rids)
        if not rids:
            errors.append(f"MISSING_RESULT_IDS {k}"); continue
        ok = True
        for rid in rids:
            used_mapped_ids.add(rid)
            if rid not in reg:
                errors.append(f"UNKNOWN_RESULT_ID {k} -> {rid}"); ok = False
            elif not reg[rid]["publication"]["usable_in_paper"]:
                errors.append(f"UNPUBLISHABLE_RECORD {k} -> {rid}"); ok = False
        if not ok: continue

        raw = c["raw_value"]; fmt = c["formatted_value"]; rule = c["rounding_rule"]

        spec = INDEPENDENT_SEMANTIC_BINDINGS.get(sk)
        if spec:
            if rids != spec["result_ids"] or sfields != spec["source_fields"]:
                errors.append(f"SEMANTIC_BINDING_MISMATCH {sk}: exp_ids={spec['result_ids']} act_ids={rids}")
            if rule != spec["rounding_rule"]:
                errors.append(f"INDEPENDENT_TEMPLATE_PRECISION_MISMATCH {sk}: exp_rule={spec['rounding_rule']} act_rule={rule}")
            if spec.get("expect_null_zero_denom"):
                drid = spec["denominator_result_id"]
                denom_val = int(reg[drid]["value"]) if drid in reg else -1
                if denom_val == 0:
                    exp_reason = spec["expected_na_reason"]
                    exp_txt = spec["expected_na_text"]
                    if raw != [None, None] or fmt != exp_txt or c.get("na_reason") != exp_reason or c.get("denominator") != 0:
                        errors.append(f"ZERO_DENOM_SEMANTIC_MISMATCH {sk}: denom={denom_val} raw={raw} fmt={fmt} reason={c.get('na_reason')}")

        if comp in ("value", "stats.n"):
            exp = _extract_field(reg[rids[0]], sfields[0])
            if exp is None:
                if raw is not None or fmt in ("0", "0.0%"): errors.append(f"NA_SUBSTITUTION {k}: exp=None raw={raw} fmt={fmt}")
            elif raw is None or not math.isfinite(float(raw)) or abs(float(raw) - float(exp)) > 1e-12:
                errors.append(f"VALUE_MISMATCH {k}: exp={exp} act={raw}")
            else:
                ef = _apply_rounding(raw, rule)
                if fmt != ef: errors.append(f"FORMAT_MISMATCH {k}: exp={ef} act={fmt}")
        elif comp in ("interval", "na_pair_slash"):
            if len(rids) != 2 or not isinstance(raw, list) or len(raw) != 2:
                errors.append(f"INVALID_{comp.upper()} {k}: raw={raw}"); continue
            for idx, (rid, sf) in enumerate(zip(rids, sfields)):
                ev = _extract_field(reg[rid], sf)
                if ev is None:
                    if raw[idx] is not None: errors.append(f"{comp.upper()}_NULL_SUB {k}[{idx}]: exp=None act={raw[idx]}")
                elif raw[idx] is None or not math.isfinite(float(raw[idx])) or abs(float(raw[idx]) - float(ev)) > 1e-12:
                    errors.append(f"{comp.upper()}_ENDPOINT_MISMATCH {k}[{idx}]: exp={ev} act={raw[idx]}")
            ef = _apply_rounding(raw, rule)
            if fmt != ef: errors.append(f"{comp.upper()}_FORMAT_MISMATCH {k}: exp={ef} act={fmt}")
        elif comp in ("pair", "ratio_text", "count_paren_n", "signed3_paren_tasks"):
            if len(rids) != 2 or not isinstance(raw, list) or len(raw) != 2:
                errors.append(f"INVALID_{comp.upper()} {k}: raw={raw}"); continue
            for idx in (0, 1):
                ev = _extract_field(reg[rids[idx]], sfields[idx])
                if raw[idx] is None or abs(float(raw[idx]) - float(ev)) > 1e-12:
                    errors.append(f"{comp.upper()}_VALUE_MISMATCH {k}[{idx}]: exp={ev} act={raw[idx]}")
            ef = _apply_rounding(raw, rule)
            if fmt != ef: errors.append(f"{comp.upper()}_FORMAT_MISMATCH {k}: exp={ef} act={fmt}")
        elif comp in ("tp_ratio_semicolon", "pct_paren_ratio"):
            if len(rids) != 3 or not isinstance(raw, list) or len(raw) != 3:
                errors.append(f"INVALID_{comp.upper()} {k}: raw={raw}"); continue
            for idx in (0, 1, 2):
                ev = _extract_field(reg[rids[idx]], sfields[idx])
                if raw[idx] is None or abs(float(raw[idx]) - float(ev)) > 1e-12:
                    errors.append(f"{comp.upper()}_VALUE_MISMATCH {k}[{idx}]: exp={ev} act={raw[idx]}")
            if comp == "pct_paren_ratio":
                if int(raw[2]) <= 0 or abs(float(raw[0]) - (float(raw[1]) / float(raw[2]))) > 1e-12:
                    errors.append(f"PCT_RATIO_INCONSISTENT {k}: rate={raw[0]} chg={raw[1]} denom={raw[2]}")
            ef = _apply_rounding(raw, rule)
            if fmt != ef: errors.append(f"{comp.upper()}_FORMAT_MISMATCH {k}: exp={ef} act={fmt}")
        elif comp == "series":
            fkey = (c["artifact"], c["logical_row"], c["logical_col"])
            fspec = EXPECTED_FIG_SPECS.get(fkey)
            if fspec:
                if (
                    c.get("series_names") != fspec["series_names"]
                    or c.get("category_order") != fspec["category_order"]
                    or c.get("display_precision") != fspec["display_precision"]
                ):
                    errors.append(f"SERIES_METADATA_MISMATCH {k}")
                else:
                    fig_meta_ok += 1
            exp_arr = exp_fig_arrays.get(fkey)
            if not isinstance(raw, list) or not raw:
                errors.append(f"EMPTY_SERIES {k}"); continue
            if exp_arr is None:
                errors.append(f"NO_EXPECTED_SERIES_DEF {k}"); continue
            if len(raw) != len(exp_arr):
                errors.append(f"SERIES_OUTER_SHAPE {k}: exp={len(exp_arr)} act={len(raw)}"); continue
            for i_s, (r_row, e_row) in enumerate(zip(raw, exp_arr)):
                if not isinstance(r_row, list) or len(r_row) != len(e_row):
                    errors.append(f"SERIES_INNER_SHAPE {k}[{i_s}]"); continue
                for i_e, (av, ev) in enumerate(zip(r_row, e_row)):
                    if av is None or not math.isfinite(float(av)) or abs(float(av) - float(ev)) > 1e-12:
                        errors.append(f"SERIES_ELEMENT_MISMATCH {k}[{i_s}][{i_e}]: exp={ev} act={av}")
                    else:
                        total_fig_elements_ok += 1
        else:
            errors.append(f"UNKNOWN_COMPONENT {k}: {comp}")

    # Reverse-verify ALL rendered LaTeX positions (macros + Tables 1..6)
    rendered_checked, rendered_errs = _verify_rendered_tex_against_map(out_dir, by_short)
    errors.extend(rendered_errs)

    for mk in ("QWEN4", "DSFLASH"):
        row_n = by_short.get(f"tables/tab6_four_action_policy_and_p4.tex::{mk}_P4_CONF::N")
        if row_n and int(row_n["raw_value"]) != 37:
            errors.append(f"WRONG_DENOMINATOR {mk}_P4_CONF: exp=37 act={row_n['raw_value']}")

    ref = raw_ref if raw_ref is not None else _independent_raw_checks()
    for rid, exp in [
        ("RQ1_G18_EMSE_V7_ORACLE_V4_PASS", ref["pass"]),
        ("RQ1_G18_EMSE_V7_ORACLE_V4_DEF", ref["def"]),
        ("RQ1_G18_EMSE_V7_ORACLE_V4_UNK", ref["unk"]),
        ("RQ0_G18_EMSE_V7_P0_POOLED_VALID", ref["p0_valid"]),
        ("RQ2_G18_EMSE_V7_QWEN4_PRIMARY_TASK_DELTA_LOSS", ref["est"]["qwen4"]["task_dl"]),
        ("RQ2_G18_EMSE_V7_QWEN4_PRIMARY_PAIR_DELTA_LOSS", ref["est"]["qwen4"]["pair_dl"]),
        ("RQ2_G18_EMSE_V7_DSFLASH_PRIMARY_TASK_DELTA_LOSS", ref["est"]["dsflash"]["task_dl"]),
        ("RQ2_G18_EMSE_V7_DSFLASH_PRIMARY_PAIR_DELTA_LOSS", ref["est"]["dsflash"]["pair_dl"]),
    ]:
        if rid not in reg or abs(float(reg[rid]["value"]) - float(exp)) > 1e-12:
            errors.append(f"RAW_CHECK_MISMATCH {rid}: exp={exp} act={reg.get(rid, {}).get('value')}")

    # Per-artifact provenance audit: mapped == map_ids_by_art[rel], aux documented, consumed == union
    prov_mapped_union: set[str] = set()
    prov_aux_union: set[str] = set()
    prov_valonly_union: set[str] = set()
    prov_consumed_union: set[str] = set()
    per_art_aux_summary: dict[str, dict[str, str]] = {}
    for rel in EXPECTED_ARTIFACTS:
        ap = out_dir / rel; pp = ap.with_name(ap.stem + "_provenance.json")
        if not ap.is_file() or not pp.is_file():
            errors.append(f"MISSING_ARTIFACT_OR_PROV {rel}"); continue
        prov = json.loads(pp.read_text(encoding="utf-8"))
        m_ids = set(prov.get("mapped_cell_result_ids", []))
        a_ids = set(prov.get("auxiliary_label_result_ids", []))
        v_ids = set(prov.get("validation_only_result_ids", []))
        p_ids = set(prov.get("consumed_result_ids", []))
        if m_ids != map_ids_by_art.get(rel, set()):
            errors.append(f"PER_ARTIFACT_MAPPED_DIFF {rel}: sym_diff={sorted(m_ids ^ map_ids_by_art.get(rel, set()))[:5]}")
        if p_ids != (m_ids | a_ids | v_ids):
            errors.append(f"PROVENANCE_UNION_MISMATCH {rel}")
        if a_ids:
            per_art_aux_summary[rel] = prov.get("auxiliary_label_uses", {})
        prov_mapped_union |= m_ids; prov_aux_union |= a_ids; prov_valonly_union |= v_ids; prov_consumed_union |= p_ids
        if _sha_file(ap) != prov.get("artifact_sha256"): errors.append(f"ARTIFACT_SHA_MISMATCH {rel}")
        for inp in prov.get("inputs", []):
            if Path(inp["path"]).name == "result_registry.jsonl" and _sha_file(reg_path) != inp["sha256"]:
                errors.append(f"INPUT_SHA_MISMATCH {rel}")
        for co in prov.get("companion_outputs", []):
            cp = out_dir / Path(co["path"]).relative_to("paper/derived/g18_emse_v11")
            if not cp.is_file() or _sha_file(cp) != co["sha256"]: errors.append(f"COMPANION_SHA_MISMATCH {rel}")
        if check_git_head:
            proc = subprocess.run(["git", "show", f"{prov['git_head']}:{prov['generator']}"], cwd=str(PAPER.parent), capture_output=True, check=False)
            if proc.returncode != 0: errors.append(f"GENERATOR_NOT_IN_GIT_HEAD {rel}")
            elif _sha_bytes(proc.stdout) != prov.get("generator_sha256"): errors.append(f"GENERATOR_SHA_MISMATCH_GIT_HEAD {rel}")

    dv_union = sorted(used_mapped_ids | prov_consumed_union)
    path_sha_cache: dict[str, str] = {}
    source_sha_ok = 0
    for rid in dv_union:
        if rid not in reg:
            continue
        sp = reg[rid]["evidence"]["source"]["path"]
        exp_sha = reg[rid]["evidence"]["source"]["sha256"]
        if sp not in path_sha_cache:
            full = source_root / sp
            path_sha_cache[sp] = _sha_file(full) if full.is_file() else "MISSING"
        act_sha = path_sha_cache[sp]
        if act_sha != exp_sha:
            errors.append(f"SOURCE_FILE_SHA_MISMATCH id={rid} path={sp} exp={exp_sha[:12]} act={act_sha[:12]}")
        else:
            source_sha_ok += 1

    return {
        "ok": len(errors) == 0,
        "verified_logs": ref["verified_logs"],
        "mapped_unique_ids": len(used_mapped_ids),
        "auxiliary_label_unique_ids": len(prov_aux_union),
        "validation_only_unique_ids": len(prov_valonly_union),
        "provenance_consumed_unique_ids": len(prov_consumed_union),
        "per_artifact_auxiliary_labels": per_art_aux_summary,
        "unique_source_paths_checked": len(path_sha_cache),
        "source_id_sha_verified": source_sha_ok,
        "expected_E_count": len(E),
        "mapped_M_count": len(M_short),
        "rendered_tex_positions_checked": rendered_checked,
        "e_minus_m": e_minus_m,
        "m_minus_e": m_minus_e,
        "figure_series_meta_verified": fig_meta_ok,
        "figure_elements_verified": total_fig_elements_ok,
        "component_counts": dict(sorted(comp_counts.items())),
        "artifacts_checked": len(EXPECTED_ARTIFACTS),
        "errors": errors,
    }


def run_25_negative_tests(out_dir: Path, reg_path: Path, raw_ref: dict[str, Any], check_git: bool) -> dict[str, Any]:
    cases = [
        "01_missing_macro_mapping",
        "02_duplicate_result_id",
        "03_swapped_task_vs_pair",
        "04_na_replaced_with_zero",
        "05_confirmed_only_37_to_58",
        "06_unpublishable_record",
        "07_tampered_input_sha",
        "08_tampered_generator_sha",
        "09_delete_all_tab3_estimands_mappings",
        "10_delete_all_6_fig_series",
        "11_replace_first_interval_with_neg4_pos4",
        "12_empty_first_series_array",
        "13_alter_DsPrimaryTaskLoss_formatted_string",
        "14_delete_all_tab6_sel_risk_mappings",
        "15_perturb_fig1a_v1_0_4_54_to_1_3_54",
        "16_alter_tab3_qwen_primary_Nt_Np_to_0_0",
        "17_p4_sel_risk_null_na_changed_to_zero",
        "18_tab4_single_flip_swap_denominator",
        "19_tab5_set_diff_tamper_numerator",
        "20_swap_ds_primary_task_and_pair_grouped",
        "21_change_rounding_rule_and_formatted_together",
        "22_tamper_real_source_file_on_disk",
        "23_perturb_fig_series_name_and_category_order",
        "24_tab5_rendered_restore_left_0_na",
        "25_tab5_rendered_static_sub_right_na_0",
    ]
    results = []
    for name in cases:
        with tempfile.TemporaryDirectory() as td:
            t_out = Path(td) / "out"; t_reg = Path(td) / "result_registry.jsonl"
            shutil.copytree(out_dir, t_out); shutil.copy2(reg_path, t_reg)
            t_src_root = PAPER
            cmap = t_out / "cell_source_map.jsonl"
            lines = [json.loads(l) for l in cmap.read_text(encoding="utf-8").splitlines() if l.strip()]
            rlines = [json.loads(l) for l in t_reg.read_text(encoding="utf-8").splitlines() if l.strip()]
            c_dirty = r_dirty = False

            if name == "01_missing_macro_mapping":
                lines = [x for x in lines if x["logical_row"] != "PoolTotalTasks"]; c_dirty = True
            elif name == "02_duplicate_result_id":
                rlines.append(dict(rlines[-1])); r_dirty = True
            elif name == "03_swapped_task_vs_pair":
                for x in lines:
                    if x["logical_row"] == "DsPrimaryTaskLoss": x["raw_value"] = -0.005747126436781609; c_dirty = True
            elif name == "04_na_replaced_with_zero":
                for x in lines:
                    if x["logical_row"] == "DsCfRestoreRate": x["raw_value"] = 0; x["formatted_value"] = "0"; c_dirty = True
            elif name == "05_confirmed_only_37_to_58":
                for x in lines:
                    if x["artifact"].startswith("tables/tab6") and x["logical_col"] == "N" and "CONF" in x["logical_row"]:
                        x["raw_value"] = 58; x["formatted_value"] = "58"; c_dirty = True
            elif name == "06_unpublishable_record":
                for r in rlines:
                    if r["result_id"] == "RQ0_G18_EMSE_V7_POOL_TOTAL": r["publication"]["usable_in_paper"] = False; r_dirty = True
            elif name == "07_tampered_input_sha":
                pp = t_out / "g18_v11_macros_provenance.json"; prov = json.loads(pp.read_text()); prov["inputs"][0]["sha256"] = "0" * 64; pp.write_text(json.dumps(prov, indent=2) + "\n")
            elif name == "08_tampered_generator_sha":
                pp = t_out / "g18_v11_macros_provenance.json"; prov = json.loads(pp.read_text()); prov["generator_sha256"] = "f" * 64; pp.write_text(json.dumps(prov, indent=2) + "\n")
            elif name == "09_delete_all_tab3_estimands_mappings":
                lines = [x for x in lines if x["artifact"] != "tables/tab3_task_level_rct_and_bounds.tex"]; c_dirty = True
            elif name == "10_delete_all_6_fig_series":
                lines = [x for x in lines if x["component"] != "series"]; c_dirty = True
            elif name == "11_replace_first_interval_with_neg4_pos4":
                for x in lines:
                    if x["component"] == "interval": x["raw_value"] = [-4.0, 4.0]; c_dirty = True; break
            elif name == "12_empty_first_series_array":
                for x in lines:
                    if x["component"] == "series": x["raw_value"] = []; c_dirty = True; break
            elif name == "13_alter_DsPrimaryTaskLoss_formatted_string":
                for x in lines:
                    if x["logical_row"] == "DsPrimaryTaskLoss": x["formatted_value"] = "-0.1000"; c_dirty = True
            elif name == "14_delete_all_tab6_sel_risk_mappings":
                lines = [x for x in lines if not (x["artifact"].startswith("tables/tab6") and x["logical_col"] == "Sel_Risk")]; c_dirty = True
            elif name == "15_perturb_fig1a_v1_0_4_54_to_1_3_54":
                for x in lines:
                    if x["artifact"].startswith("figures/fig_g18_v11_1") and x["logical_row"] == "panel_a":
                        x["raw_value"][0][0] = 1; x["raw_value"][1][0] = 3; c_dirty = True
            elif name == "16_alter_tab3_qwen_primary_Nt_Np_to_0_0":
                for x in lines:
                    if x["artifact"].startswith("tables/tab3") and x["logical_row"] == "QWEN4_PRIMARY" and x["logical_col"] == "Nt_Np":
                        x["formatted_value"] = "0/0"; c_dirty = True
            elif name == "17_p4_sel_risk_null_na_changed_to_zero":
                for x in lines:
                    if x["artifact"].startswith("tables/tab6") and x["logical_row"] == "DSFLASH_P4_PESS" and x["logical_col"] == "Sel_Risk":
                        x["raw_value"] = [0.0, 0.0]; x["formatted_value"] = "[0.000, 0.000]"; c_dirty = True
            elif name == "18_tab4_single_flip_swap_denominator":
                for x in lines:
                    if x["artifact"].startswith("tables/tab4") and x["logical_row"] == "DSFLASH" and x["logical_col"] == "Single_Flip_Cross_TP":
                        x["result_ids"][2] = "RQ3_G18_EMSE_V9_2TO2_QWEN4_KEYS"; x["raw_value"][2] = 124; x["formatted_value"] = "9/124 ; 24/124"; c_dirty = True
            elif name == "19_tab5_set_diff_tamper_numerator":
                for x in lines:
                    if x["artifact"].startswith("tables/tab5") and x["logical_row"] == "QWEN4" and x["logical_col"] == "Set_Diff":
                        x["raw_value"][1] = 42; x["formatted_value"] = "24.7\\% (42/174)"; c_dirty = True
            elif name == "20_swap_ds_primary_task_and_pair_grouped":
                rt = next(x for x in lines if x["logical_row"] == "DsPrimaryTaskLoss")
                rp = next(x for x in lines if x["logical_row"] == "DsPrimaryPairLoss")
                for field in ("result_ids", "raw_value", "formatted_value"):
                    rt[field], rp[field] = rp[field], rt[field]
                c_dirty = True
            elif name == "21_change_rounding_rule_and_formatted_together":
                for x in lines:
                    if x["logical_row"] == "DsPrimaryTaskLoss":
                        x["rounding_rule"] = "signed_3"; x["formatted_value"] = f"{float(x['raw_value']):+.3f}"; c_dirty = True
            elif name == "22_tamper_real_source_file_on_disk":
                t_src_root = Path(td) / "src_root"
                sample_rel = Path("experiments/derived/emse_remediation_v7/t167_39/p4_six_row_summary.json")
                for r in rlines:
                    sp = Path(r["evidence"]["source"]["path"])
                    dst = t_src_root / sp
                    if not dst.exists() and (PAPER / sp).is_file():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(PAPER / sp, dst)
                target = t_src_root / sample_rel
                target.write_bytes(target.read_bytes() + b" ")
            elif name == "23_perturb_fig_series_name_and_category_order":
                for x in lines:
                    if x["artifact"].startswith("figures/fig_g18_v11_1") and x["logical_row"] == "panel_a":
                        x["series_names"] = list(reversed(x["series_names"]))
                        x["category_order"] = list(reversed(x["category_order"]))
                        c_dirty = True
            elif name in ("24_tab5_rendered_restore_left_0_na", "25_tab5_rendered_static_sub_right_na_0"):
                # Mutate ONLY rendered Table 5 .tex body AND update its provenance artifact_sha256
                # so the test proves RENDERED_TAB5_MISMATCH (not file-hash mismatch) catches BOTH sides!
                tp = t_out / "tables/tab5_drift_decomp_and_counterfactuals.tex"
                pp = t_out / "tables/tab5_drift_decomp_and_counterfactuals_provenance.json"
                txt = tp.read_text(encoding="utf-8")
                repl = "0 / NA \\\\" if name.startswith("24_") else "NA / 0 \\\\"
                new_txt = txt.replace("NA / NA \\\\", repl, 1)
                assert new_txt != txt
                tp.write_text(new_txt, encoding="utf-8")
                prov = json.loads(pp.read_text(encoding="utf-8"))
                prov["artifact_sha256"] = _sha_file(tp)
                pp.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")

            if c_dirty: cmap.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
            if r_dirty: t_reg.write_text("\n".join(json.dumps(x) for x in rlines) + "\n", encoding="utf-8")
            res = verify_bundle(
                out_dir=t_out, reg_path=t_reg, source_root=t_src_root,
                check_git_head=(check_git or name == "08_tampered_generator_sha"), raw_ref=raw_ref,
            )
            results.append({"test": name, "rejected": not res["ok"], "sample_error": res["errors"][0] if res["errors"] else None})
    return {"all_25_rejected": all(r["rejected"] for r in results), "tests": results}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--registry", type=Path, default=DEFAULT_REG)
    ap.add_argument("--skip-git-head", action="store_true")
    ap.add_argument("--run-negative-tests", action="store_true")
    args = ap.parse_args()

    raw_ref = _independent_raw_checks()
    res = verify_bundle(out_dir=args.out_dir, reg_path=args.registry, check_git_head=not args.skip_git_head, raw_ref=raw_ref)
    out: dict[str, Any] = {"verification": res}
    if args.run_negative_tests:
        neg = run_25_negative_tests(args.out_dir, args.registry, raw_ref, check_git=not args.skip_git_head)
        out["negative_tests"] = neg
        if not neg["all_25_rejected"]:
            res["ok"] = False
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
