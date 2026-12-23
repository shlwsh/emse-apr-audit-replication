"""EMSE v11 single-source exporter: resolves the two remaining technical checks
from the v10 EIC review:
  1. Table 5 Restore / Static Sub column binds BOTH sides (SINGLE_SLOT_RESTORE_RATE
     and RQ3_G18_EMSE_V11_{mk}_STATIC_SUB_RATE, both null_informative with denominator
     CF_ACTIONABLE = 0) and renders '{left} / {right}' with zero hardcoded '/ NA'.
  2. Eliminates remaining hardcoded observed constants in notes & figure labels:
     - Table 6 notes use \\PoolTotalTasks{} instead of literal 58.
     - Table 2 notes use \\OtherReposActChgTotal{} and \\SharedTwoToTwoHistActChg{}
       instead of literal 0 counts.
     - Figure 1a y-axis and Figure 3b y-axis/title read POOL_TOTAL from registry.
     - P4 diagnostic ablation counts (306, 153, 11, 21, 21, 53) exported as macros.
  3. Per-artifact provenance strictly separates:
     - mapped_cell_result_ids (exact cell_source_map IDs for this artifact)
     - auxiliary_label_result_ids + auxiliary_label_uses (denominator / axis-label IDs)
     - validation_only_result_ids (empty [])
     - consumed_result_ids = union of the three.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[2]
if str(PAPER) not in sys.path:
    sys.path.insert(0, str(PAPER))

from paper.figures.plot_style import PALETTE, apply_jss_style, save_publication_figure

REGISTRY_PATH = PAPER / "experiments/registry/result_registry.jsonl"
OUT_DIR = PAPER / "paper/derived/g18_emse_v11"
TABLES_DIR = OUT_DIR / "tables"
FIGS_DIR = OUT_DIR / "figures"
CELL_MAP_PATH = OUT_DIR / "cell_source_map.jsonl"

P = "RQ0_G18_EMSE_V7_"
P9 = "RQ0_G18_EMSE_V9_"
P10 = "RQ0_G18_EMSE_V10_"
O = "RQ1_G18_EMSE_V7_"
O8 = "RQ1_G18_EMSE_V8_"
O10 = "RQ1_G18_EMSE_V10_"
S = "RQ2_G18_EMSE_V7_"
S8 = "RQ2_G18_EMSE_V8_"
S10 = "RQ2_G18_EMSE_V10_"
C = "RQ3_G18_EMSE_V7_"
C8 = "RQ3_G18_EMSE_V8_"
C9 = "RQ3_G18_EMSE_V9_"
C10 = "RQ3_G18_EMSE_V10_"
C11 = "RQ3_G18_EMSE_V11_"
POL = "RQ4_G18_EMSE_V7_"
POL8 = "RQ4_G18_EMSE_V8_"
POL10 = "RQ4_G18_EMSE_V10_"
POL11 = "RQ4_G18_EMSE_V11_"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(PAPER.parent), capture_output=True, text=True, check=False
    ).stdout.strip()


def load_registry_strict(path: Path = REGISTRY_PATH) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        rid = row["result_id"]
        if rid in by_id:
            raise ValueError(f"Duplicate result_id line {lineno}: {rid}")
        by_id[rid] = row
    return by_id


class RegistryReader:
    def __init__(self, reg: dict[str, dict[str, Any]]):
        self.reg = reg
        self.cell_map: list[dict[str, Any]] = []
        self._art = ""
        self._mapped: dict[str, set[str]] = {}
        self._aux: dict[str, dict[str, str]] = {}
        self._val_only: dict[str, set[str]] = {}

    def begin(self, art: str) -> None:
        self._art = art
        self._mapped.setdefault(art, set())
        self._aux.setdefault(art, {})
        self._val_only.setdefault(art, set())

    def _check(self, rid: str) -> dict[str, Any]:
        if rid not in self.reg:
            raise KeyError(f"Missing result_id: {rid}")
        rec = self.reg[rid]
        if not rec["publication"]["usable_in_paper"]:
            raise PermissionError(f"Unpublishable record: {rid}")
        return rec

    def val(self, rid: str) -> Any:
        return self._check(rid)["value"]

    def val_aux(self, rid: str, use: str) -> Any:
        rec = self._check(rid)
        if self._art:
            self._aux[self._art][rid] = use
        return rec["value"]

    def ci(self, rid: str) -> tuple[float | None, float | None]:
        st = self._check(rid)["stats"]
        return st.get("ci_lower"), st.get("ci_upper")

    def stat_n(self, rid: str) -> int:
        return int(self._check(rid)["stats"]["n"])

    def record(
        self,
        *,
        artifact: str,
        logical_row: str,
        logical_col: str,
        component: str,
        result_ids: list[str],
        raw_value: Any,
        formatted_value: str,
        rounding_rule: str,
        source_fields: list[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        for rid in result_ids:
            self._check(rid)
            self._mapped.setdefault(artifact, set()).add(rid)
        entry: dict[str, Any] = {
            "key": f"{artifact}::{logical_row}::{logical_col}::{component}",
            "artifact": artifact,
            "logical_row": logical_row,
            "logical_col": logical_col,
            "component": component,
            "result_ids": list(result_ids),
            "source_fields": list(source_fields) if source_fields else ["value"] * len(result_ids),
            "raw_value": raw_value,
            "formatted_value": formatted_value,
            "rounding_rule": rounding_rule,
        }
        if extra:
            entry.update(extra)
        self.cell_map.append(entry)

    def mapped_ids(self, art: str) -> list[str]:
        return sorted(self._mapped.get(art, set()))

    def aux_uses(self, art: str) -> dict[str, str]:
        m = self._mapped.get(art, set())
        return {k: v for k, v in sorted(self._aux.get(art, {}).items()) if k not in m}

    def val_only_ids(self, art: str) -> list[str]:
        m = self._mapped.get(art, set())
        a = set(self._aux.get(art, {}))
        return sorted(self._val_only.get(art, set()) - m - a)


def _fmt_int(v: Any) -> str: return str(int(v))
def _fmt_comma(v: Any) -> str: return f"{int(v):,}"
def _fmt_signed(v: Any, d: int = 4) -> str: return "NA" if v is None else f"{float(v):+.{d}f}"
def _fmt_float(v: Any, d: int = 3) -> str: return "NA" if v is None else f"{float(v):.{d}f}"
def _fmt_pct(v: Any, d: int = 1) -> str: return "NA" if v is None else f"{float(v) * 100:.{d}f}\\%"
def _fmt_bs(lo: Any, hi: Any, d: int = 4) -> str: return "NA" if (lo is None or hi is None) else f"[{float(lo):+.{d}f}, {float(hi):+.{d}f}]"
def _fmt_bl(lo: Any, hi: Any, d: int = 3) -> str: return "NA" if (lo is None or hi is None) else f"[{float(lo):.{d}f}, {float(hi):.{d}f}]"


def _write_prov(artifact: Path, mapped_rids: list[str], aux_uses: dict[str, str], val_only_rids: list[str], extra_outputs: list[Path] | None = None) -> None:
    prov_path = artifact.with_name(artifact.stem + "_provenance.json")
    aux_rids = sorted(aux_uses.keys())
    consumed = sorted(set(mapped_rids) | set(aux_rids) | set(val_only_rids))
    prov: dict[str, Any] = {
        "schema_version": "2.0",
        "artifact": str(artifact.relative_to(PAPER)),
        "artifact_sha256": _sha(artifact),
        "generated_at": _utc_now(),
        "generator": "mypaper/experiments/scripts/export_g18_emse_v11_artifacts.py",
        "generator_sha256": _sha(Path(__file__).resolve()),
        "git_head": _git_head(),
        "python_version": platform.python_version(),
        "inputs": [{"path": str(REGISTRY_PATH.relative_to(PAPER)), "sha256": _sha(REGISTRY_PATH)}],
        "mapped_cell_result_ids": sorted(set(mapped_rids)),
        "auxiliary_label_result_ids": aux_rids,
        "auxiliary_label_uses": aux_uses,
        "validation_only_result_ids": sorted(set(val_only_rids)),
        "consumed_result_ids": consumed,
    }
    if extra_outputs:
        prov["companion_outputs"] = [{"path": str(p.relative_to(PAPER)), "sha256": _sha(p)} for p in extra_outputs]
    prov_path.write_text(json.dumps(prov, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    rr = RegistryReader(load_registry_strict())

    # 1. Macros
    m_art = "g18_v11_macros.tex"
    rr.begin(m_art)
    mlines: list[str] = []

    def add_m(name: str, rid: str, fmt_fn, rule: str, field: str = "value") -> None:
        raw = rr.stat_n(rid) if field == "stats.n" else rr.val(rid)
        fv = fmt_fn(raw)
        mlines.append(f"\\newcommand{{\\{name}}}{{{fv}}}")
        rr.record(artifact=m_art, logical_row=name, logical_col="macro_value", component="stats.n" if field == "stats.n" else "value", result_ids=[rid], source_fields=[field], raw_value=raw, formatted_value=fv, rounding_rule=rule)

    def add_mi(name: str, rids: list[str], sfields: list[str], lo: float, hi: float, fmt_fn, rule: str) -> None:
        fv = fmt_fn(lo, hi)
        mlines.append(f"\\newcommand{{\\{name}}}{{{fv}}}")
        rr.record(artifact=m_art, logical_row=name, logical_col="macro_value", component="interval", result_ids=rids, source_fields=sfields, raw_value=[lo, hi], formatted_value=fv, rounding_rule=rule)

    add_m("PoolTotalTasks", f"{P}POOL_TOTAL", _fmt_int, "exact_int")
    add_m("PoolDjangoTasks", f"{P}POOL_DJANGO", _fmt_int, "exact_int")
    add_m("PoolRepoSympy", f"{P}POOL_REPO_SYMPY", _fmt_int, "exact_int")
    add_m("PoolRepoAstropy", f"{P}POOL_REPO_ASTROPY", _fmt_int, "exact_int")
    add_m("PoolRepoRequests", f"{P}POOL_REPO_REQUESTS", _fmt_int, "exact_int")
    add_m("PoolRepoXarray", f"{P}POOL_REPO_XARRAY", _fmt_int, "exact_int")
    add_m("PoolRepoSklearn", f"{P}POOL_REPO_SKLEARN", _fmt_int, "exact_int")
    add_m("PoolDeff", f"{P}POOL_DEFF", lambda v: _fmt_float(v, 3), "float_3")
    add_m("PoolEffectiveN", f"{P}POOL_EFFECTIVE_N", lambda v: _fmt_float(v, 2), "float_2")
    add_m("PoolBTwoExcluded", f"{P}B2_EXCLUDED", _fmt_int, "exact_int")
    add_m("PoolBTwoRemaining", f"{P}B2_REMAINING", _fmt_int, "exact_int")
    add_m("PoolBTwoEnrollable", f"{P}B2_ENROLLABLE", _fmt_int, "exact_int")
    add_m("TotalArchivedSessions", f"{P}TOTAL_SESSIONS", _fmt_comma, "int_comma")

    # Observed table-note / figure-label & diagnostic ablation macros
    add_m("OraclePhaseLogs", f"{O10}ORACLE_PHASE_LOGS", _fmt_int, "exact_int")
    add_m("PlannedPairsPerModel", f"{P10}PLANNED_PAIRS_PER_MODEL", _fmt_int, "exact_int")
    add_m("CacheTotalEntries", f"{C10}CACHE_TOTAL_ENTRIES", _fmt_int, "exact_int")
    add_m("QwenDriftCombos", f"{S10}QWEN4_DRIFT_COMPLETE_COMBOS", _fmt_int, "exact_int")
    add_m("DsDriftCombos", f"{S10}DSFLASH_DRIFT_COMPLETE_COMBOS", _fmt_int, "exact_int")
    add_m("QwenZeroValidTasks", f"{S10}QWEN4_ZERO_VALID_TASKS", _fmt_int, "exact_int")
    add_m("OtherReposActChgTotal", f"{C11}OTHER_REPOS_ACT_CHG_TOTAL", _fmt_int, "exact_int")
    add_m("SharedTwoToTwoHistActChg", f"{C11}2TO2_HIST_ACT_CHG_TOTAL", _fmt_int, "exact_int")
    add_m("PFourTotalModelModeRows", f"{POL11}P4_TOTAL_MODEL_MODE_ROWS", _fmt_int, "exact_int")
    add_m("PFourDsModelModeRows", f"{POL11}P4_DSFLASH_MODE_ROWS", _fmt_int, "exact_int")
    add_m("PFourAblDsConfChg", f"{POL11}P4_ABL_DSFLASH_CONF_CHG", _fmt_int, "exact_int")
    add_m("PFourAblDsPessChg", f"{POL11}P4_ABL_DSFLASH_PESS_CHG", _fmt_int, "exact_int")
    add_m("PFourAblDsOptChg", f"{POL11}P4_ABL_DSFLASH_OPT_CHG", _fmt_int, "exact_int")
    add_m("PFourAblTotalChg", f"{POL11}P4_ABL_TOTAL_CHG", _fmt_int, "exact_int")

    # Screening funnel 96 -> 62 -> 59 -> 58
    add_m("FunnelAttempted", f"{P9}FUNNEL_ATTEMPTED", _fmt_int, "exact_int")
    add_m("FunnelApplyFailed", f"{P9}FUNNEL_APPLY_FAILED", _fmt_int, "exact_int")
    add_m("FunnelApplicableOk", f"{P9}FUNNEL_APPLICABLE_OK", _fmt_int, "exact_int")
    add_m("FunnelEmptyCatalog", f"{P9}FUNNEL_EMPTY_CATALOG", _fmt_int, "exact_int")
    add_m("FunnelAfterEmpty", f"{P9}FUNNEL_AFTER_EMPTY", _fmt_int, "exact_int")
    add_m("FunnelLtTwoChecks", f"{P9}FUNNEL_LT2_CHECKS", _fmt_int, "exact_int")
    add_m("FunnelEnrolled", f"{P9}FUNNEL_ENROLLED", _fmt_int, "exact_int")

    add_m("ChangedTasksUnion", f"{C9}CHANGED_TASKS_UNION", _fmt_int, "exact_int")
    add_m("ChangedTasksInter", f"{C9}CHANGED_TASKS_INTER", _fmt_int, "exact_int")
    add_m("TotalActChanges", f"{C9}TOTAL_ACT_CHANGES", _fmt_int, "exact_int")
    add_m("QwenStartDefConf", f"{C9}QWEN4_START_DEF_CONF", _fmt_int, "exact_int")
    add_m("QwenStopDefConf", f"{C9}QWEN4_STOP_DEF_CONF", _fmt_int, "exact_int")
    add_m("DsStartDefTotal", f"{C9}DSFLASH_START_DEF_TOTAL", _fmt_int, "exact_int")
    add_m("DsStartPassConf", f"{C9}DSFLASH_START_PASS_CONF", _fmt_int, "exact_int")
    add_m("DsStopDefTotal", f"{C9}DSFLASH_STOP_DEF_TOTAL", _fmt_int, "exact_int")

    for tag, pre in [("QWEN4", "Qwen"), ("DSFLASH", "Ds"), ("SHARED", "Shared")]:
        add_m(f"{pre}TwoToTwoKeys", f"{C9}2TO2_{tag}_KEYS", _fmt_int, "exact_int")
        add_m(f"{pre}TwoToTwoEnums", f"{C9}2TO2_{tag}_ENUMS", _fmt_int, "exact_int")
        add_m(f"{pre}TwoToTwoMaxK", f"{C9}2TO2_{tag}_MAX_K", _fmt_int, "exact_int")
        add_m(f"{pre}TwoToTwoTarget", f"{C9}2TO2_{tag}_TARGET", _fmt_int, "exact_int")
        add_m(f"{pre}TwoToTwoPointwise", f"{C9}2TO2_{tag}_POINTWISE", _fmt_int, "exact_int")
        add_m(f"{pre}TwoToTwoSimulMax", f"{C9}2TO2_{tag}_SIMUL_MAX", _fmt_int, "exact_int")
    add_m("ExDThirteenStates", f"{C9}EX_13401_STATES", _fmt_int, "exact_int")
    add_m("ExDThirteenSimul", f"{C9}EX_13401_SIMUL", _fmt_int, "exact_int")
    add_m("ExRTwentyThreeStates", f"{C9}EX_2317_STATES", _fmt_int, "exact_int")

    add_m("VEightUniqueIds", f"{P9}LINEAGE_V8_UNIQUE_IDS", _fmt_int, "exact_int")
    add_m("VEightDirectPZero", f"{P9}LINEAGE_V8_DIRECT_P0", _fmt_int, "exact_int")
    add_m("VEightAnchorOnly", f"{P9}LINEAGE_V8_ANCHOR_ONLY", _fmt_int, "exact_int")

    add_m("PZeroTrainTotal", f"{P}P0_TRAIN_TOTAL", _fmt_int, "exact_int")
    add_m("PZeroTrainValid", f"{P}P0_TRAIN_VALID", _fmt_int, "exact_int")
    add_m("PZeroDevTotal", f"{P}P0_DEV_TOTAL", _fmt_int, "exact_int")
    add_m("PZeroDevValid", f"{P}P0_DEV_VALID", _fmt_int, "exact_int")
    add_m("PZeroFinalTotal", f"{P}P0_FINAL_TOTAL", _fmt_int, "exact_int")
    add_m("PZeroFinalValid", f"{P}P0_FINAL_VALID", _fmt_int, "exact_int")
    add_m("PZeroValidTotal", f"{P}P0_POOLED_VALID", _fmt_int, "exact_int")
    add_m("PZeroUndetTotal", f"{P}P0_POOLED_UNDETERMINED", _fmt_int, "exact_int")
    add_m("PZeroInfraInvTotal", f"{P}P0_POOLED_INFRA_INVALID", _fmt_int, "exact_int")
    add_m("PZeroDenomTotal", f"{P}P0_POOLED_INFRA_VALID_RATE", _fmt_int, "exact_int", field="stats.n")
    add_m("PZeroInfraValidPct", f"{P}P0_POOLED_INFRA_VALID_RATE", _fmt_pct, "pct_1")
    add_m("PZeroFullCovPct", f"{P}P0_POOLED_FULL_COVERAGE_RATE", _fmt_pct, "pct_1")

    for p0s, ptag in [("VALID", "Valid"), ("UNDETERMINED", "Undet"), ("INFRA_INVALID", "Inv")]:
        for ost, otag in [("PASS", "Pass"), ("DEF", "Def"), ("UNK", "Unk")]:
            add_m(f"Xtab{ptag}{otag}", f"{O8}XTAB_{p0s}_{ost}", _fmt_int, "exact_int")

    for st, tag in [("V1", "VOne"), ("V2", "VTwo"), ("V3", "VThree"), ("V4", "VFour"), ("V4_NOE2P", "VFourNoEToP")]:
        add_m(f"Oracle{tag}Pass", f"{O}ORACLE_{st}_PASS", _fmt_int, "exact_int")
        add_m(f"Oracle{tag}Def", f"{O}ORACLE_{st}_DEF", _fmt_int, "exact_int")
        add_m(f"Oracle{tag}Unk", f"{O}ORACLE_{st}_UNK", _fmt_int, "exact_int")
        add_m(f"Oracle{tag}Adj", f"{O}ORACLE_{st}_ADJ", _fmt_int, "exact_int")
    add_m("OracleVFourAdjPct", f"{O}ORACLE_V4_ADJ_RATE", _fmt_pct, "pct_1")
    add_m("OracleVFourPassPct", f"{O}ORACLE_V4_PASS_RATE_ADJ", _fmt_pct, "pct_1")
    add_m("DocResolvedTasks", f"{O}DOC_RESOLVED_TASKS", _fmt_int, "exact_int")
    add_m("DocResolvedOcc", f"{O}DOC_RESOLVED_OCC", _fmt_int, "exact_int")
    add_m("DocAmbigOcc", f"{O}DOC_AMBIG_OCC", _fmt_int, "exact_int")
    add_m("DocAmbigUnique", f"{O}DOC_AMBIG_UNIQUE", _fmt_int, "exact_int")
    add_m("ReqsSeventeenNTests", f"{O8}REQS_1766_NTESTS", _fmt_int, "exact_int")
    add_m("ReqsTwentyThreeNTests", f"{O8}REQS_2317_NTESTS", _fmt_int, "exact_int")
    add_m("ProtoDsMaxTokMismatch", f"{O}PROTO_DS_MAXTOK_MISMATCH", _fmt_int, "exact_int")
    add_m("ProtoDsSessionCount", f"{O}PROTO_DS_SESSIONS", _fmt_int, "exact_int")
    add_m("WireProbeVerifiedCount", f"{O}WIRE_PROBE_VERIFIED", _fmt_int, "exact_int")
    add_m("WireProbeTotalCount", f"{O}WIRE_PROBE_TOTAL", _fmt_int, "exact_int")
    add_m("CacheDirectMatch", f"{S8}CACHE_DIRECT_MATCH", _fmt_int, "exact_int")
    add_m("CacheUnconfirmed", f"{S8}CACHE_UNCONFIRMED", _fmt_int, "exact_int")
    add_m("CacheAffectedSessions", f"{S8}CACHE_AFFECTED_SESSIONS", _fmt_comma, "int_comma")
    add_m("ExQFlipTask", f"{S8}EX_Q13512_FLIP_TASK", _fmt_signed, "signed_4")
    add_m("ExDFlipTask", f"{S8}EX_D13568_FLIP_TASK", _fmt_signed, "signed_4")

    for mk, pre in [("QWEN4", "Qwen"), ("DSFLASH", "Ds")]:
        add_m(f"{pre}PrimaryTaskLoss", f"{S}{mk}_PRIMARY_TASK_DELTA_LOSS", _fmt_signed, "signed_4")
        add_m(f"{pre}PrimaryPairLoss", f"{S}{mk}_PRIMARY_PAIR_DELTA_LOSS", _fmt_signed, "signed_4")
        add_m(f"{pre}PrimaryTaskOpt", f"{S}{mk}_PRIMARY_TASK_OPT", _fmt_signed, "signed_4")
        add_m(f"{pre}PrimaryPairOpt", f"{S}{mk}_PRIMARY_PAIR_OPT", _fmt_signed, "signed_4")
        add_m(f"{pre}PrimaryPRaw", f"{S}{mk}_PRIMARY_P_EXACT", lambda v: _fmt_float(v, 3), "float_3")
        add_m(f"{pre}PrimaryPHolm", f"{S}{mk}_PRIMARY_P_HOLM", lambda v: _fmt_float(v, 3), "float_3")
        lo, hi = rr.ci(f"{S}{mk}_PRIMARY_TASK_DELTA_LOSS")
        add_mi(f"{pre}PrimaryPiTask", [f"{S}{mk}_PRIMARY_TASK_DELTA_LOSS", f"{S}{mk}_PRIMARY_TASK_DELTA_LOSS"], ["ci_lower", "ci_upper"], float(lo), float(hi), _fmt_bs, "bounds_signed_4")
        ml, mh = float(rr.val(f"{S}{mk}_PRIMARY_MANSKI_LO")), float(rr.val(f"{S}{mk}_PRIMARY_MANSKI_HI"))
        add_mi(f"{pre}PrimaryManski", [f"{S}{mk}_PRIMARY_MANSKI_LO", f"{S}{mk}_PRIMARY_MANSKI_HI"], ["value", "value"], ml, mh, _fmt_bs, "bounds_signed_4")
        dpl, dph = float(rr.val(f"{S8}{mk}_DP_TASK_LO")), float(rr.val(f"{S8}{mk}_DP_TASK_HI"))
        add_mi(f"{pre}PrimaryDpTask", [f"{S8}{mk}_DP_TASK_LO", f"{S8}{mk}_DP_TASK_HI"], ["value", "value"], dpl, dph, _fmt_bs, "bounds_signed_4")
        add_m(f"{pre}ExposedPairs", f"{S8}{mk}_PRIM_EXPOSED_PAIRS", _fmt_int, "exact_int")
        add_m(f"{pre}UnexposedPairs", f"{S8}{mk}_PRIM_UNEXPOSED_PAIRS", _fmt_int, "exact_int")
        add_m(f"{pre}UnexposedTasks", f"{S8}{mk}_PRIM_UNEXPOSED_TASKS", _fmt_int, "exact_int")
        add_m(f"{pre}ActChgTotal", f"{S8}{mk}_PRIM_ACT_CHG_TOTAL", _fmt_int, "exact_int")
        add_m(f"{pre}ActChgExposed", f"{S8}{mk}_PRIM_ACT_CHG_EXPOSED", _fmt_int, "exact_int")
        add_m(f"{pre}MinFlipKeys", f"{S8}{mk}_DP_MIN_KEYS_TASK_FLIP", _fmt_int, "exact_int")
        add_m(f"{pre}DjangoValidPairs", f"{C9}{mk}_DJANGO_VALID_PAIRS", _fmt_int, "exact_int")
        add_m(f"{pre}DjangoActChg", f"{C9}{mk}_DJANGO_ACT_CHG", _fmt_int, "exact_int")
        add_m(f"{pre}DjangoChgTasks", f"{C9}{mk}_DJANGO_CHG_TASKS", _fmt_int, "exact_int")
        add_m(f"{pre}OtherValidPairs", f"{C9}{mk}_OTHER_VALID_PAIRS", _fmt_int, "exact_int")
        add_m(f"{pre}OtherActChg", f"{C9}{mk}_OTHER_ACT_CHG", _fmt_int, "exact_int")
        add_m(f"{pre}PrimaryDriftPct", f"{S}{mk}_DRIFT_PAIR_RATE", _fmt_pct, "pct_1")
        add_m(f"{pre}CrossArmEvents", f"{S}{mk}_DRIFT_CROSS_EVENTS", _fmt_int, "exact_int")
        add_m(f"{pre}WithinArmEvents", f"{S}{mk}_DRIFT_WITHIN_EVENTS", _fmt_int, "exact_int")
        add_m(f"{pre}DriftDenom", f"{S}{mk}_DRIFT_EVENT_DENOM", _fmt_int, "exact_int")
        add_m(f"{pre}DriftBlockTasks", f"{S}{mk}_DRIFT_BLOCK_TASKS", _fmt_int, "exact_int")
        add_m(f"{pre}DriftExcessDiff", f"{S}{mk}_DRIFT_EXCESS_DIFF", _fmt_signed, "signed_4")
        add_m(f"{pre}ValidTasks", f"{S}{mk}_PRIMARY_NT", _fmt_int, "exact_int")
        add_m(f"{pre}ValidPairs", f"{S}{mk}_PRIMARY_NP", _fmt_int, "exact_int")
        add_m(f"{pre}CfHarmfulPess", f"{C}{mk}_CF_HARMFUL_PESS", _fmt_int, "exact_int")
        add_m(f"{pre}CfHarmfulOpt", f"{C}{mk}_CF_HARMFUL_OPT", _fmt_int, "exact_int")
        add_m(f"{pre}CfActionable", f"{C}{mk}_CF_ACTIONABLE", _fmt_int, "exact_int")
        add_m(f"{pre}CfRestoreRate", f"{C}{mk}_SINGLE_SLOT_RESTORE_RATE", lambda v: "NA" if v is None else _fmt_pct(v), "na_if_null_else_pct_1")
        add_m(f"{pre}ExplicitDeferCountC", f"{POL}{mk}_C_FULL_INJECT_EXP_DEFER", _fmt_int, "exact_int")
        add_m(f"{pre}FallbackCountC", f"{POL}{mk}_C_FULL_INJECT_FALLBACK", _fmt_int, "exact_int")

    add_m("DsCvsAOppCombos", f"{S}DSFLASH_CVSA_OPP_SIGN_COMBOS", _fmt_int, "exact_int")
    add_m("DsCvsATotalCombos", f"{S}DSFLASH_CVSA_SENS_UNK_COMBOS", _fmt_int, "exact_int")
    add_m("DsPrimOppCombos", f"{S}DSFLASH_PRIMARY_OPP_SIGN_COMBOS", _fmt_int, "exact_int")
    add_m("DsPrimTotalCombos", f"{S}DSFLASH_PRIMARY_SENS_UNK_COMBOS", _fmt_int, "exact_int")
    add_m("DsPrimPMc", f"{S}DSFLASH_PRIMARY_P_MC", lambda v: _fmt_float(v, 3), "float_3")
    add_m("DsRepDistZero", f"{S}DSFLASH_REP_DIST_0", _fmt_int, "exact_int")
    add_m("DsRepDistOne", f"{S}DSFLASH_REP_DIST_1", _fmt_int, "exact_int")
    add_m("DsRepDistTwo", f"{S}DSFLASH_REP_DIST_2", _fmt_int, "exact_int")
    add_m("DsRepDistThree", f"{S}DSFLASH_REP_DIST_3", _fmt_int, "exact_int")
    add_m("DsNoValidPairTasks", f"{S}DSFLASH_ZERO_VALID_TASKS", _fmt_int, "exact_int")
    add_m("DsPartialPairTasks", f"{S}DSFLASH_PARTIAL_PAIR_TASKS", _fmt_int, "exact_int")
    add_m("DsAnyTruncPairTasks", f"{S}DSFLASH_ANY_TRUNC_TASKS", _fmt_int, "exact_int")
    add_m("DsFiveArmTruncated", f"{S}DSFLASH_5ARM_TRUNCATED", _fmt_int, "exact_int")
    add_m("AlwaysDeferLoss", f"{POL}QWEN4_ALWAYS_DEFER_LOSS_PESS", lambda v: _fmt_float(v, 3), "float_3")
    add_m("PFourConfN", f"{POL}QWEN4_P4_CONF_N", _fmt_int, "exact_int")
    add_m("QwenPFOptAllMax", f"{POL}QWEN4_P4_OPT_MAX_PPASS", lambda v: _fmt_float(v, 3), "float_3")
    add_m("QwenPFOptPopMax", f"{POL8}QWEN4_P4_OPT_POP_MAX_PPASS", lambda v: _fmt_float(v, 3), "float_3")

    mpath = OUT_DIR / m_art
    mpath.write_text("\n".join(mlines) + "\n", encoding="utf-8")
    _write_prov(mpath, rr.mapped_ids(m_art), rr.aux_uses(m_art), rr.val_only_ids(m_art))

    # --- Table 1: Oracle progression (Adjudicated column tracks BOTH numerator & POOL_TOTAL!) ---
    t1 = "tables/tab1_oracle_progression.tex"
    rr.begin(t1)
    rows1 = []
    for st, slabel, desc in [
        ("V1", "Legacy summary (no patch load)", "Prior 3-state summary without official \\texttt{test\\_patch}"),
        ("V2", "Dual-stage container run (v2)", "Official \\texttt{test\\_patch} + baseline control"),
        ("V3", "Django-fixed container run (v3)", "Py3.11+ IDs + AST docstrings + F2P err$\\to$pass"),
        ("V4", "Conservative replay rule (v4)", "Offline replay: broken-P2P restricted to PASS$\\to$FAIL"),
    ]:
        p = int(rr.val(f"{O}ORACLE_{st}_PASS")); d = int(rr.val(f"{O}ORACLE_{st}_DEF"))
        u = int(rr.val(f"{O}ORACLE_{st}_UNK")); adj = int(rr.val(f"{O}ORACLE_{st}_ADJ")); nt = int(rr.val(f"{P}POOL_TOTAL"))
        rows1.append(f"{slabel} & {p} & {d} & {u} & {adj}/{nt} & {desc} \\\\")
        for col, rid, val in [("Pass", f"{O}ORACLE_{st}_PASS", p), ("Defective", f"{O}ORACLE_{st}_DEF", d), ("Unknown", f"{O}ORACLE_{st}_UNK", u)]:
            rr.record(artifact=t1, logical_row=st, logical_col=col, component="value", result_ids=[rid], raw_value=val, formatted_value=str(val), rounding_rule="exact_int")
        rr.record(artifact=t1, logical_row=st, logical_col="Adjudicated", component="ratio_text", result_ids=[f"{O}ORACLE_{st}_ADJ", f"{P}POOL_TOTAL"], raw_value=[adj, nt], formatted_value=f"{adj}/{nt}", rounding_rule="ratio_slash")
    tab1 = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Four-stage analysis progression of ground-truth isolation oracle attribution across all \\PoolTotalTasks{} reused-pool instances (v2--v3 execute dual-stage containers; v4 is an offline rule replay over identical v3 logs).}\n"
        "\\label{tab:oracle_progression}\n\\small\n\\resizebox{\\linewidth}{!}{%\n"
        "\\begin{tabular}{lrrrrl}\n\\toprule\n"
        "Analysis Stage & Pass & Defective & Unknown & Adjudicated & Key Harness / Rule Change \\\\\n\\midrule\n"
        + "\n".join(rows1) + "\n\\bottomrule\n\\end{tabular}}\n"
        "\\par\\vspace{2pt}\\raggedright\\footnotesize Notes: All \\OraclePhaseLogs{} archived phase logs verify SHA-256. Under v4 replay, only \\texttt{psf\\_\\_requests-1766} flips to unknown (\\ReqsSeventeenNTests{} persistent offline DNS failures); disabling baseline F2P error$\\to$pass leaves \\OracleVFourNoEToPAdj{}/\\PoolTotalTasks{} adjudicated. Active formal P0 eligibility is \\PZeroValidTotal{}/\\PoolTotalTasks{} (\\PZeroFullCovPct{} full pool; \\PZeroValidTotal{}/\\PZeroDenomTotal{} = \\PZeroInfraValidPct{} determinable). Django AST docstring resolution resolved \\DocResolvedOcc{} occurrences across \\DocResolvedTasks{} tasks while refusing \\DocAmbigOcc{} ambiguous occurrences (\\DocAmbigUnique{} unique strings).\n"
        "\\end{table}\n"
    )
    (OUT_DIR / t1).write_text(tab1, encoding="utf-8")
    _write_prov(OUT_DIR / t1, rr.mapped_ids(t1), rr.aux_uses(t1), rr.val_only_ids(t1))

    # --- Table 2: Selection-to-action transitions (ZERO literal 0 counts in note!) ---
    t2 = "tables/tab2_selection_action_transitions.tex"
    rr.begin(t2)
    rows2 = []
    strata_labels = [
        ("ONE_EMPTY_0_TO_2", "0$\\to$2 (start checking)"),
        ("ONE_EMPTY_2_TO_0", "2$\\to$0 (stop checking)"),
        ("SAME_COUNT_DIFF_SET_2_TO_2", "2$\\to$2 (diff set, eq.\\ budget)"),
        ("DIFF_COUNT_1_TO_2", "1$\\to$2 (add check)"),
        ("DIFF_COUNT_2_TO_1", "2$\\to$1 (drop check)"),
        ("BOTH_EMPTY", "0$\\to$0 (both empty)"),
        ("SAME_SET_ORDER_DIFF", "Same set (order diff)"),
        ("SAME_SET_IDENTICAL", "Same set (identical)"),
        ("ANY_INVALID", "Invalid / truncated"),
    ]
    for mk, mlabel in [("QWEN4", "Qwen4-Local"), ("DSFLASH", "DeepSeek-Flash")]:
        for sk, slabel in strata_labels:
            rid_p = f"{C8}{mk}_STRAT_{sk}_PAIRS"
            if rid_p not in rr.reg:
                continue
            np_ = int(rr.val(rid_p)); nt_ = int(rr.val(f"{C8}{mk}_STRAT_{sk}_TASKS"))
            at_ = float(rr.val(f"{C8}{mk}_STRAT_{sk}_ADD_TASK_DL")); ap_ = float(rr.val(f"{C8}{mk}_STRAT_{sk}_ADD_PAIR_DL"))
            if sk == "ANY_INVALID":
                ac_disp = "NA (incomp.)"
            else:
                ac_ = int(rr.val(f"{C8}{mk}_STRAT_{sk}_ACTCHG"))
                ac_disp = str(ac_)
            rows2.append(f"{mlabel} & {slabel} & {np_} & {nt_} & {ac_disp} & {_fmt_signed(at_, 4)} & {_fmt_signed(ap_, 4)} \\\\")
            rk = f"{mk}_{sk}"
            rr.record(artifact=t2, logical_row=rk, logical_col="Pairs", component="value", result_ids=[rid_p], raw_value=np_, formatted_value=str(np_), rounding_rule="exact_int")
            rr.record(artifact=t2, logical_row=rk, logical_col="Tasks", component="value", result_ids=[f"{C8}{mk}_STRAT_{sk}_TASKS"], raw_value=nt_, formatted_value=str(nt_), rounding_rule="exact_int")
            if sk != "ANY_INVALID":
                rr.record(artifact=t2, logical_row=rk, logical_col="Act_Changes", component="value", result_ids=[f"{C8}{mk}_STRAT_{sk}_ACTCHG"], raw_value=ac_, formatted_value=str(ac_), rounding_rule="exact_int")
            rr.record(artifact=t2, logical_row=rk, logical_col="Add_Task_dL", component="value", result_ids=[f"{C8}{mk}_STRAT_{sk}_ADD_TASK_DL"], raw_value=at_, formatted_value=_fmt_signed(at_, 4), rounding_rule="signed_4")
            rr.record(artifact=t2, logical_row=rk, logical_col="Add_Pair_dL", component="value", result_ids=[f"{C8}{mk}_STRAT_{sk}_ADD_PAIR_DL"], raw_value=ap_, formatted_value=_fmt_signed(ap_, 4), rounding_rule="signed_4")
    tab2 = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Mutually exclusive selection-to-action transition strata ($C_{\\text{neutral}} \\to C_{\\text{full}}$, \\PlannedPairsPerModel{} planned pairs per model). Additive $\\Delta L$ contributions (\\texttt{unknown\\_as\\_defective}, historical cache) sum exactly to Table~\\ref{tab:estimands_bounds} on unrounded values.}\n"
        "\\label{tab:selection_transitions}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\resizebox{\\linewidth}{!}{%\n"
        "\\begin{tabular}{llrrrrr}\n\\toprule\n"
        "Model & Selection Transition Stratum & Pairs & Unique Tasks & Action Changes & Additive Task $\\Delta L$ & Additive Pair $\\Delta L$ \\\\\n"
        "\\midrule\n" + "\n".join(rows2) + "\n\\bottomrule\n\\end{tabular}}\n"
        "\\par\\vspace{2pt}\\raggedright\\footnotesize Notes: Truncated/invalid pairs are marked \\texttt{NA (incomp.)} and contribute zero to the valid-pair estimand by definition. All \\TotalActChanges{} observed action changes (\\QwenActChgTotal{} Qwen4 + \\DsActChgTotal{} DeepSeek) occur between empty check sets and two checks (\\texttt{0$\\to$2} or \\texttt{2$\\to$0}) across \\ChangedTasksUnion{} unique Django tasks (\\ChangedTasksInter{} overlap; \\OtherReposActChgTotal{} changes in \\QwenOtherValidPairs{} + \\DsOtherValidPairs{} non-Django valid pairs). In the historical cache, all \\SharedTwoToTwoTarget{} equal-budget \\texttt{2$\\to$2} diff-set pairs (\\QwenTwoToTwoTarget{} Qwen4 + \\DsTwoToTwoTarget{} DeepSeek) show \\SharedTwoToTwoHistActChg{} action changes; pointwise per-pair flips reach \\SharedTwoToTwoPointwise{}/\\SharedTwoToTwoTarget{}, whereas one shared assignment per task across both models reaches at most \\SharedTwoToTwoSimulMax{}/\\SharedTwoToTwoTarget{}.\n"
        "\\end{table}\n"
    )
    (OUT_DIR / t2).write_text(tab2, encoding="utf-8")
    _write_prov(OUT_DIR / t2, rr.mapped_ids(t2), rr.aux_uses(t2), rr.val_only_ids(t2))

    # --- Table 3: Estimands & truth bounds ---
    t3 = "tables/tab3_task_level_rct_and_bounds.tex"
    rr.begin(t3)
    rows3 = []
    for mk, mlabel in [("QWEN4", "Qwen4-Local"), ("DSFLASH", "DeepSeek-Flash")]:
        for ctag, clabel, is_prim in [
            ("PRIMARY", "$C_{\\text{full}}$ vs.\\ $C_{\\text{neutral}}$", True),
            ("CVSA", "$C_{\\text{full}}$ vs.\\ $A_{\\text{no\\_skill}}$", False),
        ]:
            nt = int(rr.val(f"{S}{mk}_{ctag}_NT")); np_ = int(rr.val(f"{S}{mk}_{ctag}_NP"))
            dt = float(rr.val(f"{S}{mk}_{ctag}_TASK_DELTA_LOSS")); dp = float(rr.val(f"{S}{mk}_{ctag}_PAIR_DELTA_LOSS"))
            tl, th = rr.ci(f"{S}{mk}_{ctag}_TASK_DELTA_LOSS")
            ml = float(rr.val(f"{S}{mk}_{ctag}_MANSKI_LO")); mh = float(rr.val(f"{S}{mk}_{ctag}_MANSKI_HI"))
            pr = float(rr.val(f"{S}{mk}_{ctag}_P_EXACT"))
            ph_s = _fmt_float(rr.val(f"{S}{mk}_PRIMARY_P_HOLM"), 3) if is_prim else "---"
            rows3.append(f"{mlabel} & {clabel} & {nt}/{np_} & {_fmt_signed(dt)} & {_fmt_signed(dp)} & {_fmt_float(pr, 3)} & {ph_s} & {_fmt_bs(tl, th)} & {_fmt_bs(ml, mh)} \\\\")
            rk = f"{mk}_{ctag}"
            rr.record(artifact=t3, logical_row=rk, logical_col="Nt_Np", component="pair", result_ids=[f"{S}{mk}_{ctag}_NT", f"{S}{mk}_{ctag}_NP"], raw_value=[nt, np_], formatted_value=f"{nt}/{np_}", rounding_rule="pair_slash")
            rr.record(artifact=t3, logical_row=rk, logical_col="Task_dL", component="value", result_ids=[f"{S}{mk}_{ctag}_TASK_DELTA_LOSS"], raw_value=dt, formatted_value=_fmt_signed(dt), rounding_rule="signed_4")
            rr.record(artifact=t3, logical_row=rk, logical_col="Pair_dL", component="value", result_ids=[f"{S}{mk}_{ctag}_PAIR_DELTA_LOSS"], raw_value=dp, formatted_value=_fmt_signed(dp), rounding_rule="signed_4")
            rr.record(artifact=t3, logical_row=rk, logical_col="p_raw", component="value", result_ids=[f"{S}{mk}_{ctag}_P_EXACT"], raw_value=pr, formatted_value=_fmt_float(pr, 3), rounding_rule="float_3")
            if is_prim:
                phv = float(rr.val(f"{S}{mk}_PRIMARY_P_HOLM"))
                rr.record(artifact=t3, logical_row=rk, logical_col="p_holm", component="value", result_ids=[f"{S}{mk}_PRIMARY_P_HOLM"], raw_value=phv, formatted_value=ph_s, rounding_rule="float_3")
            rr.record(artifact=t3, logical_row=rk, logical_col="Tight_Bounds", component="interval", result_ids=[f"{S}{mk}_{ctag}_TASK_DELTA_LOSS", f"{S}{mk}_{ctag}_TASK_DELTA_LOSS"], source_fields=["ci_lower", "ci_upper"], raw_value=[float(tl), float(th)], formatted_value=_fmt_bs(tl, th), rounding_rule="bounds_signed_4")
            rr.record(artifact=t3, logical_row=rk, logical_col="Manski_Bounds", component="interval", result_ids=[f"{S}{mk}_{ctag}_MANSKI_LO", f"{S}{mk}_{ctag}_MANSKI_HI"], source_fields=["value", "value"], raw_value=[ml, mh], formatted_value=_fmt_bs(ml, mh), rounding_rule="bounds_signed_4")
    tab3 = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Aligned task-level and auxiliary pair-weighted decision-loss contrasts ($\\Delta L = L(C_{\\text{full}}) - L(\\text{control})$) under the conservative v4 oracle, conditional on the historical check cache. Point estimates use \\texttt{unknown\\_as\\_defective} coding.}\n"
        "\\label{tab:estimands_bounds}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\resizebox{\\linewidth}{!}{%\n"
        "\\begin{tabular}{llccccccc}\n\\toprule\n"
        "Model & Contrast & $N_t / N_p$ & Task $\\Delta L$ (unk=def) & Pair $\\Delta L$ (unk=def) & $p_{\\text{raw}}$ & $p_{\\text{Holm}}$ & Tight Truth Bounds & Joint Manski Bounds \\\\\n"
        "\\midrule\n" + "\n".join(rows3) + "\n\\bottomrule\n\\end{tabular}}\n"
        "\\par\\vspace{2pt}\\raggedright\\footnotesize Notes: Under \\texttt{unknown\\_as\\_pass}, DeepSeek-Flash primary estimates are both positive (\\DsPrimaryTaskOpt{} task / \\DsPrimaryPairOpt{} pair). Exhaustive logical truth enumerations (not probabilities) show opposite signs in \\DsPrimOppCombos{}/\\DsPrimTotalCombos{} primary and \\DsCvsAOppCombos{}/\\DsCvsATotalCombos{} auxiliary combinations. DeepSeek repeat completeness ($r=0/1/2/3$): \\DsRepDistZero{}/\\DsRepDistOne{}/\\DsRepDistTwo{}/\\DsRepDistThree{} tasks (\\DsNoValidPairTasks{} zero valid pairs, \\DsPartialPairTasks{} partial, \\DsAnyTruncPairTasks{} $\\ge 1$ truncated; \\DsFiveArmTruncated{}/\\ProtoDsSessionCount{} five-arm sessions truncated). Exact two-sided sign-flip tests assume task-level symmetry and remain descriptive under Django clustering ($N_{\\text{eff}}=\\PoolEffectiveN{} < 142$); 10,000-draw MC diagnostic gives $p=\\DsPrimPMc$ for DeepSeek primary. Holm covers the two primary contrasts only.\n"
        "\\end{table}\n"
    )
    (OUT_DIR / t3).write_text(tab3, encoding="utf-8")
    _write_prov(OUT_DIR / t3, rr.mapped_ids(t3), rr.aux_uses(t3), rr.val_only_ids(t3))

    # --- Table 4: Cache binding & DP sensitivity ---
    t4 = "tables/tab4_cache_binding_and_sensitivity.tex"
    rr.begin(t4)
    rows4 = []
    for mk, mlabel in [("QWEN4", "Qwen4-Local"), ("DSFLASH", "DeepSeek-Flash")]:
        exp_p = int(rr.val(f"{S8}{mk}_PRIM_EXPOSED_PAIRS")); tot_p = int(rr.val(f"{S}{mk}_PRIMARY_NP"))
        unexp_p = int(rr.val(f"{S8}{mk}_PRIM_UNEXPOSED_PAIRS")); unexp_t = int(rr.val(f"{S8}{mk}_PRIM_UNEXPOSED_TASKS"))
        ac_e = int(rr.val(f"{S8}{mk}_PRIM_ACT_CHG_EXPOSED")); ac_t = int(rr.val(f"{S8}{mk}_PRIM_ACT_CHG_TOTAL"))
        sf_t = int(rr.val(f"{S8}{mk}_SINGLE_FLIP_CROSS_TASK")); sf_p = int(rr.val(f"{S8}{mk}_SINGLE_FLIP_CROSS_PAIR"))
        min_k = int(rr.val(f"{S8}{mk}_DP_MIN_KEYS_TASK_FLIP"))
        dlo = float(rr.val(f"{S8}{mk}_DP_TASK_LO")); dhi = float(rr.val(f"{S8}{mk}_DP_TASK_HI"))
        n_keys = int(rr.val(f"{C9}2TO2_{mk}_KEYS"))
        unexp_fmt = f"{unexp_p} ($n={unexp_t}$)"
        sf_fmt = f"{sf_t}/{n_keys} ; {sf_p}/{n_keys}"
        rows4.append(f"{mlabel} & {exp_p}/{tot_p} & {unexp_fmt} & {ac_e}/{ac_t} & {sf_fmt} & {min_k} & {_fmt_bs(dlo, dhi)} \\\\")
        rr.record(artifact=t4, logical_row=mk, logical_col="Exposed_Pairs", component="ratio_text", result_ids=[f"{S8}{mk}_PRIM_EXPOSED_PAIRS", f"{S}{mk}_PRIMARY_NP"], raw_value=[exp_p, tot_p], formatted_value=f"{exp_p}/{tot_p}", rounding_rule="ratio_slash")
        rr.record(artifact=t4, logical_row=mk, logical_col="Unexposed", component="count_paren_n", result_ids=[f"{S8}{mk}_PRIM_UNEXPOSED_PAIRS", f"{S8}{mk}_PRIM_UNEXPOSED_TASKS"], raw_value=[unexp_p, unexp_t], formatted_value=unexp_fmt, rounding_rule="count_paren_n")
        rr.record(artifact=t4, logical_row=mk, logical_col="Act_Chg_Exposed", component="ratio_text", result_ids=[f"{S8}{mk}_PRIM_ACT_CHG_EXPOSED", f"{S8}{mk}_PRIM_ACT_CHG_TOTAL"], raw_value=[ac_e, ac_t], formatted_value=f"{ac_e}/{ac_t}", rounding_rule="ratio_slash")
        rr.record(artifact=t4, logical_row=mk, logical_col="Single_Flip_Cross_TP", component="tp_ratio_semicolon", result_ids=[f"{S8}{mk}_SINGLE_FLIP_CROSS_TASK", f"{S8}{mk}_SINGLE_FLIP_CROSS_PAIR", f"{C9}2TO2_{mk}_KEYS"], raw_value=[sf_t, sf_p, n_keys], formatted_value=sf_fmt, rounding_rule="tp_ratio_semicolon")
        rr.record(artifact=t4, logical_row=mk, logical_col="Min_Keys_Flip", component="value", result_ids=[f"{S8}{mk}_DP_MIN_KEYS_TASK_FLIP"], raw_value=min_k, formatted_value=str(min_k), rounding_rule="exact_int")
        rr.record(artifact=t4, logical_row=mk, logical_col="DP_Task_Bounds", component="interval", result_ids=[f"{S8}{mk}_DP_TASK_LO", f"{S8}{mk}_DP_TASK_HI"], source_fields=["value", "value"], raw_value=[dlo, dhi], formatted_value=_fmt_bs(dlo, dhi), rounding_rule="bounds_signed_4")
    tab4 = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Single-model historical check-cache binding exposure and exact integer DP outcome-flip sensitivity for $C_{\\text{full}}$ vs.\\ $C_{\\text{neutral}}$ (\\texttt{unknown\\_as\\_defective}; hypothetical stress test, not an error rate or probability).}\n"
        "\\label{tab:cache_sensitivity}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\resizebox{\\linewidth}{!}{%\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        "Model & Exposed Valid Pairs & Unexposed (Tasks) & Exposed Action Changes & Single-Key Flip (T ; P) & Min Keys to Flip & Marginal DP Task Bounds \\\\\n"
        "\\midrule\n" + "\n".join(rows4) + "\n\\bottomrule\n\\end{tabular}}\n"
        "\\par\\vspace{2pt}\\raggedright\\footnotesize Notes: Across \\CacheTotalEntries{} cache entries, \\CacheDirectMatch{} are directly \\texttt{patch\\_sha256}-matched (0 conflicts) and \\CacheUnconfirmed{} lack a patch digest (\\CacheAffectedSessions{}/\\TotalArchivedSessions{} sessions). Single-key flip denominators are valid-pair unconfirmed keys per model (\\QwenTwoToTwoKeys{} Qwen4, \\DsTwoToTwoKeys{} DeepSeek; max \\QwenTwoToTwoMaxK{} per task single-model; cross-model union reaches \\SharedTwoToTwoMaxK{} on \\texttt{psf\\_\\_requests-2317}, \\SharedTwoToTwoKeys{} total keys). Single-key flips reversing task sign include Qwen4 \\texttt{django-13512} (\\QwenPrimaryTaskLoss{}$\\to$\\ExQFlipTask{}) and DeepSeek \\texttt{django-13568} (\\DsPrimaryTaskLoss{}$\\to$\\ExDFlipTask{}). Each model's marginal bounds are computed separately and do not guarantee a shared cross-model witness.\n"
        "\\end{table}\n"
    )
    (OUT_DIR / t4).write_text(tab4, encoding="utf-8")
    _write_prov(OUT_DIR / t4, rr.mapped_ids(t4), rr.aux_uses(t4), rr.val_only_ids(t4))

    # --- Table 5: Drift decomposition & counterfactuals (BOTH Restore & Static Sub tracked!) ---
    t5 = "tables/tab5_drift_decomp_and_counterfactuals.tex"
    rr.begin(t5)
    rows5 = []
    for mk, mlabel in [("QWEN4", "Qwen4-Local"), ("DSFLASH", "DeepSeek-Flash")]:
        cr = int(rr.val(f"{S}{mk}_DRIFT_CROSS_EVENTS")); wi = int(rr.val(f"{S}{mk}_DRIFT_WITHIN_EVENTS")); dn = int(rr.val(f"{S}{mk}_DRIFT_EVENT_DENOM"))
        dr_r = float(rr.val(f"{S}{mk}_DRIFT_PAIR_RATE")); dr_c = int(rr.val(f"{S}{mk}_DRIFT_PAIR_CHANGES")); dr_n = int(rr.stat_n(f"{S}{mk}_DRIFT_PAIR_RATE"))
        ex = float(rr.val(f"{S}{mk}_DRIFT_EXCESS_DIFF")); bt = int(rr.val(f"{S}{mk}_DRIFT_BLOCK_TASKS"))
        hp = int(rr.val(f"{C}{mk}_CF_HARMFUL_PESS")); ho = int(rr.val(f"{C}{mk}_CF_HARMFUL_OPT")); ac = int(rr.val(f"{C}{mk}_CF_ACTIONABLE"))
        rr_v = rr.val(f"{C}{mk}_SINGLE_SLOT_RESTORE_RATE")
        sub_v = rr.val(f"{C11}{mk}_STATIC_SUB_RATE")
        rr_s = "NA" if rr_v is None else _fmt_pct(rr_v)
        sub_s = "NA" if sub_v is None else _fmt_pct(sub_v)
        rest_sub_fmt = f"{rr_s} / {sub_s}"
        set_diff_fmt = f"{_fmt_pct(dr_r)} ({dr_c}/{dr_n})"
        excess_fmt = f"{ex:+.3f} ($n={bt}$ tasks)"
        rows5.append(f"{mlabel} & {cr}/{dn} & {wi}/{dn} & {set_diff_fmt} & {excess_fmt} & {hp} / {ho} & {ac} & {rest_sub_fmt} \\\\")
        rr.record(artifact=t5, logical_row=mk, logical_col="Cross_Arm", component="ratio_text", result_ids=[f"{S}{mk}_DRIFT_CROSS_EVENTS", f"{S}{mk}_DRIFT_EVENT_DENOM"], raw_value=[cr, dn], formatted_value=f"{cr}/{dn}", rounding_rule="ratio_slash")
        rr.record(artifact=t5, logical_row=mk, logical_col="Within_Arm", component="ratio_text", result_ids=[f"{S}{mk}_DRIFT_WITHIN_EVENTS", f"{S}{mk}_DRIFT_EVENT_DENOM"], raw_value=[wi, dn], formatted_value=f"{wi}/{dn}", rounding_rule="ratio_slash")
        rr.record(artifact=t5, logical_row=mk, logical_col="Set_Diff", component="pct_paren_ratio", result_ids=[f"{S}{mk}_DRIFT_PAIR_RATE", f"{S}{mk}_DRIFT_PAIR_CHANGES", f"{S}{mk}_DRIFT_PAIR_RATE"], source_fields=["value", "value", "stats.n"], raw_value=[dr_r, dr_c, dr_n], formatted_value=set_diff_fmt, rounding_rule="pct_paren_ratio")
        rr.record(artifact=t5, logical_row=mk, logical_col="Excess_Diff", component="signed3_paren_tasks", result_ids=[f"{S}{mk}_DRIFT_EXCESS_DIFF", f"{S}{mk}_DRIFT_BLOCK_TASKS"], raw_value=[ex, bt], formatted_value=excess_fmt, rounding_rule="signed3_paren_tasks")
        rr.record(artifact=t5, logical_row=mk, logical_col="Harmful_PO", component="pair", result_ids=[f"{C}{mk}_CF_HARMFUL_PESS", f"{C}{mk}_CF_HARMFUL_OPT"], raw_value=[hp, ho], formatted_value=f"{hp} / {ho}", rounding_rule="pair_spaced_slash")
        rr.record(artifact=t5, logical_row=mk, logical_col="Actionable", component="value", result_ids=[f"{C}{mk}_CF_ACTIONABLE"], raw_value=ac, formatted_value=str(ac), rounding_rule="exact_int")
        rr.record(
            artifact=t5, logical_row=mk, logical_col="Restore_StaticSub", component="na_pair_slash",
            result_ids=[f"{C}{mk}_SINGLE_SLOT_RESTORE_RATE", f"{C11}{mk}_STATIC_SUB_RATE"],
            source_fields=["value", "value"],
            raw_value=[rr_v, sub_v],
            formatted_value=rest_sub_fmt,
            rounding_rule="na_pair_pct_1_slash",
            extra={"denominator": ac, "denominator_result_id": f"{C}{mk}_CF_ACTIONABLE", "na_reason": "zero_actionable_flips" if ac == 0 else None},
        )
    tab5 = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Cross-arm versus within-arm check-selection drift decomposition across three distinct statistical units and denominator-guarded single-slot counterfactual audit ($C_{\\text{full}}$ vs.\\ $C_{\\text{neutral}}$).}\n"
        "\\label{tab:drift_cf}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\resizebox{\\linewidth}{!}{%\n"
        "\\begin{tabular}{lccccccc}\n\\toprule\n"
        "Model & Cross-Arm & Within-Arm & Set Diff (Pairs) & Excess Diff (Tasks $\\ge$2 valid) & Harmful (P/O) & Actionable & Restore / Static Sub \\\\\n"
        "\\midrule\n" + "\n".join(rows5) + "\n\\bottomrule\n\\end{tabular}}\n"
        "\\par\\vspace{2pt}\\raggedright\\footnotesize Notes: P/O denote pessimistic (\\texttt{unknown\\_as\\_defective}) and optimistic (\\texttt{unknown\\_as\\_pass}) label codings. DeepSeek-Flash yields \\DsDriftCombos{} complete repeat combinations across \\DsDriftBlockTasks{} tasks (denominator \\DsDriftDenom{}); Qwen4-Local yields \\QwenDriftCombos{} combinations across \\QwenDriftBlockTasks{} tasks (denominator \\QwenDriftDenom{}). Set Diff denominator is valid primary pairs per model; Excess Diff denominator is tasks with $\\ge 2$ complete repeats. Zero actionable flips yield \\texttt{NA} for both single-slot recovery and static-priority substitute rates.\n"
        "\\end{table}\n"
    )
    (OUT_DIR / t5).write_text(tab5, encoding="utf-8")
    _write_prov(OUT_DIR / t5, rr.mapped_ids(t5), rr.aux_uses(t5), rr.val_only_ids(t5))

    # --- Table 6: Four-action policy & P4 (\\PoolTotalTasks{} instead of literal 58!) ---
    t6 = "tables/tab6_four_action_policy_and_p4.tex"
    rr.begin(t6)
    rows6 = []
    for mk, mlabel in [("QWEN4", "Qwen4-Local"), ("DSFLASH", "DeepSeek-Flash")]:
        for pol, plabel in [
            ("ALWAYS_DEFER", "\\texttt{Always\\_Defer}"),
            ("A_NO_SKILL", "$A_{\\text{no\\_skill}}$"),
            ("C_FULL_INJECT", "$C_{\\text{full}}$"),
            ("SIMPLE_TWO_CHECKS", "\\texttt{SimpleTwoChecks}"),
        ]:
            acc = int(rr.val(f"{POL}{mk}_{pol}_ACCEPT")); rej = int(rr.val(f"{POL}{mk}_{pol}_REJECT"))
            edf = int(rr.val(f"{POL}{mk}_{pol}_EXP_DEFER")); fb = int(rr.val(f"{POL}{mk}_{pol}_FALLBACK"))
            n_e = int(rr.stat_n(f"{POL}{mk}_{pol}_ACCEPT"))
            llo, lhi = rr.ci(f"{POL}{mk}_{pol}_LOSS_PESS")
            slo = rr.val(f"{POL}{mk}_{pol}_SEL_RISK_LO"); shi = rr.val(f"{POL}{mk}_{pol}_SEL_RISK_HI")
            sel_s = _fmt_bl(slo, shi)
            rows6.append(f"{mlabel} & {plabel} & {n_e} & {acc} & {rej} & {edf} & {fb} & {_fmt_bl(llo, lhi)} & {sel_s} \\\\")
            rk = f"{mk}_{pol}"
            for col, tag, val in [("Accept", "ACCEPT", acc), ("Reject", "REJECT", rej), ("Exp_Defer", "EXP_DEFER", edf), ("Fallback", "FALLBACK", fb)]:
                rr.record(artifact=t6, logical_row=rk, logical_col=col, component="value", result_ids=[f"{POL}{mk}_{pol}_{tag}"], raw_value=val, formatted_value=str(val), rounding_rule="exact_int")
            rr.record(artifact=t6, logical_row=rk, logical_col="Loss_Bounds", component="interval", result_ids=[f"{POL}{mk}_{pol}_LOSS_PESS", f"{POL}{mk}_{pol}_LOSS_PESS"], source_fields=["ci_lower", "ci_upper"], raw_value=[float(llo), float(lhi)], formatted_value=_fmt_bl(llo, lhi), rounding_rule="bounds_loss_3")
            rr.record(
                artifact=t6, logical_row=rk, logical_col="Sel_Risk", component="interval",
                result_ids=[f"{POL}{mk}_{pol}_SEL_RISK_LO", f"{POL}{mk}_{pol}_SEL_RISK_HI"],
                source_fields=["value", "value"],
                raw_value=[None if slo is None else float(slo), None if shi is None else float(shi)],
                formatted_value=sel_s, rounding_rule="na_if_null_else_bounds_loss_3",
                extra={"denominator": acc, "denominator_result_id": f"{POL}{mk}_{pol}_ACCEPT", "na_reason": "zero_accepted_tasks" if acc == 0 else None},
            )
        for mtag, mlabel_mode in [("CONF", "confirmed only"), ("PESS", "unk=def fit"), ("OPT", "unk=pass fit")]:
            n_e = int(rr.val(f"{POL}{mk}_P4_{mtag}_N"))
            acc = int(rr.val(f"{POL}{mk}_P4_{mtag}_ACCEPT")); rej = int(rr.val(f"{POL}{mk}_P4_{mtag}_REJECT"))
            edf = int(rr.val(f"{POL}{mk}_P4_{mtag}_EXP_DEFER")); fb = int(rr.val(f"{POL}{mk}_P4_{mtag}_FALLBACK"))
            llo = float(rr.val(f"{POL}{mk}_P4_{mtag}_LOSS_LO")); lhi = float(rr.val(f"{POL}{mk}_P4_{mtag}_LOSS_HI"))
            slo = rr.val(f"{POL10}{mk}_P4_{mtag}_SEL_RISK_LO"); shi = rr.val(f"{POL10}{mk}_P4_{mtag}_SEL_RISK_HI")
            sel_s = _fmt_bl(slo, shi)
            rows6.append(f"{mlabel} & \\texttt{{P4}} ({mlabel_mode}) & {n_e} & {acc} & {rej} & {edf} & {fb} & {_fmt_bl(llo, lhi)} & {sel_s} \\\\")
            rk = f"{mk}_P4_{mtag}"
            rr.record(artifact=t6, logical_row=rk, logical_col="N", component="value", result_ids=[f"{POL}{mk}_P4_{mtag}_N"], raw_value=n_e, formatted_value=str(n_e), rounding_rule="exact_int")
            for col, tag, val in [("Accept", "ACCEPT", acc), ("Reject", "REJECT", rej), ("Exp_Defer", "EXP_DEFER", edf), ("Fallback", "FALLBACK", fb)]:
                rr.record(artifact=t6, logical_row=rk, logical_col=col, component="value", result_ids=[f"{POL}{mk}_{'P4_' + mtag}_{tag}"], raw_value=val, formatted_value=str(val), rounding_rule="exact_int")
            rr.record(artifact=t6, logical_row=rk, logical_col="Loss_Bounds", component="interval", result_ids=[f"{POL}{mk}_P4_{mtag}_LOSS_LO", f"{POL}{mk}_P4_{mtag}_LOSS_HI"], source_fields=["value", "value"], raw_value=[llo, lhi], formatted_value=_fmt_bl(llo, lhi), rounding_rule="bounds_loss_3")
            rr.record(
                artifact=t6, logical_row=rk, logical_col="Sel_Risk", component="interval",
                result_ids=[f"{POL10}{mk}_P4_{mtag}_SEL_RISK_LO", f"{POL10}{mk}_P4_{mtag}_SEL_RISK_HI"],
                source_fields=["value", "value"],
                raw_value=[None if slo is None else float(slo), None if shi is None else float(shi)],
                formatted_value=sel_s, rounding_rule="na_if_null_else_bounds_loss_3",
                extra={"denominator": acc, "denominator_result_id": f"{POL}{mk}_P4_{mtag}_ACCEPT", "na_reason": "zero_accepted_tasks" if acc == 0 else None},
            )
    tab6 = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Mutually exclusive four-action policy evaluation (round 1). Loss Bounds report per-task [Lower, Upper] loss over allowed truth assignments for the \\emph{fixed} action vector (not ordered as O--P).}\n"
        "\\label{tab:four_actions_p4}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\resizebox{\\linewidth}{!}{%\n"
        "\\begin{tabular}{llrrrrrcc}\n\\toprule\n"
        "Model & Policy (Fit Mode) & $N_{\\text{eval}}$ & Accept & Reject & Exp.\\ Defer & Fallback & Loss Bounds [Lo, Hi] & Sel.\\ Risk Bounds \\\\\n"
        "\\midrule\n" + "\n".join(rows6) + "\n\\bottomrule\n\\end{tabular}}\n"
        "\\par\\vspace{2pt}\\raggedright\\footnotesize Notes: \\texttt{P4} assigns fixed round-robin folds (sorted \\PoolTotalTasks{} task IDs, zero-based index mod 5) \\emph{before} mode filtering, smooths five action buckets (\\texttt{any\\_fail}, \\texttt{pass\\_1}, \\texttt{pass\\_2}, \\texttt{explicit\\_defer}, \\texttt{system\\_fallback}) with Beta(1,1) posterior $p=(d+1)/(n+2)$ ($d$=defective, $n$=included training labels; empty bucket $p=1/2$). \\textbf{System-fallback priority:} invalid/truncated records are routed directly to \\texttt{system\\_fallback\\_defer} (loss $0.5$) before loss minimization; only the four non-fallback buckets pick $\\min\\{4p, 2(1-p), 0.5\\}$ (tie-break order: accept $>$ reject $>$ explicit defer; accept iff $p\\le 1/8$, reject iff $p\\ge 3/4$; both defer actions incur loss $0.5$). Conditional selective risk is \\texttt{NA} when Accept = 0 (structured reason \\texttt{zero\\_accepted\\_tasks} in cell map and evaluator output; noted in registry record notes). Under Qwen4 \\texttt{P4} (unk=pass fit), max $P(\\text{pass})$ is \\QwenPFOptAllMax{} across all training buckets and \\QwenPFOptPopMax{} across populated held-out non-fallback buckets.\n"
        "\\end{table}\n"
    )
    (OUT_DIR / t6).write_text(tab6, encoding="utf-8")
    _write_prov(OUT_DIR / t6, rr.mapped_ids(t6), rr.aux_uses(t6), rr.val_only_ids(t6))

    # --- Figures (ALL sample sizes / zero-valid labels derived from registry via val_aux!) ---
    apply_jss_style()

    f1 = "figures/fig_g18_v11_1_oracle_progression.pdf"
    rr.begin(f1)
    n_pool_f1 = int(rr.val_aux(f"{P}POOL_TOTAL", "panel_a_y_axis_sample_size_label"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    st_keys = ["V1", "V2", "V3", "V4"]
    passes = np.array([int(rr.val(f"{O}ORACLE_{k}_PASS")) for k in st_keys])
    defs = np.array([int(rr.val(f"{O}ORACLE_{k}_DEF")) for k in st_keys])
    unks = np.array([int(rr.val(f"{O}ORACLE_{k}_UNK")) for k in st_keys])
    x = np.arange(4)
    ax1.bar(x, passes, color=PALETTE["B3_FIXED"], label="Confirmed Pass")
    ax1.bar(x, defs, bottom=passes, color=PALETTE["B5"], label="Confirmed Defective")
    ax1.bar(x, unks, bottom=passes + defs, color=PALETTE["neutral"], alpha=0.55, label="Unknown")
    for i in range(4):
        if passes[i] > 0:
            ax1.text(i, passes[i] / 2, str(passes[i]), ha="center", va="center", color="white", fontsize=6.5 if passes[i] < 3 else 7.8, fontweight="bold")
        ax1.text(i, passes[i] + defs[i] / 2, str(defs[i]), ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        ax1.text(i, passes[i] + defs[i] + unks[i] / 2, str(unks[i]), ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(["Legacy\nv1", "Container\nv2", "Django-fix\nv3", "Replay\nv4"])
    ax1.set_ylabel(f"Tasks (N = {n_pool_f1})"); ax1.set_title("(a) Four-Stage Analysis Progression")
    ax1.set_ylim(0, 68); ax1.grid(axis="y"); ax1.legend(loc="upper center", ncol=3, fontsize=6.5, frameon=False)
    rr.record(
        artifact=f1, logical_row="panel_a", logical_col="stacked_counts", component="series",
        result_ids=[f"{O}ORACLE_{k}_{s}" for s in ("PASS", "DEF", "UNK") for k in st_keys],
        raw_value=[passes.tolist(), defs.tolist(), unks.tolist()],
        formatted_value="v1..v4_bars", rounding_rule="exact_int",
        extra={"series_names": ["Confirmed Pass", "Confirmed Defective", "Unknown"], "category_order": st_keys, "display_precision": "exact_int"},
    )

    sp_keys = ["TRAIN", "DEV", "FINAL", "POOLED"]
    sv = np.array([int(rr.val(f"{P}P0_{k}_VALID")) for k in sp_keys])
    si = np.array([int(rr.val(f"{P}P0_{k}_INFRA_INVALID")) for k in sp_keys])
    su = np.array([int(rr.val(f"{P}P0_{k}_UNDETERMINED")) for k in sp_keys])
    xs = np.arange(4)
    ax2.bar(xs, sv, color=PALETTE["B4"], label="P0 Valid")
    ax2.bar(xs, si, bottom=sv, color=PALETTE["B5"], label="Infra Invalid")
    ax2.bar(xs, su, bottom=sv + si, color="#999999", label="Undetermined (amb. doc)")
    for i in range(4):
        ti = int(sv[i] + si[i] + su[i])
        ax2.text(i, ti + 1.2, f"{sv[i]}/{ti}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(xs); ax2.set_xticklabels([f"Train\n(n={sv[0]+si[0]+su[0]})", f"Dev\n(n={sv[1]+si[1]+su[1]})", f"Final\n(n={sv[2]+si[2]+su[2]})", f"Pooled\n(n={sv[3]+si[3]+su[3]})"])
    ax2.set_ylabel("Tasks"); ax2.set_title("(b) Active Formal P0 v3/v1 Eligibility")
    ax2.set_ylim(0, 68); ax2.grid(axis="y"); ax2.legend(loc="upper left", fontsize=6.8)
    rr.record(
        artifact=f1, logical_row="panel_b", logical_col="stacked_counts", component="series",
        result_ids=[f"{P}P0_{k}_{s}" for s in ("VALID", "INFRA_INVALID", "UNDETERMINED") for k in sp_keys],
        raw_value=[sv.tolist(), si.tolist(), su.tolist()],
        formatted_value="p0_bars", rounding_rule="exact_int",
        extra={"series_names": ["P0 Valid", "Infra Invalid", "Undetermined"], "category_order": sp_keys, "display_precision": "exact_int"},
    )
    fig.tight_layout()
    f1_pdf, f1_png = save_publication_figure(fig, FIGS_DIR / "fig_g18_v11_1_oracle_progression")
    _write_prov(f1_pdf, rr.mapped_ids(f1), rr.aux_uses(f1), rr.val_only_ids(f1), extra_outputs=[f1_png])

    f2 = "figures/fig_g18_v11_2_estimands_and_bounds.pdf"
    rr.begin(f2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.3), gridspec_kw={"width_ratios": [1.35, 1.15]})
    f2_specs = [("QWEN4", "PRIMARY", "Qwen4\nC vs C_neut"), ("DSFLASH", "PRIMARY", "DSFlash\nC vs C_neut"), ("QWEN4", "CVSA", "Qwen4\nC vs A"), ("DSFLASH", "CVSA", "DSFlash\nC vs A")]
    y = np.arange(4); tvals, pvals, pil, pih = [], [], [], []
    ax1.axvline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    for i, (mk, ct, _) in enumerate(f2_specs):
        tv = float(rr.val(f"{S}{mk}_{ct}_TASK_DELTA_LOSS")); pv = float(rr.val(f"{S}{mk}_{ct}_PAIR_DELTA_LOSS"))
        lo, hi = rr.ci(f"{S}{mk}_{ct}_TASK_DELTA_LOSS")
        tvals.append(tv); pvals.append(pv); pil.append(float(lo)); pih.append(float(hi))
        ax1.plot([lo, hi], [y[i], y[i]], color=PALETTE["B4"], linewidth=3.5, alpha=0.45, label="Tight Truth Bounds (task)" if i == 0 else None)
    ax1.scatter(tvals, y + 0.12, color=PALETTE["B4"], s=42, zorder=4, label="Task-equal-weight (unk=def)")
    ax1.scatter(pvals, y - 0.12, color=PALETTE["B5"], marker="D", s=34, zorder=4, label="Pair-weighted (unk=def)")
    ax1.set_yticks(y); ax1.set_yticklabels([x[2] for x in f2_specs]); ax1.invert_yaxis(); ax1.set_ylim(3.55, -0.55)
    ax1.set_xlabel("ΔL (lower = better)"); ax1.set_title("(a) Estimands & Tight Truth Bounds"); ax1.grid(axis="x")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=6.4, frameon=False)
    rr.record(
        artifact=f2, logical_row="panel_a", logical_col="estimands", component="series",
        result_ids=[f"{S}{mk}_{ct}_{k}" for mk, ct, _ in f2_specs for k in ("TASK_DELTA_LOSS", "PAIR_DELTA_LOSS")],
        raw_value=[tvals, pvals, pil, pih],
        formatted_value="fig2a_series", rounding_rule="float_exact",
        extra={"series_names": ["Task Delta L", "Pair Delta L", "Tight Lo", "Tight Hi"], "category_order": [f"{mk}_{ct}" for mk, ct, _ in f2_specs], "display_precision": "float_exact"},
    )

    ym = np.arange(2)
    q_zv = int(rr.val_aux(f"{S10}QWEN4_ZERO_VALID_TASKS", "panel_b_qwen4_y_tick_zero_valid_label"))
    d_zv = int(rr.val_aux(f"{S}DSFLASH_ZERO_VALID_TASKS", "panel_b_dsflash_y_tick_zero_valid_label"))
    m_lo = [float(rr.val(f"{S}QWEN4_PRIMARY_MANSKI_LO")), float(rr.val(f"{S}DSFLASH_PRIMARY_MANSKI_LO"))]
    m_hi = [float(rr.val(f"{S}QWEN4_PRIMARY_MANSKI_HI")), float(rr.val(f"{S}DSFLASH_PRIMARY_MANSKI_HI"))]
    c_lo = [float(rr.val(f"{S8}QWEN4_DP_TASK_LO")), float(rr.val(f"{S8}DSFLASH_DP_TASK_LO"))]
    c_hi = [float(rr.val(f"{S8}QWEN4_DP_TASK_HI")), float(rr.val(f"{S8}DSFLASH_DP_TASK_HI"))]
    ax2.axvline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    for i in range(2):
        ax2.plot([m_lo[i], m_hi[i]], [ym[i] - 0.14, ym[i] - 0.14], color=PALETTE["accent"], linewidth=4.8, alpha=0.7, label="Joint Manski (fixed cache)" if i == 0 else None)
        ax2.plot([c_lo[i], c_hi[i]], [ym[i] + 0.14, ym[i] + 0.14], color="#E69F00", linewidth=4.8, alpha=0.85, label="Marginal DP cache-flip (pess)" if i == 0 else None)
    ax2.set_yticks(ym); ax2.set_yticklabels([f"Qwen4\n({q_zv} zero-valid)", f"DSFlash\n({d_zv} zero-valid)"])
    ax2.invert_yaxis(); ax2.set_ylim(1.5, -0.5); ax2.set_xlim(-1.55, 1.55)
    ax2.set_xlabel("ΔL Identification / Stress-Test Range"); ax2.set_title("(b) Missingness vs. Cache-Flip Bounds"); ax2.grid(axis="x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=6.4, frameon=False)
    rr.record(
        artifact=f2, logical_row="panel_b", logical_col="bounds_compare", component="series",
        result_ids=[f"{S}QWEN4_PRIMARY_MANSKI_LO", f"{S}DSFLASH_PRIMARY_MANSKI_LO", f"{S}QWEN4_PRIMARY_MANSKI_HI", f"{S}DSFLASH_PRIMARY_MANSKI_HI", f"{S8}QWEN4_DP_TASK_LO", f"{S8}DSFLASH_DP_TASK_LO", f"{S8}QWEN4_DP_TASK_HI", f"{S8}DSFLASH_DP_TASK_HI"],
        raw_value=[m_lo, m_hi, c_lo, c_hi],
        formatted_value="fig2b_series", rounding_rule="float_exact",
        extra={"series_names": ["Manski Lo", "Manski Hi", "DP Lo", "DP Hi"], "category_order": ["QWEN4", "DSFLASH"], "display_precision": "float_exact"},
    )
    fig.tight_layout()
    f2_pdf, f2_png = save_publication_figure(fig, FIGS_DIR / "fig_g18_v11_2_estimands_and_bounds")
    _write_prov(f2_pdf, rr.mapped_ids(f2), rr.aux_uses(f2), rr.val_only_ids(f2), extra_outputs=[f2_png])

    f3 = "figures/fig_g18_v11_3_drift_and_four_actions.pdf"
    rr.begin(f3)
    n_pool_f3 = int(rr.val_aux(f"{P}POOL_TOTAL", "panel_b_y_axis_and_title_sample_size_label"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    qd_den = int(rr.val(f"{S}QWEN4_DRIFT_EVENT_DENOM")); dd_den = int(rr.val(f"{S}DSFLASH_DRIFT_EVENT_DENOM"))
    cpct = [100 * float(rr.val(f"{S}QWEN4_DRIFT_CROSS_EVENTS")) / qd_den, 100 * float(rr.val(f"{S}DSFLASH_DRIFT_CROSS_EVENTS")) / dd_den]
    wpct = [100 * float(rr.val(f"{S}QWEN4_DRIFT_WITHIN_EVENTS")) / qd_den, 100 * float(rr.val(f"{S}DSFLASH_DRIFT_WITHIN_EVENTS")) / dd_den]
    xm = np.arange(2); w = 0.34
    ax1.bar(xm - w / 2, cpct, width=w, color=PALETTE["B4"], label="Cross-arm drift")
    ax1.bar(xm + w / 2, wpct, width=w, color=PALETTE["neutral"], label="Within-arm repeat noise")
    for i in range(2):
        ax1.text(i - w / 2, cpct[i] + 1.0, f"{cpct[i]:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax1.text(i + w / 2, wpct[i] + 1.0, f"{wpct[i]:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(xm); ax1.set_xticklabels([f"Qwen4-Local\n(denom={qd_den})", f"DeepSeek-Flash\n(denom={dd_den})"])
    ax1.set_ylabel("Event Rate (%)"); ax1.set_title("(a) Cross- vs. Within-Arm Drift")
    ax1.set_ylim(0, max(cpct + wpct) + 10); ax1.grid(axis="y"); ax1.legend(loc="upper left", fontsize=7.0)
    rr.record(
        artifact=f3, logical_row="panel_a", logical_col="drift_rates", component="series",
        result_ids=[f"{S}{mk}_{k}" for mk in ("QWEN4", "DSFLASH") for k in ("DRIFT_CROSS_EVENTS", "DRIFT_WITHIN_EVENTS", "DRIFT_EVENT_DENOM")],
        raw_value=[cpct, wpct],
        formatted_value="fig3a_series", rounding_rule="pct_1",
        extra={"series_names": ["Cross-arm drift", "Within-arm repeat noise"], "category_order": ["QWEN4", "DSFLASH"], "display_precision": "pct_1"},
    )

    p_specs = [("QWEN4", "A_NO_SKILL", "Qwen4\nA"), ("QWEN4", "C_FULL_INJECT", "Qwen4\nC"), ("QWEN4", "P4_PESS", "Qwen4\nP4 (P)"), ("DSFLASH", "A_NO_SKILL", "DSFlash\nA"), ("DSFLASH", "C_FULL_INJECT", "DSFlash\nC"), ("DSFLASH", "P4_PESS", "DSFlash\nP4 (P)")]
    acc = np.array([int(rr.val(f"{POL}{mk}_{pk}_ACCEPT")) for mk, pk, _ in p_specs])
    rej = np.array([int(rr.val(f"{POL}{mk}_{pk}_REJECT")) for mk, pk, _ in p_specs])
    edf = np.array([int(rr.val(f"{POL}{mk}_{pk}_EXP_DEFER")) for mk, pk, _ in p_specs])
    fb = np.array([int(rr.val(f"{POL}{mk}_{pk}_FALLBACK")) for mk, pk, _ in p_specs])
    xp = np.arange(6)
    ax2.bar(xp, acc, color=PALETTE["B4"], label="Accept")
    ax2.bar(xp, rej, bottom=acc, color=PALETTE["B3_FIXED"], label="Reject")
    ax2.bar(xp, edf, bottom=acc + rej, color="#E69F00", label="Explicit Defer")
    ax2.bar(xp, fb, bottom=acc + rej + edf, color=PALETTE["B5"], label="System Fallback")
    ax2.set_xticks(xp); ax2.set_xticklabels([x[2] for x in p_specs], fontsize=7.0)
    ax2.set_ylabel(f"Tasks (N = {n_pool_f3})"); ax2.set_title(f"(b) Four-Action Split (P4: unk=def, N={n_pool_f3})")
    ax2.set_ylim(0, 68); ax2.grid(axis="y"); ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.4, frameon=False)
    rr.record(
        artifact=f3, logical_row="panel_b", logical_col="action_counts", component="series",
        result_ids=[f"{POL}{mk}_{pk}_{ak}" for mk, pk, _ in p_specs for ak in ("ACCEPT", "REJECT", "EXP_DEFER", "FALLBACK")],
        raw_value=[acc.tolist(), rej.tolist(), edf.tolist(), fb.tolist()],
        formatted_value="fig3b_series", rounding_rule="exact_int",
        extra={"series_names": ["Accept", "Reject", "Explicit Defer", "System Fallback"], "category_order": [f"{mk}_{pk}" for mk, pk, _ in p_specs], "display_precision": "exact_int"},
    )
    fig.tight_layout()
    f3_pdf, f3_png = save_publication_figure(fig, FIGS_DIR / "fig_g18_v11_3_drift_and_four_actions")
    _write_prov(f3_pdf, rr.mapped_ids(f3), rr.aux_uses(f3), rr.val_only_ids(f3), extra_outputs=[f3_png])

    CELL_MAP_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rr.cell_map) + "\n", encoding="utf-8")
    all_mapped = set().union(*rr._mapped.values())
    all_aux = {k for d in rr._aux.values() for k in d}
    print(f"Exported EMSE v11 single-source artifacts: {len(rr.cell_map)} mapped cells, mapped_unique={len(all_mapped)}, aux_label_unique={len(all_aux - all_mapped)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
