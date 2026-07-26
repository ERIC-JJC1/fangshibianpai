#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare actual-feeder pilot inputs with the same recipe used by the 402 run.

This script does not run a benchmark and does not claim actual engineering
validation.  It reuses the 402 proxy-task and candidate-bundle preparation
functions so that pilot feeder inputs follow the same data contract as the
402 sidecar/LLM sample preparation workflow.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape
from typing import Any, Dict, Iterable, List, Sequence


CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent

if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(DN_DIR) not in sys.path:
    sys.path.insert(0, str(DN_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_method_effectiveness_benchmark import (  # noqa: E402
    DEFAULT_EVAL_WINDOW_DAYS,
    TARGET_HORIZON_DAYS,
    build_candidate_bundle,
    build_proxy_task_snapshot,
    canonical_json,
    sha256_of,
)


DEFAULT_PILOT_GROUPS = ["馈线组29", "馈线组37", "馈线组28"]
DEFAULT_STANDARD_SEEDS = [101, 103, 107, 127, 11, 83]
TASK_SNAPSHOT_SOURCE = "402_standard_proxy_task_snapshot"
CANDIDATE_BUNDLE_SOURCE = "402_standard_candidate_bundle"
CLAIM_BOUNDARY = (
    "402-standard proxy/sample preparation for offline pilot; not an actual "
    "work-order ledger, not a verified capacity ledger, and not an approved "
    "switching instruction."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare actual pilot feeder inputs using the 402 standard task/candidate recipe."
    )
    parser.add_argument(
        "--converted-root",
        default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"),
        help="Converted feeder-group bundle root.",
    )
    parser.add_argument(
        "--pilot-groups",
        nargs="*",
        default=DEFAULT_PILOT_GROUPS,
        help="Pilot feeder groups to prepare.",
    )
    parser.add_argument(
        "--seeds",
        nargs="*",
        type=int,
        default=DEFAULT_STANDARD_SEEDS,
        help="Seeds following the 402 sample-preparation split style.",
    )
    parser.add_argument(
        "--candidate-policy",
        default="expanded",
        choices=["expanded", "legacy"],
        help="Candidate-bundle policy used by the 402 benchmark functions.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to reports/actual_feeder_402_standard_preparation_<timestamp>.",
    )
    return parser.parse_args()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def maybe_write_xlsx(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> bool:
    try:
        from openpyxl import Workbook  # type: ignore
    except Exception:
        write_minimal_xlsx(path, rows, fieldnames)
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.append(list(fieldnames))
    for row in rows:
        ws.append([row.get(name, "") for name in fieldnames])
    wb.save(path)
    return True


def _excel_col_name(index: int) -> str:
    name = ""
    while index:
        index, rem = divmod(index - 1, 26)
        name = chr(65 + rem) + name
    return name


def write_minimal_xlsx(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    """Write a tiny XLSX file without openpyxl/xlsxwriter.

    The file uses inline strings only, which is enough for data handoff
    templates and avoids adding a dependency to the benchmark venv.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    table = [list(fieldnames)] + [[row.get(name, "") for name in fieldnames] for row in rows]
    sheet_rows = []
    for r_idx, row in enumerate(table, start=1):
        cells = []
        for c_idx, value in enumerate(row, start=1):
            cell_ref = f"{_excel_col_name(c_idx)}{r_idx}"
            text = escape("" if value is None else str(value))
            cells.append(f'<c r="{cell_ref}" t="inlineStr"><is><t>{text}</t></is></c>')
        sheet_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    worksheet = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheetData>{''.join(sheet_rows)}</sheetData>"
        "</worksheet>"
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        zf.writestr("xl/worksheets/sheet1.xml", worksheet)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    try:
        import numpy as np  # type: ignore

        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
    except Exception:
        pass
    return value


def decode_pandapower_table(net_payload: Dict[str, Any], table_name: str) -> List[Dict[str, Any]]:
    obj = net_payload.get("_object", {}).get(table_name)
    if not obj:
        return []
    split = json.loads(obj.get("_object", "{}"))
    columns = split.get("columns", [])
    rows = []
    for idx, values in zip(split.get("index", []), split.get("data", [])):
        row = {"_index": idx}
        row.update({col: value for col, value in zip(columns, values)})
        rows.append(row)
    return rows


def seed_split(seed: int) -> str:
    if seed in {101, 103, 107, 109, 113}:
        return "train_like"
    if seed == 127:
        return "val_like"
    if seed in {11, 83}:
        return "hard_test_like"
    return "custom"


def load_402_reference_summary() -> Dict[str, Any]:
    sample_path = PROJECT_ROOT / "reports" / "llm_sample_bank_402_xlarge_20260421" / "pipeline_summary.json"
    pref_path = PROJECT_ROOT / "reports" / "plan_preference_dataset_402_gpu_20260419_223837" / "plan_preference_summary.json"
    return {
        "llm_sample_bank_402_xlarge": read_json(sample_path, {}),
        "plan_preference_dataset_402": read_json(pref_path, {}),
        "sample_bank_summary_path": str(sample_path),
        "plan_preference_summary_path": str(pref_path),
    }


def summarize_loads(group: str, group_dir: Path) -> Dict[str, Any]:
    loads = read_json(group_dir / "loads.json", {})
    profiles = loads.get("p_active_profiles") or []
    q_profiles = loads.get("q_reactive_profiles") or []
    profile_lengths = [len(row) for row in profiles if isinstance(row, list)]
    total_by_slot: List[float] = []
    if profile_lengths:
        slot_count = min(profile_lengths)
        for slot in range(slot_count):
            total_by_slot.append(sum(float(profile[slot]) for profile in profiles if slot < len(profile)))
    return {
        "feeder_group": group,
        "load_source": "converted load_P/load_Q profiles",
        "slot_semantics": "13 daytime slots per day, repeated to 7-day proxy window",
        "p_profile_count": len(profiles),
        "q_profile_count": len(q_profiles),
        "slot_count": min(profile_lengths) if profile_lengths else 0,
        "total_load_mean_kw": round(sum(total_by_slot) / len(total_by_slot), 6) if total_by_slot else 0.0,
        "total_load_peak_kw": round(max(total_by_slot), 6) if total_by_slot else 0.0,
        "claim_boundary": "converted/simplified feeder load profile; provenance must be checked before actual engineering claims",
    }


def build_capacity_rows(group: str, group_dir: Path) -> List[Dict[str, Any]]:
    net_payload = read_json(group_dir / "network.json", {})
    lines = decode_pandapower_table(net_payload, "line")
    tie_map = read_json(group_dir / "inter_feeder_switch_map.json", {})
    tie_lines = {
        int(item.get("line"))
        for values in (tie_map.values() if isinstance(tie_map, dict) else [])
        for item in values
        if item.get("line") is not None
    }
    rows: List[Dict[str, Any]] = []
    for line in lines:
        line_idx = int(line["_index"])
        max_i_ka = float(line.get("max_i_ka") or 1.0)
        rated_mva = math.sqrt(3.0) * 10.0 * max_i_ka
        default_capacity = abs(max_i_ka - 1.0) < 1e-9
        rows.append(
            {
                "feeder_group": group,
                "equipment_id": f"line:{line_idx}",
                "equipment_name": line.get("name", ""),
                "equipment_type": "line",
                "from_bus": line.get("from_bus", ""),
                "to_bus": line.get("to_bus", ""),
                "rated_current_ka": round(max_i_ka, 6),
                "rated_capacity_mva": round(rated_mva, 6),
                "emergency_current_ka": round(max_i_ka * 1.1, 6),
                "emergency_capacity_mva": round(rated_mva * 1.1, 6),
                "voltage_level": "10kV",
                "normal_status": "in_service" if line.get("in_service", True) else "out_of_service",
                "is_tie_line": str(line_idx in tie_lines).lower(),
                "data_source": "network.max_i_ka from converted bundle",
                "confidence_level": "low" if default_capacity else "medium",
                "editable_note": "402-standard pilot overlay: replace with verified equipment ledger before actual pilot",
            }
        )
    return rows


def build_operation_constraint_rows(group: str, group_dir: Path) -> List[Dict[str, Any]]:
    tie_map = read_json(group_dir / "inter_feeder_switch_map.json", {})
    rows: List[Dict[str, Any]] = [
        {
            "feeder_group": group,
            "constraint_id": f"{group}_STD_RULE_001",
            "constraint_type": "radiality_preservation",
            "involved_equipment": "all_tie_switches",
            "forbidden_combination": "close_multiple_ties_without_full_physics_and_radiality_check",
            "required_sequence": "verify_candidate_feasibility;run_full_physics;accept_only_if_safe",
            "important_load_constraint": "no_unserved_important_load_unless_explicitly_marked_skip",
            "transfer_limit": "candidate_full_physics_must_converge_and_respect_loading_voltage",
            "operator_note": "402-standard pilot rule overlay; not an approved switching instruction",
            "data_source": "402_standard_rule_overlay",
            "confidence_level": "medium",
        },
        {
            "feeder_group": group,
            "constraint_id": f"{group}_STD_RULE_002",
            "constraint_type": "candidate_scope_limit",
            "involved_equipment": "task_candidate",
            "forbidden_combination": "llm_sidecar_selects_outside_safe_shortlist",
            "required_sequence": "safety_backbone_shortlist_first;sidecar_only_reranks_shortlist;full_physics_final_judge",
            "important_load_constraint": "",
            "transfer_limit": "progress_critic_never_global_veto",
            "operator_note": "Method-boundary constraint inherited from 402 sidecar experiments.",
            "data_source": "method_definition",
            "confidence_level": "high",
        },
    ]
    next_id = 3
    for from_feeder, values in (tie_map.items() if isinstance(tie_map, dict) else []):
        for item in values:
            line_idx = item.get("line", "")
            switch_ids = item.get("switch_pair", []) or []
            rows.append(
                {
                    "feeder_group": group,
                    "constraint_id": f"{group}_STD_RULE_{next_id:03d}",
                    "constraint_type": "tie_transfer_candidate",
                    "involved_equipment": ";".join([f"line:{line_idx}"] + [f"switch:{sw}" for sw in switch_ids]),
                    "forbidden_combination": "",
                    "required_sequence": "candidate_generator_selects_transfer_idx;full_physics_verifies_result",
                    "important_load_constraint": "preserve_supply_or_mark_skip",
                    "transfer_limit": "derived_from_inter_feeder_switch_map",
                    "operator_note": (
                        f"from_feeder={from_feeder}, with_feeder={item.get('with_feeder')}, "
                        f"bus_pair={item.get('bus1')}->{item.get('bus2')}"
                    ),
                    "data_source": "inter_feeder_switch_map converted bundle",
                    "confidence_level": "low_to_medium",
                }
            )
            next_id += 1
    return rows


def summarize_candidate_bundle(bundle: Dict[str, Any], group: str, seed: int, bundle_sha: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for task_id, candidates in sorted(bundle.get("candidates_by_task", {}).items(), key=lambda item: int(item[0])):
        non_skip = [c for c in candidates if not c.get("is_skip")]
        start_slots = sorted({int(c.get("start_slot", 0)) for c in non_skip})
        transfer_indices = sorted({int(c.get("transfer_idx", 0)) for c in non_skip})
        rows.append(
            {
                "feeder_group": group,
                "seed": seed,
                "seed_split": seed_split(seed),
                "task_id": task_id,
                "candidate_bundle_sha": bundle_sha,
                "candidate_count": len(candidates),
                "non_skip_candidate_count": len(non_skip),
                "skip_candidate_count": len(candidates) - len(non_skip),
                "unique_start_slot_count": len(start_slots),
                "unique_transfer_idx_count": len(transfer_indices),
                "min_start_slot": min(start_slots) if start_slots else "",
                "max_start_slot": max(start_slots) if start_slots else "",
                "transfer_indices": ";".join(str(x) for x in transfer_indices),
                "candidate_policy": bundle.get("candidate_generation", {}).get("candidate_policy", ""),
                "candidate_source": CANDIDATE_BUNDLE_SOURCE,
            }
        )
    return rows


def task_to_ledger_rows(
    snapshot: Sequence[Dict[str, Any]],
    group: str,
    seed: int,
    snapshot_sha: str,
    bundle_sha: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for task in snapshot:
        transfer_options = task.get("transfer_options") or []
        target_equipment = (
            task.get("element_id")
            or task.get("line_id")
            or task.get("switch_id")
            or task.get("bus_id")
            or task.get("equipment_id")
            or ""
        )
        rows.append(
            {
                "feeder_group": group,
                "seed": seed,
                "seed_split": seed_split(seed),
                "task_snapshot_sha": snapshot_sha,
                "candidate_bundle_sha": bundle_sha,
                "task_id": task.get("task_id", ""),
                "task_type": task.get("task_type", ""),
                "target_equipment": target_equipment,
                "equipment_type": task.get("task_type", ""),
                "fixed_duration_h": task.get("duration_h", task.get("duration", "")),
                "priority": task.get("priority", ""),
                "start_time": task.get("start_time", ""),
                "proxy_source_slot": task.get("proxy_source_slot", ""),
                "allowed_start_window": f"0..{DEFAULT_EVAL_WINDOW_DAYS * 13 - 1}",
                "can_skip_current_window": "true",
                "maintenance_type": "402_standard_proxy_maintenance_task",
                "planned_date_range": f"{DEFAULT_EVAL_WINDOW_DAYS}d_eval_proxy_with_{TARGET_HORIZON_DAYS}d_generation_horizon",
                "transfer_option_count": len(transfer_options),
                "data_source": TASK_SNAPSHOT_SOURCE,
                "anonymized_flag": "true",
                "claim_boundary": CLAIM_BOUNDARY,
            }
        )
    return rows


def build_llm_sample_preparation_plan(
    group_rows: Sequence[Dict[str, Any]],
    candidate_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    by_case: Dict[tuple[str, int], Dict[str, int]] = {}
    for row in group_rows:
        key = (str(row["feeder_group"]), int(row["seed"]))
        by_case.setdefault(key, {"task_count": 0, "candidate_count": 0})
        by_case[key]["task_count"] += 1
    for row in candidate_rows:
        key = (str(row["feeder_group"]), int(row["seed"]))
        by_case.setdefault(key, {"task_count": 0, "candidate_count": 0})
        by_case[key]["candidate_count"] += int(row.get("candidate_count", 0) or 0)
    for (group, seed), stats in sorted(by_case.items(), key=lambda item: (item[0][0], item[0][1])):
        rows.append(
            {
                "feeder_group": group,
                "seed": seed,
                "seed_split": seed_split(seed),
                "task_count": stats["task_count"],
                "candidate_count": stats["candidate_count"],
                "next_step_1": "run full physics for each candidate and base-plan counterfactual",
                "next_step_2": "build preferred/rejected pairs from reward + safety deltas",
                "next_step_3": "attach llm_context structured_json/numeric_vector/prompt",
                "next_step_4": "bucket strong_positive/boundary/strong_negative and split by seed",
                "claim_boundary": "sample preparation plan only; not fine-tuned actual-feeder model yet",
            }
        )
    return rows


def format_markdown_table(rows: Sequence[Dict[str, Any]], fields: Sequence[str], max_rows: int = 20) -> str:
    if not rows:
        return "_无记录_\n"
    visible = list(rows[:max_rows])
    header = "| " + " | ".join(fields) + " |"
    sep = "| " + " | ".join(["---"] * len(fields)) + " |"
    body = []
    for row in visible:
        body.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    if len(rows) > max_rows:
        body.append(f"| ... | 共 {len(rows)} 行，已截断 |" + " |" * (len(fields) - 2))
    return "\n".join([header, sep] + body) + "\n"


def build_standard_recipe_markdown(reference: Dict[str, Any]) -> str:
    llm = reference.get("llm_sample_bank_402_xlarge") or {}
    pref = reference.get("plan_preference_dataset_402") or {}
    split = (llm.get("split_summary") or {}).get("seed_split_map", {})
    return f"""# 402 标准负荷与样本制备流程

本文件把 402 节点实验里已经跑通的标准做法整理成 actual feeder pilot 的输入制备口径。

## 1. 负荷数据

- 原始转换入口：`data/Data_format_conversion/馈线组*/load_P.xlsx` 与 `load_Q.xlsx`。
- 转换脚本：`DN_Maintenance/utils/feeder_group_bundle.py`。
- 转换后字段：`loads.json` 中的 `p_active_profiles` / `q_reactive_profiles`。
- 时间尺度：每日 06:00--18:00 共 13 个时段，复制为 7 天代理窗口，即 91 个槽位。
- 注意：这是 converted/simplified feeder controlled validation 的负荷口径；是否代表真实工程负荷，需要单独 provenance 审计。

## 2. 任务快照

- 标准函数：`build_proxy_task_snapshot(...)`。
- 任务数量根据网络规模自动估计，seed 固定后可复现。
- `duration_h` 固定写入任务，不作为优化变量。
- 任务只保留 7-day eval window 内的开始时刻候选，并按 priority / source slot / task type 排序。

## 3. 候选包

- 标准函数：`build_candidate_bundle(...)`。
- start_slot 来自原始锚点、前后 1/2 天扰动、全局低负荷时段。
- transfer_idx 来自任务内的预定义 transfer options。
- 每个任务包含 skip candidate。
- 候选包会保存 SHA，保证同一 seed / feeder 下 backbone 与 sidecar 使用同一 candidate snapshot。

## 4. LLM / progress critic 样本制备

- 402 xlarge 样本库路径：`{reference.get('sample_bank_summary_path')}`。
- raw pair rows：{llm.get('raw_pair_rows', '')}
- candidate rows：{llm.get('candidate_rows', '')}
- pair rows：{llm.get('pair_rows', '')}
- candidate buckets：`{json.dumps(llm.get('candidate_bucket_breakdown', {}), ensure_ascii=False)}`
- pair buckets：`{json.dumps(llm.get('pair_bucket_breakdown', {}), ensure_ascii=False)}`
- seed split：`{json.dumps(split, ensure_ascii=False)}`
- structured vector dim：{(llm.get('critic_smoke') or {}).get('structured_dim', '')}

402 的偏好样本库补充信息：

- 路径：`{reference.get('plan_preference_summary_path')}`
- row_count：{pref.get('row_count', '')}
- case_count：{pref.get('case_count', '')}
- seeds：`{pref.get('seeds_402', '')}`

## 5. actual feeder pilot 的继承关系

actual feeder pilot 的三类表可以自制，但不能脱离上述口径：

1. 任务台账应由标准 task snapshot 导出，再由人工替换为真实检修任务。
2. 容量表可先由 network.max_i_ka 生成 v0 表，但必须标记 low confidence，并用设备台账替换。
3. 操作约束可先由 inter_feeder_switch_map 生成规则覆盖层，但不能称为审批操作票。
4. 若要对 LLM 微调或增量学习，必须先跑 full physics，生成候选标签与 pair preference，不能只靠手写任务表。
"""


def build_report(
    output_dir: Path,
    summary: Dict[str, Any],
    load_rows: Sequence[Dict[str, Any]],
    task_index_rows: Sequence[Dict[str, Any]],
    candidate_rows: Sequence[Dict[str, Any]],
    readiness_rows: Sequence[Dict[str, Any]],
) -> str:
    return f"""# Actual feeder pilot 402-standard preparation report

生成时间：{summary['created_at']}

## 结论

本轮已经把 pilot 候选馈线的输入制备口径拉回 402 标准链路：负荷沿用 converted bundle 的 13 时段 x 7 天结构，任务快照由 `build_proxy_task_snapshot` 生成，候选包由 `build_candidate_bundle` 生成，后续 LLM 样本制备需要继续走 full physics 标签与 pair preference 路线。

这不是正式 actual engineering validation。当前输出仍属于 actual-data pilot readiness / offline pilot preparation，容量表和操作约束表只是可编辑 v0 覆盖层，必须后续用设备台账和调度规则确认。

## 生成规模

- pilot groups：{', '.join(summary['pilot_groups'])}
- seeds：{summary['seeds']}
- task snapshot count：{summary['task_snapshot_count']}
- candidate bundle count：{summary['candidate_bundle_count']}
- task ledger rows：{summary['task_ledger_rows']}
- candidate summary rows：{summary['candidate_summary_rows']}
- capacity rows：{summary['capacity_rows']}
- operation constraint rows：{summary['operation_constraint_rows']}

## 负荷数据口径

{format_markdown_table(load_rows, ['feeder_group', 'slot_count', 'total_load_mean_kw', 'total_load_peak_kw', 'slot_semantics'], max_rows=10)}

## task snapshot / candidate bundle 索引

{format_markdown_table(task_index_rows, ['feeder_group', 'seed', 'planned_task_count', 'task_snapshot_sha', 'candidate_bundle_sha', 'snapshot_path', 'candidate_bundle_path'], max_rows=18)}

## candidate bundle 摘要

{format_markdown_table(candidate_rows, ['feeder_group', 'seed', 'task_id', 'candidate_count', 'unique_start_slot_count', 'unique_transfer_idx_count', 'transfer_indices'], max_rows=18)}

## readiness

{format_markdown_table(readiness_rows, ['artifact', 'status', 'row_count', 'claim_boundary'], max_rows=20)}

## 和 402 完整做法的一致性

1. 负荷读取与低负荷时段选择沿用 `loads.json/p_active_profiles`。
2. 任务快照由 402 benchmark 的同一函数生成，不再手工挑线。
3. 候选包由 402 benchmark 的同一函数生成，包含 start_slot、transfer_idx、skip candidate。
4. SHA 会随 snapshot / bundle 落盘，用于保证 paired benchmark 中不同方法共享同一任务和候选。
5. LLM 微调/样本库仍需 full physics 标签，不能直接拿自制表当训练标签。

## 下一步

1. 用真实或确认后的检修任务替换当前 proxy task ledger。
2. 用设备台账替换 `network.max_i_ka` 导出的容量 v0。
3. 用调度规程/操作票规则替换 operation constraints v0。
4. 对生成的 candidate bundle 跑 full physics，构造 candidate/pair labels。
5. 若需要实际馈线 LLM 微调，按 402 的 sample bank 流程重新生成 single candidate bank 与 pair bank。

输出目录：`{output_dir}`
"""


def main() -> None:
    args = parse_args()
    converted_root = Path(args.converted_root)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "reports" / f"actual_feeder_402_standard_preparation_{timestamp}"

    snapshot_dir = output_dir / "snapshots"
    table_dir = output_dir / "tables"
    standard_dir = output_dir / "standard"

    reference = load_402_reference_summary()
    write_text(standard_dir / "402_standard_recipe.md", build_standard_recipe_markdown(reference))

    load_rows: List[Dict[str, Any]] = []
    task_index_rows: List[Dict[str, Any]] = []
    task_ledger_rows: List[Dict[str, Any]] = []
    candidate_summary_rows: List[Dict[str, Any]] = []
    capacity_rows: List[Dict[str, Any]] = []
    operation_constraint_rows: List[Dict[str, Any]] = []
    readiness_rows: List[Dict[str, Any]] = []
    generation_errors: List[Dict[str, Any]] = []

    for group in args.pilot_groups:
        group_dir = converted_root / group
        if not group_dir.exists():
            generation_errors.append({"feeder_group": group, "stage": "group_exists", "error": "missing converted bundle"})
            continue

        load_rows.append(summarize_loads(group, group_dir))
        group_capacity_rows = build_capacity_rows(group, group_dir)
        group_constraint_rows = build_operation_constraint_rows(group, group_dir)
        capacity_rows.extend(group_capacity_rows)
        operation_constraint_rows.extend(group_constraint_rows)

        for seed in args.seeds:
            try:
                snapshot, metadata = build_proxy_task_snapshot(
                    data_dir=str(group_dir),
                    system_name=group,
                    seed=int(seed),
                    eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                    planning_horizon_days=TARGET_HORIZON_DAYS,
                )
                bundle = build_candidate_bundle(
                    task_snapshot=snapshot,
                    data_dir=str(group_dir),
                    eval_window_days=DEFAULT_EVAL_WINDOW_DAYS,
                    planning_horizon_days=TARGET_HORIZON_DAYS,
                    planning_start_date=metadata["planning_start_date"],
                    candidate_policy=args.candidate_policy,
                )
                snapshot_sha = sha256_of(snapshot)
                bundle_sha = sha256_of(bundle)

                snapshot_path = snapshot_dir / f"{group}_seed{seed}_task_snapshot.json"
                bundle_path = snapshot_dir / f"{group}_seed{seed}_candidate_bundle.json"
                write_json(
                    snapshot_path,
                    {
                        "schema": "402_standard_proxy_task_snapshot_v1",
                        "feeder_group": group,
                        "seed": seed,
                        "seed_split": seed_split(seed),
                        "task_snapshot_sha": snapshot_sha,
                        "metadata": metadata,
                        "tasks": snapshot,
                    },
                )
                write_json(
                    bundle_path,
                    {
                        "schema": "402_standard_candidate_bundle_v1",
                        "feeder_group": group,
                        "seed": seed,
                        "seed_split": seed_split(seed),
                        "candidate_bundle_sha": bundle_sha,
                        "task_snapshot_sha": snapshot_sha,
                        "candidate_bundle": bundle,
                    },
                )
                total_candidates = sum(len(v) for v in bundle.get("candidates_by_task", {}).values())
                task_index_rows.append(
                    {
                        "feeder_group": group,
                        "seed": seed,
                        "seed_split": seed_split(seed),
                        "planned_task_count": len(snapshot),
                        "total_candidate_count": total_candidates,
                        "task_snapshot_sha": snapshot_sha,
                        "candidate_bundle_sha": bundle_sha,
                        "snapshot_path": str(snapshot_path),
                        "candidate_bundle_path": str(bundle_path),
                        "task_snapshot_source": TASK_SNAPSHOT_SOURCE,
                        "candidate_bundle_source": CANDIDATE_BUNDLE_SOURCE,
                    }
                )
                task_ledger_rows.extend(task_to_ledger_rows(snapshot, group, seed, snapshot_sha, bundle_sha))
                candidate_summary_rows.extend(summarize_candidate_bundle(bundle, group, seed, bundle_sha))
            except Exception as exc:
                generation_errors.append({"feeder_group": group, "seed": seed, "stage": "task_candidate_generation", "error": repr(exc)})

        readiness_rows.extend(
            [
                {
                    "artifact": f"{group}:load_profile",
                    "status": "generated_from_converted_bundle" if load_rows else "unknown",
                    "row_count": 1,
                    "claim_boundary": "converted load profile; not real forecast replay",
                },
                {
                    "artifact": f"{group}:capacity_overlay_v0",
                    "status": "generated",
                    "row_count": len(group_capacity_rows),
                    "claim_boundary": "editable overlay from network.max_i_ka; replace with verified ledger",
                },
                {
                    "artifact": f"{group}:operation_constraints_overlay_v0",
                    "status": "generated",
                    "row_count": len(group_constraint_rows),
                    "claim_boundary": "editable rule overlay; not approved switching instruction",
                },
            ]
        )

    sample_plan_rows = build_llm_sample_preparation_plan(task_ledger_rows, candidate_summary_rows)

    task_index_fields = [
        "feeder_group",
        "seed",
        "seed_split",
        "planned_task_count",
        "total_candidate_count",
        "task_snapshot_sha",
        "candidate_bundle_sha",
        "snapshot_path",
        "candidate_bundle_path",
        "task_snapshot_source",
        "candidate_bundle_source",
    ]
    task_ledger_fields = [
        "feeder_group",
        "seed",
        "seed_split",
        "task_snapshot_sha",
        "candidate_bundle_sha",
        "task_id",
        "task_type",
        "target_equipment",
        "equipment_type",
        "fixed_duration_h",
        "priority",
        "start_time",
        "proxy_source_slot",
        "allowed_start_window",
        "can_skip_current_window",
        "maintenance_type",
        "planned_date_range",
        "transfer_option_count",
        "data_source",
        "anonymized_flag",
        "claim_boundary",
    ]
    candidate_fields = [
        "feeder_group",
        "seed",
        "seed_split",
        "task_id",
        "candidate_bundle_sha",
        "candidate_count",
        "non_skip_candidate_count",
        "skip_candidate_count",
        "unique_start_slot_count",
        "unique_transfer_idx_count",
        "min_start_slot",
        "max_start_slot",
        "transfer_indices",
        "candidate_policy",
        "candidate_source",
    ]
    capacity_fields = [
        "feeder_group",
        "equipment_id",
        "equipment_name",
        "equipment_type",
        "from_bus",
        "to_bus",
        "rated_current_ka",
        "rated_capacity_mva",
        "emergency_current_ka",
        "emergency_capacity_mva",
        "voltage_level",
        "normal_status",
        "is_tie_line",
        "data_source",
        "confidence_level",
        "editable_note",
    ]
    constraint_fields = [
        "feeder_group",
        "constraint_id",
        "constraint_type",
        "involved_equipment",
        "forbidden_combination",
        "required_sequence",
        "important_load_constraint",
        "transfer_limit",
        "operator_note",
        "data_source",
        "confidence_level",
    ]
    load_fields = [
        "feeder_group",
        "load_source",
        "slot_semantics",
        "p_profile_count",
        "q_profile_count",
        "slot_count",
        "total_load_mean_kw",
        "total_load_peak_kw",
        "claim_boundary",
    ]
    sample_plan_fields = [
        "feeder_group",
        "seed",
        "seed_split",
        "task_count",
        "candidate_count",
        "next_step_1",
        "next_step_2",
        "next_step_3",
        "next_step_4",
        "claim_boundary",
    ]

    write_csv(table_dir / "task_snapshot_index.csv", task_index_rows, task_index_fields)
    write_csv(table_dir / "task_ledger_402_standard.csv", task_ledger_rows, task_ledger_fields)
    write_csv(table_dir / "candidate_bundle_402_standard_summary.csv", candidate_summary_rows, candidate_fields)
    write_csv(table_dir / "load_profile_402_standard_summary.csv", load_rows, load_fields)
    write_csv(table_dir / "capacity_table_402_standard_v0.csv", capacity_rows, capacity_fields)
    write_csv(table_dir / "operation_constraints_402_standard_v0.csv", operation_constraint_rows, constraint_fields)
    write_csv(table_dir / "llm_sample_preparation_plan.csv", sample_plan_rows, sample_plan_fields)
    write_csv(table_dir / "generation_errors.csv", generation_errors, ["feeder_group", "seed", "stage", "error"])

    maybe_write_xlsx(table_dir / "task_ledger_402_standard.xlsx", task_ledger_rows, task_ledger_fields)
    maybe_write_xlsx(table_dir / "capacity_table_402_standard_v0.xlsx", capacity_rows, capacity_fields)
    maybe_write_xlsx(table_dir / "operation_constraints_402_standard_v0.xlsx", operation_constraint_rows, constraint_fields)
    maybe_write_xlsx(table_dir / "llm_sample_preparation_plan.xlsx", sample_plan_rows, sample_plan_fields)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "pilot_groups": list(args.pilot_groups),
        "seeds": list(args.seeds),
        "candidate_policy": args.candidate_policy,
        "task_snapshot_count": len(task_index_rows),
        "candidate_bundle_count": len(task_index_rows),
        "task_ledger_rows": len(task_ledger_rows),
        "candidate_summary_rows": len(candidate_summary_rows),
        "capacity_rows": len(capacity_rows),
        "operation_constraint_rows": len(operation_constraint_rows),
        "generation_error_count": len(generation_errors),
        "claim_boundary": CLAIM_BOUNDARY,
        "standard_reference": {
            "task_snapshot_function": "run_method_effectiveness_benchmark.build_proxy_task_snapshot",
            "candidate_bundle_function": "run_method_effectiveness_benchmark.build_candidate_bundle",
            "load_conversion_function": "utils.feeder_group_bundle.convert_feeder_group_to_bundle",
            "llm_sample_bank_summary": reference.get("sample_bank_summary_path"),
            "plan_preference_summary": reference.get("plan_preference_summary_path"),
        },
    }
    write_json(output_dir / "402_standard_preparation_summary.json", summary)
    write_json(output_dir / "402_reference_summary.json", reference)
    write_text(
        output_dir / "402_standard_preparation_report.md",
        build_report(output_dir, summary, load_rows, task_index_rows, candidate_summary_rows, readiness_rows),
    )
    print(f"[OK] 402-standard actual pilot preparation written to {output_dir}")


if __name__ == "__main__":
    main()
