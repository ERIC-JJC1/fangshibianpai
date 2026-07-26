#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit actual-feeder pilot readiness and real forecast-error replay assets.

This script is intentionally non-experimental: it does not run planners, does
not generate proxy results, and does not claim engineering effectiveness.  It
checks whether the repository has the data required for an actual-feeder
offline pilot and for replacing synthetic forecast uncertainty with real
forecast-vs-actual replay data.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent

DEFAULT_PILOT_GROUPS = ["馈线组29", "馈线组37", "馈线组28"]
REQUIRED_CONVERTED_FILES = [
    "network.json",
    "feeders.json",
    "loads.json",
    "inter_feeder_switch_map.json",
    "conversion_summary.json",
]
REQUIRED_RAW_FILES = [
    "branch.xlsx",
    "branch原始表.xlsx",
    "branch总表.xlsx",
    "load_P.xlsx",
    "load_Q.xlsx",
    "switch.xlsx",
    "Initial_state_close_switch.xlsx",
    "联络线数据表.xlsx",
    "联络线支路序号表.xlsx",
    "馈线数据表.xlsx",
    "节点对照表.xlsx",
    "支路对照表.xlsx",
]


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.append(list(fieldnames))
    for row in rows:
        ws.append([row.get(name, "") for name in fieldnames])
    wb.save(path)
    return True


def excel_shape(path: Path) -> Dict[str, Any]:
    result = {
        "exists": path.exists(),
        "rows": "",
        "columns": "",
        "header": "",
        "readable": False,
    }
    if not path.exists():
        return result
    try:
        from openpyxl import load_workbook  # type: ignore
    except Exception:
        return result
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        header_values = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), ())
        result.update(
            {
                "rows": ws.max_row,
                "columns": ws.max_column,
                "header": ";".join(str(v) for v in header_values if v is not None)[:300],
                "readable": True,
            }
        )
        wb.close()
    except Exception as exc:
        result["header"] = f"read_error={exc}"
    return result


def bool_text(value: bool) -> str:
    return "yes" if value else "no"


def feeder_names(raw_dir: Path, summary: Dict[str, Any]) -> str:
    names = summary.get("feeder_names")
    if isinstance(names, list) and names:
        return ";".join(str(name) for name in names)
    return ";".join(path.stem.replace("branch_", "", 1) for path in sorted(raw_dir.glob("branch_F*.xlsx")))


def search_candidate_assets(root: Path) -> Dict[str, List[str]]:
    """Search only project data/code/report metadata names, not venv packages."""
    buckets = {
        "raw_or_actual_load": [],
        "real_forecast_candidate": [],
        "synthetic_forecast_outputs": [],
        "task_candidate_assets": [],
    }
    for base in [root / "data", root / "DN_Maintenance", root / "reports"]:
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            text = str(path)
            if "/venv/" in text or "__pycache__" in text:
                continue
            if "actual_feeder_pilot_readiness_replay_" in text or "real_feeder_parallel_next_" in text:
                continue
            name = path.name.lower()
            full = text.lower()
            if name in {"load_p.xlsx", "load_q.xlsx", "loads.json"}:
                buckets["raw_or_actual_load"].append(str(path))
            if any(token in text for token in ["预测", "forecast"]) and path.suffix.lower() in {".xlsx", ".csv", ".json", ".md"}:
                if "rolling_" in full or "synthetic" in full or "forecast_loads" in full or "reports/" in full:
                    buckets["synthetic_forecast_outputs"].append(str(path))
                else:
                    buckets["real_forecast_candidate"].append(str(path))
            if any(token in full for token in ["task_snapshot", "candidate_bundle", "task_library"]):
                buckets["task_candidate_assets"].append(str(path))
    for key in buckets:
        buckets[key] = sorted(buckets[key])[:500]
    return buckets


@dataclass
class PilotAudit:
    feeder_group: str
    row: Dict[str, Any]
    schema_rows: List[Dict[str, Any]]
    forecast_row: Dict[str, Any]


def audit_pilot_group(raw_root: Path, converted_root: Path, group: str) -> PilotAudit:
    raw_dir = raw_root / group
    converted_dir = converted_root / group
    summary = read_json(converted_dir / "conversion_summary.json", {})
    load_json = read_json(converted_dir / "loads.json", {})
    tie_map = read_json(converted_dir / "inter_feeder_switch_map.json", {})

    missing_raw = [name for name in REQUIRED_RAW_FILES if not (raw_dir / name).exists()]
    missing_converted = [name for name in REQUIRED_CONVERTED_FILES if not (converted_dir / name).exists()]
    load_p_shape = excel_shape(raw_dir / "load_P.xlsx")
    load_q_shape = excel_shape(raw_dir / "load_Q.xlsx")
    branch_shape = excel_shape(raw_dir / "branch.xlsx")
    switch_shape = excel_shape(raw_dir / "switch.xlsx")
    tie_shape = excel_shape(raw_dir / "联络线数据表.xlsx")

    has_topology = raw_dir.exists() and (raw_dir / "branch.xlsx").exists() and (converted_dir / "network.json").exists()
    has_load = (raw_dir / "load_P.xlsx").exists() and (raw_dir / "load_Q.xlsx").exists() and bool(load_json)
    has_switch = (raw_dir / "switch.xlsx").exists() and (converted_dir / "inter_feeder_switch_map.json").exists()
    has_tie = bool(tie_map) and int(summary.get("tie_link_count", 0) or 0) > 0
    has_capacity = False
    has_actual_task_ledger = False
    has_operation_constraints = False
    has_provenance_doc = False

    proxy_ready = has_topology and has_load and has_switch and not missing_converted
    if proxy_ready and has_tie:
        proxy_pipeline_readiness = "ready_for_converted_proxy_pipeline"
    elif proxy_ready:
        proxy_pipeline_readiness = "nearly_ready_for_converted_proxy_pipeline_transfer_limited"
    else:
        proxy_pipeline_readiness = "not_ready_for_current_pipeline"

    missing_fields = []
    if not has_capacity:
        missing_fields.append("verified_line_or_transformer_capacity")
    if not has_actual_task_ledger:
        missing_fields.append("actual_maintenance_task_ledger")
    if not has_operation_constraints:
        missing_fields.append("operation_constraints_or_approved_switching_rules")
    if not has_provenance_doc:
        missing_fields.append("external_provenance_or_anonymization_document")
    if not has_tie:
        missing_fields.append("usable_transfer_options")
    if missing_raw:
        missing_fields.append("raw_files:" + ";".join(missing_raw))
    if missing_converted:
        missing_fields.append("converted_files:" + ";".join(missing_converted))

    actual_pilot_readiness = "needs_data_completion"
    if not proxy_ready:
        actual_pilot_readiness = "needs_conversion"
    if len(missing_fields) >= 5:
        actual_pilot_readiness = "needs_data_completion"

    row = {
        "feeder_group": group,
        "feeder_names": feeder_names(raw_dir, summary),
        "raw_source": str(raw_dir),
        "converted_source": str(converted_dir),
        "raw_exists": bool_text(raw_dir.exists()),
        "converted_exists": bool_text(converted_dir.exists()),
        "bus_count": summary.get("bus_count", ""),
        "line_count": summary.get("line_count", ""),
        "switch_count": summary.get("switch_count", ""),
        "load_count": summary.get("load_count", ""),
        "feeder_count": summary.get("feeder_count", ""),
        "tie_link_count": summary.get("tie_link_count", ""),
        "contains_topology": bool_text(has_topology),
        "contains_load": bool_text(has_load),
        "contains_switch": bool_text(has_switch),
        "contains_tie": bool_text(has_tie),
        "contains_capacity": bool_text(has_capacity),
        "contains_tasks": bool_text(has_actual_task_ledger),
        "contains_operation_constraints": bool_text(has_operation_constraints),
        "contains_provenance_doc": bool_text(has_provenance_doc),
        "load_p_rows": load_p_shape["rows"],
        "load_p_columns": load_p_shape["columns"],
        "load_q_rows": load_q_shape["rows"],
        "load_q_columns": load_q_shape["columns"],
        "branch_rows": branch_shape["rows"],
        "branch_columns": branch_shape["columns"],
        "switch_rows": switch_shape["rows"],
        "switch_columns": switch_shape["columns"],
        "tie_rows": tie_shape["rows"],
        "tie_columns": tie_shape["columns"],
        "proxy_pipeline_readiness": proxy_pipeline_readiness,
        "actual_engineering_pilot_readiness": actual_pilot_readiness,
        "missing_fields": ";".join(missing_fields),
        "recommended_action": "补齐实际任务台账、容量、操作约束和 provenance 后，再进入 actual feeder offline pilot",
    }

    schema_checks = [
        ("topology", has_topology, "branch.xlsx + network.json"),
        ("switch_and_tie", has_switch and has_tie, "switch.xlsx + inter_feeder_switch_map.json + 联络线数据表.xlsx"),
        ("load_profile", has_load, "load_P.xlsx/load_Q.xlsx + loads.json"),
        ("line_transformer_capacity", has_capacity, "需要台账容量或热稳定限值，不能只依赖 converter 默认值"),
        ("important_load", False, "当前未发现重要用户/重要负荷字段"),
        ("fixed_duration_maintenance_tasks", has_actual_task_ledger, "需要实际检修任务台账；当前实验任务为 proxy/generated"),
        ("transfer_options", has_tie, "由联络线/开关枚举可形成候选，但仍需实际可操作约束校验"),
        ("operation_constraints", has_operation_constraints, "需要操作约束/禁止组合/审批运行方式"),
        ("power_flow_model", proxy_ready, "converted network 可用于当前 full physics 工具，但工程参数仍需核验"),
        ("full_physics_fields", proxy_ready and has_capacity, "拓扑和负荷已具备，容量/限值需补齐后才能称工程校核"),
    ]
    schema_rows = [
        {
            "feeder_group": group,
            "schema_item": item,
            "available": bool_text(ok),
            "readiness": "ready" if ok else "missing_or_needs_verification",
            "evidence_or_gap": note,
        }
        for item, ok, note in schema_checks
    ]

    forecast_row = {
        "feeder_group": group,
        "actual_load_replay_available": bool_text(has_load),
        "actual_load_source": f"{raw_dir / 'load_P.xlsx'}; {raw_dir / 'load_Q.xlsx'}",
        "real_forecast_15d_available": "no",
        "real_forecast_7d_available": "no",
        "real_forecast_3d_available": "no",
        "paired_forecast_actual_ready": "no",
        "current_rolling_forecast_status": "synthetic_forecast_uncertainty_only",
        "readiness": "needs_real_forecast_data",
        "missing_fields": "forecast_issue_time;forecast_horizon_days;forecast_P/Q;actual_P/Q_same_timestamp;weather_or_calendar_tag_optional",
        "recommended_action": "提供按同一时间戳对齐的 15d/7d/3d 预测负荷与实际负荷回放表",
    }
    return PilotAudit(group, row, schema_rows, forecast_row)


def build_inventory_rows(raw_root: Path, converted_root: Path, assets: Dict[str, List[str]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    raw_groups = sorted(p.name for p in raw_root.glob("馈线组*") if p.is_dir())
    converted_groups = sorted(p.name for p in converted_root.glob("馈线组*") if p.is_dir())
    rows.append(
        {
            "dataset_path": str(raw_root),
            "data_type": "raw_excel_feeder_group_bundle",
            "feeder_name_or_id": f"{len(raw_groups)} feeder groups",
            "format": "xlsx directory bundle",
            "contains_topology": "yes",
            "contains_load": "yes",
            "contains_switch": "yes",
            "contains_tie": "yes",
            "contains_capacity": "partial_or_unverified",
            "contains_tasks": "no",
            "contains_operation_constraints": "no",
            "contains_real_forecast": "no",
            "usable_for_current_pipeline": "yes_for_conversion_and_proxy_pipeline; not enough for engineering pilot",
        }
    )
    rows.append(
        {
            "dataset_path": str(converted_root),
            "data_type": "converted_simplified_feeder_schema",
            "feeder_name_or_id": f"{len(converted_groups)} feeder groups",
            "format": "json directory bundle",
            "contains_topology": "yes",
            "contains_load": "yes",
            "contains_switch": "yes",
            "contains_tie": "yes",
            "contains_capacity": "converter_default_or_unverified",
            "contains_tasks": "generated_proxy_only",
            "contains_operation_constraints": "no",
            "contains_real_forecast": "no",
            "usable_for_current_pipeline": "yes_for_converted_controlled_validation; not actual engineering validation",
        }
    )
    rows.append(
        {
            "dataset_path": str(PROJECT_ROOT / "DN_Maintenance" / "task_library.json"),
            "data_type": "proxy_task_library",
            "feeder_name_or_id": "402 / converted proxy tasks",
            "format": "json",
            "contains_topology": "no",
            "contains_load": "no",
            "contains_switch": "no",
            "contains_tie": "no",
            "contains_capacity": "no",
            "contains_tasks": "proxy_generated",
            "contains_operation_constraints": "no",
            "contains_real_forecast": "no",
            "usable_for_current_pipeline": "yes_for_proxy_benchmark; not actual task ledger",
        }
    )
    if assets["synthetic_forecast_outputs"]:
        rows.append(
            {
                "dataset_path": "reports/rolling_*/*forecast*",
                "data_type": "synthetic_forecast_uncertainty_outputs",
                "feeder_name_or_id": f"{len(assets['synthetic_forecast_outputs'])} files sampled/indexed",
                "format": "json/csv/md",
                "contains_topology": "no",
                "contains_load": "synthetic_forecast_loads",
                "contains_switch": "no",
                "contains_tie": "no",
                "contains_capacity": "no",
                "contains_tasks": "no",
                "contains_operation_constraints": "no",
                "contains_real_forecast": "no",
                "usable_for_current_pipeline": "yes_for_mechanism_debug; not real forecast replay",
            }
        )
    if assets["real_forecast_candidate"]:
        rows.append(
            {
                "dataset_path": ";".join(assets["real_forecast_candidate"][:5]),
                "data_type": "possible_real_forecast_candidate",
                "feeder_name_or_id": "unknown",
                "format": "mixed",
                "contains_topology": "unknown",
                "contains_load": "unknown",
                "contains_switch": "unknown",
                "contains_tie": "unknown",
                "contains_capacity": "unknown",
                "contains_tasks": "unknown",
                "contains_operation_constraints": "unknown",
                "contains_real_forecast": "unknown",
                "usable_for_current_pipeline": "requires_manual_review",
            }
        )
    return rows


def build_forecast_inventory_rows(assets: Dict[str, List[str]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in assets["raw_or_actual_load"][:80]:
        rows.append(
            {
                "asset_category": "actual_like_load_profile",
                "path": path,
                "source_type": "raw_or_converted_load",
                "usable_for_actual_load_replay": "yes",
                "usable_for_real_forecast_error": "no_without_forecast_pair",
                "notes": "可作为 actual_load_replay 或负荷回放基础，但没有 forecast_issue_time 和 forecast 值，不能单独计算真实预测误差。",
            }
        )
    for path in assets["synthetic_forecast_outputs"][:120]:
        rows.append(
            {
                "asset_category": "synthetic_forecast_output",
                "path": path,
                "source_type": "synthetic_forecast_uncertainty",
                "usable_for_actual_load_replay": "no",
                "usable_for_real_forecast_error": "no",
                "notes": "来自 rolling benchmark 的合成预测扰动输出，可用于机制验证，不能写成真实 forecast replay。",
            }
        )
    for path in assets["real_forecast_candidate"][:80]:
        rows.append(
            {
                "asset_category": "possible_real_forecast_candidate",
                "path": path,
                "source_type": "unknown",
                "usable_for_actual_load_replay": "unknown",
                "usable_for_real_forecast_error": "requires_manual_review",
                "notes": "文件名可能包含 forecast/预测，但脚本未能确认其为成对真实预测-实际回放数据。",
            }
        )
    if not assets["real_forecast_candidate"]:
        rows.append(
            {
                "asset_category": "real_forecast_candidate",
                "path": "",
                "source_type": "not_found",
                "usable_for_actual_load_replay": "no",
                "usable_for_real_forecast_error": "no",
                "notes": "未在 data/DN_Maintenance/reports 的非 venv 文件中发现可确认的真实 forecast-vs-actual 成对数据。",
            }
        )
    return rows


def write_templates(output_dir: Path) -> List[str]:
    template_dir = output_dir / "templates"
    generated: List[str] = []
    templates = [
        (
            "actual_task_ledger_template",
            [
                "task_id",
                "feeder_id",
                "target_equipment",
                "equipment_type",
                "fixed_duration_h",
                "priority",
                "allowed_start_window",
                "can_skip_current_window",
                "maintenance_type",
                "planned_date_range",
                "data_source",
                "anonymized_flag",
            ],
            [
                {
                    "task_id": "T001",
                    "feeder_id": "馈线组29/F15区府线",
                    "target_equipment": "LINE_OR_SWITCH_ID",
                    "equipment_type": "line|switch|transformer",
                    "fixed_duration_h": 4,
                    "priority": "1",
                    "allowed_start_window": "2026-06-01 08:00~2026-06-15 18:00",
                    "can_skip_current_window": "true|false",
                    "maintenance_type": "planned|urgent|inspection",
                    "planned_date_range": "2026-06-01~2026-06-30",
                    "data_source": "actual_work_order_ledger",
                    "anonymized_flag": "true|false",
                }
            ],
        ),
        (
            "equipment_capacity_template",
            [
                "feeder_id",
                "equipment_id",
                "equipment_type",
                "rated_capacity",
                "emergency_capacity",
                "voltage_level",
                "thermal_limit",
                "normal_status",
                "data_source",
                "confidence_level",
            ],
            [
                {
                    "feeder_id": "馈线组29/F15区府线",
                    "equipment_id": "LINE_OR_TRANSFORMER_ID",
                    "equipment_type": "line|transformer|switch",
                    "rated_capacity": "",
                    "emergency_capacity": "",
                    "voltage_level": "10kV",
                    "thermal_limit": "",
                    "normal_status": "closed|open|energized",
                    "data_source": "equipment_asset_ledger",
                    "confidence_level": "high|medium|low",
                }
            ],
        ),
        (
            "operation_constraints_template",
            [
                "feeder_id",
                "constraint_id",
                "constraint_type",
                "involved_equipment",
                "forbidden_combination",
                "required_sequence",
                "important_load_constraint",
                "transfer_limit",
                "operator_note",
                "data_source",
            ],
            [
                {
                    "feeder_id": "馈线组29/F15区府线",
                    "constraint_id": "C001",
                    "constraint_type": "forbidden_switch_combo|sequence|important_load|transfer_limit",
                    "involved_equipment": "SWITCH_A;SWITCH_B",
                    "forbidden_combination": "",
                    "required_sequence": "",
                    "important_load_constraint": "",
                    "transfer_limit": "",
                    "operator_note": "",
                    "data_source": "operation_rulebook_or_approved_switching_plan",
                }
            ],
        ),
        (
            "forecast_actual_replay_template",
            [
                "feeder_id",
                "timestamp",
                "forecast_issue_time",
                "forecast_horizon_days",
                "forecast_load_p",
                "forecast_load_q",
                "actual_load_p",
                "actual_load_q",
                "forecast_source",
                "actual_source",
                "weather_tag",
                "holiday_tag",
                "anonymized_flag",
            ],
            [
                {
                    "feeder_id": "馈线组29/F15区府线",
                    "timestamp": "2026-06-10 09:00",
                    "forecast_issue_time": "2026-05-26 09:00",
                    "forecast_horizon_days": 15,
                    "forecast_load_p": "",
                    "forecast_load_q": "",
                    "actual_load_p": "",
                    "actual_load_q": "",
                    "forecast_source": "dispatch_forecast_system",
                    "actual_source": "metering_or_scada_history",
                    "weather_tag": "",
                    "holiday_tag": "",
                    "anonymized_flag": "true|false",
                }
            ],
        ),
    ]
    for name, fieldnames, rows in templates:
        csv_path = template_dir / f"{name}.csv"
        write_csv(csv_path, rows, fieldnames)
        generated.append(str(csv_path))
        xlsx_path = template_dir / f"{name}.xlsx"
        if maybe_write_xlsx(xlsx_path, rows, fieldnames):
            generated.append(str(xlsx_path))
    return generated


def markdown_table(rows: Sequence[Dict[str, Any]], columns: Sequence[str]) -> str:
    if not rows:
        return "_无记录_"
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(col, "")).replace("\n", " ") for col in columns) + " |")
    return "\n".join([header, sep, *body])


def write_reports(
    output_dir: Path,
    audits: Sequence[PilotAudit],
    inventory_rows: Sequence[Dict[str, Any]],
    assets: Dict[str, List[str]],
    generated_templates: Sequence[str],
) -> Dict[str, Any]:
    preflight_rows = [a.row for a in audits]
    schema_rows = [row for audit in audits for row in audit.schema_rows]
    forecast_rows = [a.forecast_row for a in audits]
    forecast_inventory_rows = build_forecast_inventory_rows(assets)

    inventory_fields = [
        "dataset_path",
        "data_type",
        "feeder_name_or_id",
        "format",
        "contains_topology",
        "contains_load",
        "contains_switch",
        "contains_tie",
        "contains_capacity",
        "contains_tasks",
        "contains_operation_constraints",
        "contains_real_forecast",
        "usable_for_current_pipeline",
    ]
    preflight_fields = list(preflight_rows[0].keys()) if preflight_rows else []
    schema_fields = ["feeder_group", "schema_item", "available", "readiness", "evidence_or_gap"]
    forecast_fields = [
        "feeder_group",
        "actual_load_replay_available",
        "actual_load_source",
        "real_forecast_15d_available",
        "real_forecast_7d_available",
        "real_forecast_3d_available",
        "paired_forecast_actual_ready",
        "current_rolling_forecast_status",
        "readiness",
        "missing_fields",
        "recommended_action",
    ]
    forecast_inventory_fields = [
        "asset_category",
        "path",
        "source_type",
        "usable_for_actual_load_replay",
        "usable_for_real_forecast_error",
        "notes",
    ]

    write_csv(output_dir / "inventory" / "actual_data_inventory.csv", inventory_rows, inventory_fields)
    write_text(
        output_dir / "inventory" / "actual_data_inventory.md",
        "\n".join(
            [
                "# 实际/原始数据资产盘点",
                "",
                "本表只说明仓库内数据资产是否具备接入条件，不等同于工程效果验证。",
                "",
                markdown_table(inventory_rows, inventory_fields),
            ]
        ),
    )
    write_csv(output_dir / "preflight" / "pilot_candidate_preflight.csv", preflight_rows, preflight_fields)
    write_text(
        output_dir / "preflight" / "pilot_candidate_preflight.md",
        "\n".join(
            [
                "# Actual feeder pilot 候选预检",
                "",
                "三条候选均具备 converted/proxy pipeline 的基本数据形态，但 actual engineering pilot 仍需补齐任务、容量、操作约束和 provenance。",
                "",
                markdown_table(
                    preflight_rows,
                    [
                        "feeder_group",
                        "feeder_names",
                        "bus_count",
                        "line_count",
                        "tie_link_count",
                        "proxy_pipeline_readiness",
                        "actual_engineering_pilot_readiness",
                        "missing_fields",
                    ],
                ),
            ]
        ),
    )
    write_csv(output_dir / "schema" / "actual_feeder_schema_readiness.csv", schema_rows, schema_fields)
    write_text(
        output_dir / "schema" / "actual_feeder_schema_readiness.md",
        "\n".join(
            [
                "# Actual feeder schema readiness",
                "",
                "当前转换数据已覆盖拓扑、负荷、开关和联络关系；工程级 pilot 的主要缺口是容量、实际任务、操作约束和 provenance。",
                "",
                markdown_table(schema_rows, schema_fields),
            ]
        ),
    )
    forecast_schema = {
        "purpose": "real forecast error replay input schema",
        "required_granularity": "time-aligned feeder or bus/load level forecast and actual replay",
        "required_fields": [
            "feeder_id",
            "timestamp",
            "forecast_issue_time",
            "forecast_horizon_days",
            "forecast_load_p",
            "forecast_load_q",
            "actual_load_p",
            "actual_load_q",
            "forecast_source",
            "actual_source",
        ],
        "optional_fields": ["weather_tag", "holiday_tag", "temperature", "load_type", "anonymized_flag"],
        "required_horizons": [15, 7, 3],
        "current_status": "not found in repository; existing rolling forecast files are synthetic forecast uncertainty",
    }
    write_json(output_dir / "schema" / "forecast_replay_schema.json", forecast_schema)
    write_text(
        output_dir / "schema" / "forecast_replay_schema.md",
        "\n".join(
            [
                "# 真实预测误差 replay schema",
                "",
                "真实预测误差 replay 需要同一馈线、同一时间戳下的预测值和实际回放值成对出现。只有 actual load 没有 forecast issue record，不能计算真实预测误差。",
                "",
                "必需字段：",
                "",
                "- feeder_id",
                "- timestamp",
                "- forecast_issue_time",
                "- forecast_horizon_days: 15 / 7 / 3",
                "- forecast_load_p / forecast_load_q",
                "- actual_load_p / actual_load_q",
                "- forecast_source / actual_source",
            ]
        ),
    )
    write_csv(output_dir / "forecast_replay" / "forecast_error_replay_readiness.csv", forecast_rows, forecast_fields)
    write_csv(output_dir / "forecast_replay" / "forecast_replay_inventory.csv", forecast_inventory_rows, forecast_inventory_fields)
    write_text(
        output_dir / "forecast_replay" / "forecast_replay_inventory.md",
        "\n".join(
            [
                "# Forecast / actual replay 资产索引",
                "",
                "本索引用于区分 raw actual-like load、rolling 合成预测输出和可能的真实预测文件。当前未发现可直接用于真实预测误差 replay 的成对 forecast-vs-actual 数据。",
                "",
                markdown_table(forecast_inventory_rows[:80], forecast_inventory_fields),
                "",
                f"_完整 CSV 行数：{len(forecast_inventory_rows)}_",
            ]
        ),
    )
    write_text(
        output_dir / "forecast_replay" / "forecast_error_replay_readiness.md",
        "\n".join(
            [
                "# 真实预测误差 replay readiness",
                "",
                "结论：仓库中可以找到 actual-like load profile，但未找到 15d/7d/3d 真实预测值与实际值的成对 replay 数据。现有 rolling forecast 输出属于 synthetic forecast uncertainty。",
                "",
                markdown_table(forecast_rows, forecast_fields),
            ]
        ),
    )
    gap_rows = [
        {
            "gap_item": "actual_maintenance_task_ledger",
            "required_for": "actual feeder offline pilot",
            "current_status": "missing",
            "why_it_matters": "否则只能生成 proxy task snapshot，不能代表真实检修任务",
            "owner_input_needed": "实际检修任务台账，含设备、窗口、固定工期、优先级",
        },
        {
            "gap_item": "verified_equipment_capacity",
            "required_for": "full physics engineering credibility",
            "current_status": "missing_or_unverified",
            "why_it_matters": "overload/max_loading 需要可信热稳定/容量上限",
            "owner_input_needed": "线路/变压器额定容量、应急容量、热限值",
        },
        {
            "gap_item": "operation_constraints",
            "required_for": "approved transfer and switching feasibility",
            "current_status": "missing",
            "why_it_matters": "枚举出的转供候选不等于实际可操作方案",
            "owner_input_needed": "禁止组合、操作顺序、重要负荷、转供限制、已审批方案",
        },
        {
            "gap_item": "real_forecast_actual_pairs",
            "required_for": "real forecast error replay",
            "current_status": "missing",
            "why_it_matters": "没有成对预测/实际数据就不能证明真实预测误差下的 rolling 效果",
            "owner_input_needed": "15d/7d/3d 预测负荷与实际回放负荷，按时间戳对齐",
        },
        {
            "gap_item": "provenance_or_anonymization_doc",
            "required_for": "claim boundary",
            "current_status": "missing",
            "why_it_matters": "不能把 converted feeder 直接称为实际工程验证",
            "owner_input_needed": "数据来源、脱敏说明、字段映射说明",
        },
    ]
    write_csv(
        output_dir / "forecast_replay" / "real_forecast_gap_list.csv",
        gap_rows,
        ["gap_item", "required_for", "current_status", "why_it_matters", "owner_input_needed"],
    )

    write_text(
        output_dir / "pilot" / "actual_feeder_offline_pilot_plan.md",
        "\n".join(
            [
                "# Actual feeder offline pilot 方案",
                "",
                "## 当前判定",
                "",
                "本轮不建议直接进入正式 actual feeder offline pilot。三条候选的拓扑、负荷、开关和联络关系已经具备当前 converted/proxy pipeline 的基本形态，但缺少实际任务台账、可信容量、操作约束和 provenance。",
                "",
                "## 候选馈线",
                "",
                "- 馈线组29：普通/轻载 pilot 候选。",
                "- 馈线组37：重载 pilot 候选。",
                "- 馈线组28：转供/复杂结构 pilot 候选。",
                "",
                "## 补齐后最小 pilot",
                "",
                "只比较两组方法：",
                "",
                "1. `backbone_only`",
                "2. `backbone_plus_sidecar_softshield_v2_fixed_applicability_gate`",
                "",
                "calibrator 继续 SHADOW-ONLY；LLM/progress critic 仍只作为 safe shortlist 内 sidecar；full physics verification 作为最终物理裁判。",
                "",
                "## pilot 成功标准",
                "",
                "- 数据能转换为 current schema；",
                "- actual task snapshot 能由真实任务台账生成；",
                "- candidate bundle 能由实际可操作转供约束生成或过滤；",
                "- full physics 能收敛并落盘安全指标；",
                "- sidecar 不造成 overload / max_loading safety regression；",
                "- 所有结论标注为 offline pilot，不写成现场部署效果。",
            ]
        ),
    )
    write_text(
        output_dir / "pilot" / "real_forecast_replay_plan.md",
        "\n".join(
            [
                "# 真实预测误差 replay 方案",
                "",
                "## 当前判定",
                "",
                "仓库中未发现可直接使用的真实 15d/7d/3d forecast-vs-actual 成对数据。现有 rolling forecast 文件是 synthetic forecast uncertainty，只能用于机制验证，不能作为真实预测误差实验。",
                "",
                "## 所需数据",
                "",
                "- 同一 feeder / bus / load 点的 forecast_load_p、forecast_load_q；",
                "- 同一时间戳的 actual_load_p、actual_load_q；",
                "- forecast_issue_time，用于区分 15d、7d、3d horizon；",
                "- 预测来源和实际来源；",
                "- 可选天气、节假日、负荷类型标签。",
                "",
                "## replay 流程",
                "",
                "1. 对齐同一 feeder 的 15d / 7d / 3d forecast 与 actual load。",
                "2. 计算每个 horizon 的 MAPE / RMSE / peak-error / high-load error。",
                "3. 用真实 forecast 替换 synthetic forecast uncertainty。",
                "4. 继续使用 actual_load_replay + full physics verification 做最终安全校核。",
                "5. 报告中明确区分 real forecast replay 与 synthetic forecast benchmark。",
            ]
        ),
    )

    main_report = [
        "# Actual feeder pilot readiness / 真实预测误差 replay 审计报告",
        "",
        "## 总结",
        "",
        "本轮只做 readiness 与 replay 数据审计，不运行新的工程效果实验。结论分两部分：",
        "",
        "- actual feeder pilot readiness：三条候选馈线具备当前 converted/proxy pipeline 数据形态，但工程级 pilot 仍需补齐实际任务台账、容量、操作约束和 provenance。",
        "- 真实预测误差 replay：仓库中未发现 15d / 7d / 3d 真实预测值与 actual load 的成对数据；当前 rolling forecast 仍应标注为 synthetic forecast uncertainty。",
        "",
        "## 候选预检",
        "",
        markdown_table(
            preflight_rows,
            [
                "feeder_group",
                "feeder_names",
                "bus_count",
                "line_count",
                "tie_link_count",
                "actual_engineering_pilot_readiness",
                "missing_fields",
            ],
        ),
        "",
        "## 真实预测误差 replay 判断",
        "",
        markdown_table(
            forecast_rows,
            [
                "feeder_group",
                "actual_load_replay_available",
                "real_forecast_15d_available",
                "real_forecast_7d_available",
                "real_forecast_3d_available",
                "readiness",
            ],
        ),
        "",
        "## 不能夸大的地方",
        "",
        "- 不能把 converted/simplified feeder validation 写成 actual engineering validation。",
        "- 不能把 synthetic forecast uncertainty 写成真实负荷预测实验。",
        "- 不能把 proxy task snapshot 写成实际检修任务台账。",
        "",
        "## 下一步",
        "",
        "建议进入 B-PARTIAL-GO：继续补齐 actual feeder pilot 数据；同时准备真实 forecast replay 表。补齐后再运行 offline pilot，而不是现在直接声称工程效果。",
    ]
    write_text(output_dir / "actual_feeder_pilot_readiness_report.md", "\n".join(main_report))

    summary = {
        "scope": "actual feeder pilot readiness / real forecast error replay",
        "report_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "pilot_groups": [audit.feeder_group for audit in audits],
        "actual_engineering_pilot_decision": "B-PARTIAL-GO",
        "real_forecast_replay_decision": "REPLAY-NOT-READY",
        "converted_proxy_pipeline_ready_count": sum(1 for row in preflight_rows if row["proxy_pipeline_readiness"].startswith("ready")),
        "actual_pilot_ready_or_nearly_ready_count": 0,
        "real_forecast_pair_ready_count": 0,
        "synthetic_forecast_outputs_found": len(assets["synthetic_forecast_outputs"]),
        "real_forecast_candidate_files_found": len(assets["real_forecast_candidate"]),
        "generated_templates": [str(Path(path).relative_to(PROJECT_ROOT)) for path in generated_templates if Path(path).is_absolute() or Path(path).exists()],
        "main_missing_items": [
            "actual_maintenance_task_ledger",
            "verified_equipment_capacity",
            "operation_constraints_or_approved_switching_rules",
            "real_15d_7d_3d_forecast_actual_pairs",
            "provenance_or_anonymization_document",
        ],
        "claim_boundary": {
            "can_claim_actual_engineering_validation": False,
            "can_claim_real_forecast_benchmark": False,
            "can_run_offline_pilot_now": False,
            "can_use_current_data_for_converted_proxy_pipeline": True,
        },
    }
    write_json(output_dir / "actual_feeder_pilot_readiness_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Prepare actual feeder pilot readiness and real forecast replay audit")
    parser.add_argument("--raw-root", default=str(PROJECT_ROOT / "data" / "Data_format_conversion"))
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"actual_feeder_pilot_readiness_replay_{timestamp}"))
    parser.add_argument("--pilot-groups", nargs="*", default=DEFAULT_PILOT_GROUPS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_root = Path(args.raw_root)
    converted_root = Path(args.converted_root)

    audits = [audit_pilot_group(raw_root, converted_root, group) for group in args.pilot_groups]
    assets = search_candidate_assets(PROJECT_ROOT)
    inventory_rows = build_inventory_rows(raw_root, converted_root, assets)
    generated_templates = write_templates(output_dir)
    summary = write_reports(output_dir, audits, inventory_rows, assets, generated_templates)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
