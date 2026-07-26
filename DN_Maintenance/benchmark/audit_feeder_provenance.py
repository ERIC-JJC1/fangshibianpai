#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit feeder-group provenance and real-feeder migration readiness.

This script is intentionally read-only for data/model assets.  It inspects the
existing raw Excel feeder-group folders, converted bundles, and current planning
entrypoints, then writes a Chinese audit package under reports/.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent


CURRENT_FEEDER_GROUPS = ["馈线组29", "馈线组34", "馈线组15", "馈线组36", "馈线组31", "馈线组44", "馈线组37", "馈线组39", "馈线组42", "馈线组5"]
RAW_REQUIRED_FILES = [
    "branch.xlsx",
    "branch原始表.xlsx",
    "节点对照表.xlsx",
    "支路对照表.xlsx",
    "load_P.xlsx",
    "load_Q.xlsx",
    "switch.xlsx",
    "联络线数据表.xlsx",
    "联络线支路序号表.xlsx",
    "馈线数据表.xlsx",
    "power_source.xlsx",
    "电源节点序号.xlsx",
]
CONVERTED_REQUIRED_FILES = [
    "network.json",
    "feeders.json",
    "loads.json",
    "inter_feeder_switch_map.json",
    "conversion_summary.json",
]


def natural_sort_key(text: str) -> Tuple[object, ...]:
    parts = re.split(r"(\d+)", text)
    key: List[object] = []
    for part in parts:
        key.append(int(part) if part.isdigit() else part)
    return tuple(key)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def discover_groups(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted([path for path in root.iterdir() if path.is_dir() and path.name.startswith("馈线组")], key=lambda p: natural_sort_key(p.name))


def feeder_names_from_raw(raw_dir: Path) -> List[str]:
    return sorted([path.stem.replace("branch_", "", 1) for path in raw_dir.glob("branch_F*.xlsx")], key=natural_sort_key)


def sample_raw_evidence(raw_dir: Path) -> Dict[str, Any]:
    """Lightly inspect one Excel row without depending on pandas."""
    evidence = {
        "has_openpyxl": False,
        "branch_columns": [],
        "contains_asset_ids": False,
        "contains_chinese_equipment_names": False,
    }
    try:
        from openpyxl import load_workbook  # type: ignore
    except Exception:
        return evidence

    branch_path = raw_dir / "branch.xlsx"
    if not branch_path.exists():
        return evidence
    try:
        wb = load_workbook(branch_path, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(min_row=1, max_row=5, values_only=True))
        if rows:
            evidence["branch_columns"] = [str(value) for value in rows[0] if value is not None]
        flat_values = [str(value) for row in rows[1:] for value in row if value is not None]
        evidence["contains_asset_ids"] = any(token in value for value in flat_values for token in ("NODE_", "SWITCH_", "TRANS_", "BUSBAR_", "SEG_"))
        evidence["contains_chinese_equipment_names"] = any(("站" in value or "线" in value or "配电" in value) for value in flat_values)
        evidence["has_openpyxl"] = True
        wb.close()
    except Exception:
        return evidence
    return evidence


def summarize_loads(loads: Dict[str, Any]) -> Dict[str, float]:
    def _sum(values: Iterable[Any]) -> float:
        total = 0.0
        for value in values:
            try:
                total += float(value)
            except (TypeError, ValueError):
                continue
        return total

    return {
        "total_mean_kw": _sum(loads.get("p_active_mean") or []),
        "total_peak_kw": _sum(loads.get("p_active_peak") or []),
    }


def build_source_rows(raw_root: Path, converted_root: Path) -> List[Dict[str, Any]]:
    groups = sorted({path.name for path in discover_groups(raw_root)} | {path.name for path in discover_groups(converted_root)}, key=natural_sort_key)
    rows: List[Dict[str, Any]] = []
    for group in groups:
        raw_dir = raw_root / group
        converted_dir = converted_root / group
        summary = read_json(converted_dir / "conversion_summary.json", {})
        feeders = read_json(converted_dir / "feeders.json", {})
        loads = read_json(converted_dir / "loads.json", {})
        raw_names = feeder_names_from_raw(raw_dir) if raw_dir.exists() else []
        converted_names = summary.get("feeder_names") or feeders.get("feeder_names") or []
        missing_raw = [name for name in RAW_REQUIRED_FILES if not (raw_dir / name).exists()]
        missing_converted = [name for name in CONVERTED_REQUIRED_FILES if not (converted_dir / name).exists()]
        evidence = sample_raw_evidence(raw_dir) if raw_dir.exists() else {}
        if raw_dir.exists() and not missing_raw and summary:
            real_or_synthetic = "simplified_real_feeder"
            confidence = "medium"
            confidence_reason = "raw Excel 含真实感设备 ID/中文设备名/联络线/负荷曲线，但仓库未提供外部来源说明或脱敏说明"
        elif raw_dir.exists():
            real_or_synthetic = "unknown"
            confidence = "low"
            confidence_reason = "存在 raw 目录，但关键 raw 文件不完整或未转换"
        else:
            real_or_synthetic = "unknown"
            confidence = "low"
            confidence_reason = "缺少可追溯 raw source"
        load_stats = summarize_loads(loads if isinstance(loads, dict) else {})
        rows.append(
            {
                "feeder_group": group,
                "source_path": str(converted_dir) if converted_dir.exists() else "",
                "raw_source": str(raw_dir) if raw_dir.exists() else "",
                "converted_by": "DN_Maintenance/migrate_402_strategy_to_feeder_groups.py -> DN_Maintenance/utils/feeder_group_bundle.py::convert_feeder_group_to_bundle",
                "topology_source": "raw branch.xlsx/branch原始表.xlsx/branch_F*.xlsx/节点对照表.xlsx/支路对照表.xlsx -> converted network.json/feeders.json",
                "load_source": "raw load_P.xlsx/load_Q.xlsx -> converted loads.json",
                "transfer_source": "raw 联络线数据表.xlsx/联络线支路序号表.xlsx -> inter_feeder_switch_map.json；运行时由 get_feeder_transfer_schemes 枚举候选",
                "task_source": "proxy/generated by build_proxy_task_snapshot + generate_yantian_maintenance_tasks；不是实际检修工单台账",
                "real_or_synthetic": real_or_synthetic,
                "confidence": confidence,
                "confidence_reason": confidence_reason,
                "raw_feeder_names": "; ".join(raw_names or converted_names),
                "bus_count": summary.get("bus_count", ""),
                "line_count": summary.get("line_count", ""),
                "switch_count": summary.get("switch_count", ""),
                "load_count": summary.get("load_count", ""),
                "feeder_count": summary.get("feeder_count", ""),
                "tie_link_count": summary.get("tie_link_count", ""),
                "total_mean_kw": f"{load_stats['total_mean_kw']:.6f}",
                "total_peak_kw": f"{load_stats['total_peak_kw']:.6f}",
                "missing_raw_files": "; ".join(missing_raw),
                "missing_converted_files": "; ".join(missing_converted),
                "raw_contains_asset_ids": bool(evidence.get("contains_asset_ids")),
                "raw_contains_chinese_equipment_names": bool(evidence.get("contains_chinese_equipment_names")),
            }
        )
    return rows


def build_inventory_rows(raw_root: Path, converted_root: Path) -> List[Dict[str, Any]]:
    raw_count = len(discover_groups(raw_root))
    converted_count = len(discover_groups(converted_root))
    rows = [
        {
            "dataset_path": str(raw_root),
            "data_type": "raw_feeder_group_excel_bundle",
            "feeder_name_or_id": f"{raw_count} 个 馈线组*，每组含 branch_F*.xlsx 中的馈线名",
            "format": "xlsx directory bundle",
            "contains_topology": "yes",
            "contains_load": "yes",
            "contains_switch": "yes",
            "contains_tie": "yes",
            "contains_capacity": "partial_or_unknown",
            "contains_tasks": "no",
            "usable_for_current_pipeline": "yes_via_conversion; actual_engineering_pilot_needs_task_and_capacity_completion",
        },
        {
            "dataset_path": str(converted_root),
            "data_type": "converted_feeder_group_bundle",
            "feeder_name_or_id": f"{converted_count} 个 converted 馈线组",
            "format": "pandapower json + feeder/load/tie json",
            "contains_topology": "yes",
            "contains_load": "yes",
            "contains_switch": "yes",
            "contains_tie": "yes",
            "contains_capacity": "placeholder_default_max_i_ka",
            "contains_tasks": "only_generated_outputs_in_some_dirs",
            "usable_for_current_pipeline": "yes",
        },
        {
            "dataset_path": "DN_Maintenance/yantian_402_net_with_impedance_and_loads.json + yantian_402_*.json",
            "data_type": "402_baseline_network_bundle",
            "feeder_name_or_id": "yantian_402",
            "format": "json",
            "contains_topology": "yes",
            "contains_load": "yes_but_current_loads_created_by_create_realistic_scenario",
            "contains_switch": "yes",
            "contains_tie": "yes",
            "contains_capacity": "partial",
            "contains_tasks": "no",
            "usable_for_current_pipeline": "yes_for_402_proxy; not sufficient as verified real-feeder proof",
        },
        {
            "dataset_path": "DN_Maintenance/task_library.csv and data/converted_feeder_groups/*/task_library.json",
            "data_type": "generated_proxy_task_library",
            "feeder_name_or_id": "mixed",
            "format": "csv/json",
            "contains_topology": "no",
            "contains_load": "no",
            "contains_switch": "no",
            "contains_tie": "no",
            "contains_capacity": "no",
            "contains_tasks": "yes_generated",
            "usable_for_current_pipeline": "yes_as_proxy_tasks; no_as_actual_maintenance_ledger",
        },
        {
            "dataset_path": "DN_Maintenance/create_realistic_scenario.py -> yantian_402_realistic_scenario.json/yantian_402_loads.json",
            "data_type": "synthetic_realistic_load_profile",
            "feeder_name_or_id": "yantian_402",
            "format": "python/json",
            "contains_topology": "no",
            "contains_load": "yes_synthetic",
            "contains_switch": "no",
            "contains_tie": "no",
            "contains_capacity": "no",
            "contains_tasks": "no",
            "usable_for_current_pipeline": "yes_for_stress_proxy; no_as_actual_load_measurement",
        },
    ]
    return rows


def build_readiness_rows(source_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in source_rows:
        if row.get("real_or_synthetic") == "simplified_real_feeder":
            readiness = "needs_data_completion"
            conversion_needed = "no_for_current_converted_schema; yes_if_new_raw_actual_feeder_is_added"
            missing = [
                "actual maintenance work-order ledger / 检修任务台账",
                "verified line/transformer capacity ratings; converter currently uses default_max_i_ka=1.0",
                "validated operation constraints / switching procedure rules",
                "external provenance/anonymization document",
                "DG/PV profiles if needed for engineering scenario",
                "actual pre-approved transfer plans if operation-ticket fidelity is required",
            ]
            risk = "medium"
            action = "可作为实际数据形态 pilot 的候选；工程验证前补齐任务台账、容量额定值、操作约束和数据来源说明"
        else:
            readiness = "unknown"
            conversion_needed = "unknown"
            missing = ["raw source or converted bundle incomplete"]
            risk = "high"
            action = "先补齐 raw source 和转换记录"
        rows.append(
            {
                "feeder": row["feeder_group"],
                "readiness": readiness,
                "missing_fields": "; ".join(missing),
                "conversion_needed": conversion_needed,
                "estimated_risk": risk,
                "recommended_action": action,
                "candidate_feeder_names": row.get("raw_feeder_names", ""),
            }
        )
    rows.append(
        {
            "feeder": "yantian_402",
            "readiness": "needs_data_completion",
            "missing_fields": "loads currently include synthetic realistic scenario; no raw provenance doc; no actual maintenance task ledger",
            "conversion_needed": "no_for_402_proxy",
            "estimated_risk": "medium",
            "recommended_action": "继续作为方法开发基准；不要单独包装为实际工程验证",
            "candidate_feeder_names": "4 feeder partitions in yantian_402_feeders.json",
        }
    )
    return rows


def canonical_schema() -> Dict[str, Any]:
    return {
        "problem_definition": "固定工期检修任务的开始时刻选择 + 预定义运行方式/转供方案选择",
        "topology_fields": [
            {"field": "bus/node", "required": True, "current_mapping": "network.json net.bus; raw 节点对照表.xlsx"},
            {"field": "line/branch", "required": True, "current_mapping": "network.json net.line; raw branch.xlsx"},
            {"field": "switch", "required": True, "current_mapping": "network.json net.switch; raw switch.xlsx/branch SwitchState"},
            {"field": "tie switch", "required": True, "current_mapping": "inter_feeder_switch_map.json; raw 联络线支路序号表.xlsx"},
            {"field": "feeder boundary", "required": True, "current_mapping": "feeders.json/feeders and feeder_map; raw branch_F*.xlsx"},
            {"field": "source/substation", "required": True, "current_mapping": "network.json ext_grid; raw power_source.xlsx/电源节点序号.xlsx"},
            {"field": "connectivity", "required": True, "current_mapping": "pandapower net + switch status"},
        ],
        "electrical_fields": [
            {"field": "resistance", "required": True, "current_mapping": "raw/converted line r"},
            {"field": "reactance", "required": True, "current_mapping": "raw/converted line x"},
            {"field": "line capacity", "required": True, "current_mapping": "network.json max_i_ka; current converter fills default_max_i_ka=1.0 unless replaced"},
            {"field": "transformer capacity", "required": "if transformer modeled", "current_mapping": "not consistently present in converted feeder groups"},
            {"field": "voltage level/base voltage", "required": True, "current_mapping": "converter vn_kv default=10.0"},
        ],
        "operation_fields": [
            {"field": "load profile", "required": True, "current_mapping": "loads.json from load_P/load_Q, 7-day repeated 06:00-18:00"},
            {"field": "PV/DG profile", "required": "scenario-dependent", "current_mapping": "converted groups currently zero PV placeholders"},
            {"field": "important load", "required": "optional for priority constraints", "current_mapping": "not explicitly modeled"},
            {"field": "baseline operation mode/current switch status", "required": True, "current_mapping": "network.json switch.closed from SwitchState"},
        ],
        "maintenance_task_fields": [
            "task_id",
            "task_type",
            "target equipment: node_id/line_id/switch_id",
            "feeder/area/region_id",
            "fixed duration_h",
            "priority",
            "allowed start window / start_time anchor",
            "is_skip / whether can skip current eval window",
        ],
        "transfer_candidate_fields": [
            "transfer_idx / mode_idx",
            "switch_ops",
            "affected feeder/load",
            "candidate feasibility",
            "candidate risk proxy",
            "candidate_id",
            "start_slot",
        ],
        "verification_fields": [
            "power flow model",
            "convergence",
            "voltage_violations",
            "line_overloads",
            "max_loading",
            "avg_loading",
        ],
    }


def markdown_table(rows: Sequence[Dict[str, Any]], columns: Sequence[str]) -> List[str]:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        values = [str(row.get(col, "")).replace("\n", " ") for col in columns]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def write_schema_docs(output_dir: Path, schema: Dict[str, Any]) -> None:
    write_json(output_dir / "canonical_feeder_schema.json", schema)
    lines = [
        "# 当前方法 canonical feeder schema",
        "",
        "本 schema 是从当前主链路反推得到的最低接入要求。它服务于：安全 backbone + safe shortlist + progress critic sidecar + softshield_v2 + applicability gate + full physics verification。",
        "",
        "## 拓扑字段",
    ]
    for item in schema["topology_fields"]:
        lines.append(f"- `{item['field']}`：required={item['required']}；当前映射：{item['current_mapping']}")
    lines.extend(["", "## 电气参数"])
    for item in schema["electrical_fields"]:
        lines.append(f"- `{item['field']}`：required={item['required']}；当前映射：{item['current_mapping']}")
    lines.extend(["", "## 运行数据"])
    for item in schema["operation_fields"]:
        lines.append(f"- `{item['field']}`：required={item['required']}；当前映射：{item['current_mapping']}")
    lines.extend(["", "## 检修任务字段"])
    for field in schema["maintenance_task_fields"]:
        lines.append(f"- `{field}`")
    lines.extend(["", "## 转供候选字段"])
    for field in schema["transfer_candidate_fields"]:
        lines.append(f"- `{field}`")
    lines.extend(["", "## 潮流校核字段"])
    for field in schema["verification_fields"]:
        lines.append(f"- `{field}`")
    (output_dir / "canonical_feeder_schema.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_inventory_docs(output_dir: Path, rows: Sequence[Dict[str, Any]]) -> None:
    write_csv(
        output_dir / "real_feeder_inventory.csv",
        rows,
        [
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
            "usable_for_current_pipeline",
        ],
    )
    lines = [
        "# 实际馈线数据资产盘点",
        "",
        "结论：仓库里最接近实际馈线的数据资产是 `data/Data_format_conversion/馈线组*`。它不是纯 synthetic，也不是标准 IEEE 测试系统；但仓库没有外部来源说明，因此只能称为“基于实际感台账/拓扑表的简化或脱敏馈线组数据”，不能直接称为已经完成实际工程验证。",
        "",
        *markdown_table(
            rows,
            [
                "dataset_path",
                "data_type",
                "format",
                "contains_topology",
                "contains_load",
                "contains_switch",
                "contains_tie",
                "contains_capacity",
                "contains_tasks",
                "usable_for_current_pipeline",
            ],
        ),
        "",
    ]
    (output_dir / "real_feeder_inventory.md").write_text("\n".join(lines), encoding="utf-8")


def write_readiness_docs(output_dir: Path, rows: Sequence[Dict[str, Any]]) -> None:
    write_csv(
        output_dir / "real_feeder_migration_readiness.csv",
        rows,
        ["feeder", "readiness", "missing_fields", "conversion_needed", "estimated_risk", "recommended_action", "candidate_feeder_names"],
    )
    current_rows = [row for row in rows if row["feeder"] in CURRENT_FEEDER_GROUPS]
    lines = [
        "# 实际馈线迁移 readiness",
        "",
        "## 总体判断",
        "",
        "- 对“当前 proxy pipeline”：44 个 converted feeder groups 已经可以接入。",
        "- 对“实际工程 pilot”：仍需补齐真实检修任务台账、额定容量、操作约束和数据来源说明，因此统一判为 `needs_data_completion`。",
        "",
        "## 当前 10 个已验证 feeder group",
        "",
        *markdown_table(current_rows, ["feeder", "readiness", "estimated_risk", "missing_fields", "recommended_action"]),
        "",
        "完整清单见 `real_feeder_migration_readiness.csv`。",
        "",
    ]
    (output_dir / "real_feeder_migration_readiness.md").write_text("\n".join(lines), encoding="utf-8")


def write_pilot_plan(output_dir: Path, source_rows: Sequence[Dict[str, Any]]) -> None:
    lookup = {row["feeder_group"]: row for row in source_rows}
    pilot = [
        ("普通/轻载 pilot", "馈线组29", "F15区府线 / F22瑞林线", "规模小、联络关系清楚，适合先验证转换和潮流闭环。"),
        ("重载 pilot", "馈线组37", "F06港湾线 / F19海防线", "上一轮重载代表之一，适合验证 high-loading 场景下 backbone 与 sidecar 是否保持安全。"),
        ("转供/复杂 pilot", "馈线组28", "F17海七线 / F20东埔海景线 / F53海明线 / F63沙一八线", "联络资源更丰富，适合验证 transfer options 生成和 softshield_v2 介入边界。"),
    ]
    lines = [
        "# 实际馈线 pilot 方案",
        "",
        "## 先决判断",
        "",
        "当前仓库已经具备 44 个 raw Excel 馈线组和对应 converted bundle，足以做“实际数据形态接入 pilot”。但如果要称为“实际工程验证”，必须先补充外部 provenance、真实检修任务台账、线路/变压器额定容量和操作约束。",
        "",
        "## 推荐 pilot 对象",
        "",
        "| pilot 类型 | feeder group | 组内馈线 | 推荐原因 | 当前 readiness |",
        "|---|---|---|---|---|",
    ]
    for kind, group, feeder_names, reason in pilot:
        readiness = "needs_data_completion"
        if group in lookup:
            readiness = "needs_data_completion; converted schema ready"
        lines.append(f"| {kind} | {group} | {feeder_names} | {reason} | {readiness} |")
    lines.extend(
        [
            "",
            "## pilot 目标",
            "",
            "1. 验证 raw Excel -> converted schema 转换可复现。",
            "2. 验证 full physics power flow 能稳定收敛并落盘安全指标。",
            "3. 验证 task snapshot 和 candidate bundle 可以生成。",
            "4. 只比较 `backbone_only` 与 `backbone_plus_sidecar_softshield_v2_applicability_gate`。",
            "5. calibrator 继续 SHADOW-ONLY。",
            "",
            "## pilot gate",
            "",
            "- 数据能成功转换。",
            "- 潮流能收敛。",
            "- `duration_h` 作为固定任务参数进入任务快照。",
            "- `start_slot + transfer_idx/mode_idx + is_skip` 候选能生成。",
            "- backbone 能跑通。",
            "- sidecar 不造成 overload / max_loading / convergence safety regression。",
            "- full physics verification 指标完整落盘。",
            "",
            "## pilot 前必须补齐",
            "",
            "- 实际检修任务台账，至少包括设备 ID、固定工期、可开工窗口、优先级。",
            "- 线路/变压器额定容量，替换 converter 的默认 `max_i_ka=1.0`。",
            "- 真实可操作转供约束或运行方式清单。",
            "- 数据来源、脱敏和字段解释说明。",
        ]
    )
    (output_dir / "real_feeder_pilot_plan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_main_report(
    output_dir: Path,
    source_rows: Sequence[Dict[str, Any]],
    inventory_rows: Sequence[Dict[str, Any]],
    readiness_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    current_rows = [row for row in source_rows if row["feeder_group"] in CURRENT_FEEDER_GROUPS]
    simplified_count = sum(1 for row in source_rows if row.get("real_or_synthetic") == "simplified_real_feeder")
    unknown_count = sum(1 for row in source_rows if row.get("real_or_synthetic") == "unknown")
    converted_count = sum(1 for row in source_rows if row.get("source_path"))
    raw_count = sum(1 for row in source_rows if row.get("raw_source"))

    summary = {
        "audit_scope": "feeder provenance & real-feeder migration audit",
        "report_dir": str(output_dir),
        "raw_feeder_group_count": raw_count,
        "converted_feeder_group_count": converted_count,
        "simplified_real_feeder_count": simplified_count,
        "unknown_count": unknown_count,
        "verified_real_feeder_count": 0,
        "current_10_feeder_groups": CURRENT_FEEDER_GROUPS,
        "current_10_classification": "simplified_real_feeder_with_medium_confidence",
        "converted_by": "DN_Maintenance/migrate_402_strategy_to_feeder_groups.py + DN_Maintenance/utils/feeder_group_bundle.py",
        "task_source": "generated_proxy_tasks_not_actual_maintenance_orders",
        "transfer_source": "tie-switch-derived_enumerated_candidates_not_actual_operation_tickets",
        "recommended_next_step": "方案 C：两条线并行",
        "can_call_current_results_actual_engineering_validation": False,
        "provenance_document_found": False,
        "cim_gis_or_actual_work_order_assets_found": False,
    }
    write_json(output_dir / "feeder_provenance_summary.json", summary)

    lines = [
        "# 馈线来源与实际馈线迁移审计",
        "",
        "## 1. 审计目标",
        "",
        "本轮只审计 feeder group 来源和实际馈线迁移可行性，不继续扩 20 组，不跑 30 天正式实验，不训练模型。",
        "",
        "## 2. 总结结论",
        "",
        "- 当前 `馈线组XX` 不是标准测试系统，也不是纯脚本生成的 synthetic feeder。",
        "- 它们来自 `data/Data_format_conversion/馈线组*` 下的 raw Excel bundle，再由转换脚本生成 `data/converted_feeder_groups/馈线组*`。",
        "- raw Excel 中包含真实感设备 ID、中文站房/线路/开关名称、阻抗、开关状态、负荷曲线和联络线表；因此更准确的表述是：`simplified_real_feeder`，即“基于实际馈线台账/拓扑表的简化或脱敏转换数据”。",
        "- 但仓库没有外部 provenance/脱敏说明，不能把它们直接称为已核验的 `real_feeder`，也不能把当前 feeder 泛化结果包装成实际工程验证。",
        "- 当前任务数据不是实际检修工单，而是 `generate_yantian_maintenance_tasks` 和 `build_proxy_task_snapshot` 生成的 proxy 检修任务。",
        "- 当前转供候选不是实际操作票，而是从 raw 联络线/联络开关映射中枚举出的 `switch_ops` 候选。",
        "",
        "## 3. 当前 feeder group 来源链路",
        "",
        "```text",
        "data/Data_format_conversion/馈线组XX/*.xlsx",
        "  -> DN_Maintenance/utils/feeder_group_bundle.py::convert_feeder_group_to_bundle",
        "  -> data/converted_feeder_groups/馈线组XX/{network,feeders,loads,inter_feeder_switch_map,conversion_summary}.json",
        "  -> benchmark build_proxy_task_snapshot / build_candidate_bundle",
        "  -> backbone + sidecar + softshield_v2 + applicability gate + full physics verification",
        "```",
        "",
        "关键证据：",
        "",
        "- `DN_Maintenance/migrate_402_strategy_to_feeder_groups.py` 默认 source root 是 `data/Data_format_conversion`，默认 output root 是 `data/converted_feeder_groups`。",
        "- `DN_Maintenance/utils/feeder_group_bundle.py` 读取 `branch.xlsx`、`节点对照表.xlsx`、`支路对照表.xlsx`、`load_P.xlsx`、`load_Q.xlsx`、`联络线支路序号表.xlsx`、`power_source.xlsx`、`电源节点序号.xlsx`。",
        "- converter 输出 `network.json`、`feeders.json`、`inter_feeder_switch_map.json`、`loads.json` 和 `conversion_summary.json`。",
        "- converter 把电压等级默认设为 10kV，把线路 `max_i_ka` 默认设为 1.0，这说明额定容量还不是完整工程原始字段。",
        "",
        "## 4. 当前 10 个 feeder groups 来源表",
        "",
        *markdown_table(
            current_rows,
            [
                "feeder_group",
                "raw_source",
                "source_path",
                "raw_feeder_names",
                "real_or_synthetic",
                "confidence",
                "bus_count",
                "line_count",
                "switch_count",
                "tie_link_count",
            ],
        ),
        "",
        "完整 44 组见 `feeder_source_table.csv`。",
        "",
        "## 5. raw data 是什么",
        "",
        "raw 目录中每个 feeder group 通常包含：",
        "",
        "- `branch.xlsx` / `branch原始表.xlsx`：支路、阻抗、开关状态、设备 ID、中文设备名称。",
        "- `branch_F*.xlsx`：按 feeder 拆分的支路表，文件名包含馈线名，例如 `F15区府线`、`F22瑞林线`。",
        "- `load_P.xlsx` / `load_Q.xlsx`：24 小时有功/无功负荷曲线。",
        "- `联络线数据表.xlsx` / `联络线支路序号表.xlsx`：联络线和跨馈线关系。",
        "- `节点对照表.xlsx` / `支路对照表.xlsx`：原始编号到简化编号的映射。",
        "",
        "这说明 topology / load / switch / tie 的主体来自 raw Excel，而不是 converted 阶段随机生成。",
        "",
        "## 6. 当前 task 与 transfer 的真实性",
        "",
        "### 检修任务",
        "",
        "当前 benchmark 的任务来自 `build_proxy_task_snapshot`，其内部调用 `generate_yantian_maintenance_tasks` 随机抽取节点/线路/开关，并随机生成 `start_time`、`duration_h`、`priority`。因此任务是 proxy/generated task，不是实际检修工单。",
        "",
        "### 转供候选",
        "",
        "raw 联络线表是真实感输入；但运行时 `get_feeder_transfer_schemes` 会对联络关系做组合枚举，生成 `switch_ops` 候选。因此当前 transfer options 是“基于联络开关数据枚举出的候选方案”，不是实际调度员预先批准的操作票或运行方式库。",
        "",
        "## 7. 实际馈线资产盘点",
        "",
        "额外搜索结果：仓库内未发现可直接作为工程原始来源说明的 CIM / GIS / 台账 / 实际检修工单目录。当前最接近实际馈线的数据资产仍是 `data/Data_format_conversion/馈线组*` 的 raw Excel bundle。",
        "",
        *markdown_table(
            inventory_rows,
            [
                "dataset_path",
                "data_type",
                "contains_topology",
                "contains_load",
                "contains_switch",
                "contains_tie",
                "contains_capacity",
                "contains_tasks",
                "usable_for_current_pipeline",
            ],
        ),
        "",
        "## 8. 实际馈线迁移 readiness",
        "",
        "当前 raw/converted feeder groups 对当前 proxy pipeline 基本可用；但对实际工程验证还不是 ready，主要缺口如下：",
        "",
        "- 实际检修任务台账。",
        "- 核验后的线路/变压器额定容量。",
        "- 真实操作约束、操作票或运行方式库。",
        "- 数据来源、脱敏和字段解释说明。",
        "- 若要研究新能源场景，还需要真实 PV/DG profile。",
        "",
        "完整 readiness 表见 `real_feeder_migration_readiness.csv`。",
        "",
        "## 9. 十个必须回答的问题",
        "",
        "1. 当前 feeder groups 从哪里来：来自 `data/Data_format_conversion/馈线组*` raw Excel，经 converter 生成 `data/converted_feeder_groups/馈线组*`。",
        "2. 它们是不是实际馈线：不能直接称为已核验实际馈线；更准确是 `simplified_real_feeder`，即实际感台账/拓扑表的简化或脱敏转换数据。",
        "3. 如果不是，它们是什么：不是标准测试系统，不是纯 synthetic；是 raw Excel feeder group 转换数据。",
        "4. light/heavy/transfer 等标签来源：早期可由统计规则自动选取；5/10/20 轮脚本里大多是基于统计指标和上一轮结论硬编码/显式指定，不是 raw 数据自带工程标签。",
        "5. 项目中是否已有实际馈线数据：已有接近实际馈线形态的 raw Excel feeder groups，但缺少外部 provenance 说明。",
        "6. 这些实际馈线能不能接入当前方法：可以接入当前 converted schema 和 proxy pipeline；实际工程 pilot 需要补齐任务、容量、操作约束。",
        "7. 接入实际馈线还缺什么：任务台账、容量、操作约束、来源说明、必要时 DG/PV。",
        "8. 推荐 pilot：`馈线组29`、`馈线组37`、`馈线组28`。",
        "9. 当前是否继续扩 converted feeder groups 还是转 actual feeder pilot：不应混为一谈。",
        "10. 下一轮建议：方案 C，两条线并行。继续 controlled feeder validation 作为方法泛化线，同时启动 actual-data pilot readiness 线。",
        "",
        "## 10. 下一步建议",
        "",
        "推荐 **方案 C：两条线并行**。",
        "",
        "- 方法泛化线：可以继续 controlled feeder validation，但报告中必须称为 `converted/simplified feeder-group validation`，不要称为实际工程验证。",
        "- 实际接入线：以 `馈线组29`、`馈线组37`、`馈线组28` 做 pilot readiness，补齐实际任务台账、容量和操作约束后，再跑 `backbone_only` vs `backbone_plus_sidecar_softshield_v2_applicability_gate`。",
        "",
        "## 11. 交付物索引",
        "",
        "- `feeder_source_table.csv`：44 组 feeder 来源表。",
        "- `real_feeder_inventory.md/csv`：实际馈线资产盘点。",
        "- `canonical_feeder_schema.md/json`：当前方法最低接入 schema。",
        "- `real_feeder_migration_readiness.md/csv`：迁移 readiness。",
        "- `real_feeder_pilot_plan.md`：最小 actual-data pilot 方案。",
        "",
    ]
    (output_dir / "feeder_provenance_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Audit feeder provenance and real-feeder migration readiness")
    parser.add_argument("--raw-root", default=str(PROJECT_ROOT / "data" / "Data_format_conversion"))
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"feeder_provenance_{timestamp}"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_root = Path(args.raw_root)
    converted_root = Path(args.converted_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_rows = build_source_rows(raw_root, converted_root)
    source_columns = [
        "feeder_group",
        "source_path",
        "raw_source",
        "converted_by",
        "topology_source",
        "load_source",
        "transfer_source",
        "task_source",
        "real_or_synthetic",
        "confidence",
        "confidence_reason",
        "raw_feeder_names",
        "bus_count",
        "line_count",
        "switch_count",
        "load_count",
        "feeder_count",
        "tie_link_count",
        "total_mean_kw",
        "total_peak_kw",
        "missing_raw_files",
        "missing_converted_files",
        "raw_contains_asset_ids",
        "raw_contains_chinese_equipment_names",
    ]
    write_csv(output_dir / "feeder_source_table.csv", source_rows, source_columns)

    inventory_rows = build_inventory_rows(raw_root, converted_root)
    write_inventory_docs(output_dir, inventory_rows)

    schema = canonical_schema()
    write_schema_docs(output_dir, schema)

    readiness_rows = build_readiness_rows(source_rows)
    write_readiness_docs(output_dir, readiness_rows)
    write_pilot_plan(output_dir, source_rows)

    summary = write_main_report(output_dir, source_rows, inventory_rows, readiness_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
