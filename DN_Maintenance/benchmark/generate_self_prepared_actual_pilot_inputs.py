#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate self-prepared v0 inputs for actual-feeder offline pilot.

The generated tables are engineering assumptions for offline method testing.
They are not official work orders, not verified capacity ledgers, and not
approved switching instructions.  Every row is marked with self_prepared_v0
metadata so the claim boundary remains explicit.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence


CURRENT_DIR = Path(__file__).resolve().parent
DN_DIR = CURRENT_DIR.parent
PROJECT_ROOT = DN_DIR.parent
DEFAULT_PILOT_GROUPS = ["馈线组29", "馈线组37", "馈线组28"]


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def decode_table(net: Dict[str, Any], table_name: str) -> List[Dict[str, Any]]:
    obj = net.get("_object", {}).get(table_name)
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


def selected_line_indices(lines: Sequence[Dict[str, Any]], tie_lines: set[int], count: int = 5) -> List[int]:
    candidates = [int(row["_index"]) for row in lines if int(row["_index"]) not in tie_lines and row.get("in_service", True)]
    if not candidates:
        candidates = [int(row["_index"]) for row in lines]
    if len(candidates) <= count:
        return candidates
    positions = [0, len(candidates) // 4, len(candidates) // 2, (3 * len(candidates)) // 4, len(candidates) - 1]
    chosen: List[int] = []
    for pos in positions:
        idx = candidates[pos]
        if idx not in chosen:
            chosen.append(idx)
    return chosen[:count]


def feeder_label(summary: Dict[str, Any]) -> str:
    names = summary.get("feeder_names") or []
    return ";".join(str(name) for name in names)


def generate_for_group(converted_root: Path, group: str) -> Dict[str, List[Dict[str, Any]]]:
    group_dir = converted_root / group
    summary = read_json(group_dir / "conversion_summary.json", {})
    net = read_json(group_dir / "network.json", {})
    tie_map = read_json(group_dir / "inter_feeder_switch_map.json", {})
    lines = decode_table(net, "line")
    switches = decode_table(net, "switch")
    loads = decode_table(net, "load")

    tie_lines: set[int] = set()
    tie_switches: set[int] = set()
    for values in tie_map.values() if isinstance(tie_map, dict) else []:
        for item in values:
            if "line" in item:
                tie_lines.add(int(item["line"]))
            for sw in item.get("switch_pair", []) or []:
                tie_switches.add(int(sw))

    line_by_idx = {int(row["_index"]): row for row in lines}
    switch_by_idx = {int(row["_index"]): row for row in switches}

    task_rows: List[Dict[str, Any]] = []
    durations = [4, 4, 6, 6, 8]
    priorities = [1, 2, 2, 3, 3]
    for n, line_idx in enumerate(selected_line_indices(lines, tie_lines, count=5), start=1):
        line = line_by_idx[line_idx]
        task_rows.append(
            {
                "task_id": f"{group}_SELF_TASK_{n:02d}",
                "feeder_id": group,
                "feeder_names": feeder_label(summary),
                "target_equipment": f"line:{line_idx}",
                "target_equipment_name": line.get("name", ""),
                "equipment_type": "line",
                "fixed_duration_h": durations[n - 1],
                "priority": priorities[n - 1],
                "allowed_start_window": "D+0 08:00~D+15 18:00",
                "can_skip_current_window": "true",
                "maintenance_type": "self_prepared_planned_line_maintenance",
                "planned_date_range": "offline_pilot_window",
                "risk_tag": "normal_line" if line_idx not in tie_lines else "tie_line",
                "data_source": "self_prepared_v0_from_converted_network",
                "confidence_level": "low_to_medium",
                "anonymized_flag": "true",
                "editable_note": "可按实际检修计划替换；duration_h 保持固定输入，不作为优化变量",
            }
        )

    capacity_rows: List[Dict[str, Any]] = []
    for line in lines:
        line_idx = int(line["_index"])
        max_i_ka = float(line.get("max_i_ka") or 1.0)
        vn_kv = 10.0
        rated_mva = math.sqrt(3.0) * vn_kv * max_i_ka
        is_default = abs(max_i_ka - 1.0) < 1e-9
        capacity_rows.append(
            {
                "feeder_id": group,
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
                "thermal_limit": f"{round(max_i_ka, 6)} kA",
                "normal_status": "in_service" if line.get("in_service", True) else "out_of_service",
                "is_tie_line": str(line_idx in tie_lines).lower(),
                "data_source": "self_prepared_v0_from_network_max_i_ka",
                "assumption": "converter_default_1ka" if is_default else "network_max_i_ka",
                "confidence_level": "low" if is_default else "medium",
                "editable_note": "建议用设备台账额定容量/热稳定限值替换本行假设",
            }
        )

    constraint_rows: List[Dict[str, Any]] = []
    constraint_id = 1
    constraint_rows.extend(
        [
            {
                "feeder_id": group,
                "constraint_id": f"{group}_RULE_{constraint_id:03d}",
                "constraint_type": "radiality_preservation",
                "involved_equipment": "all_tie_switches",
                "forbidden_combination": "close_multiple_ties_without_opening_corresponding_sectional_switch",
                "required_sequence": "open_target_section_or_verify_radiality_before_closing_tie",
                "important_load_constraint": "",
                "transfer_limit": "full_physics_must_pass",
                "operator_note": "自制 v0 规则：保证馈线保持辐射型，不允许未经校核的环网并列。",
                "data_source": "self_prepared_v0_rule",
                "confidence_level": "medium",
                "editable_note": "需由实际调度规程/操作票规则替换或确认",
            },
            {
                "feeder_id": group,
                "constraint_id": f"{group}_RULE_{constraint_id + 1:03d}",
                "constraint_type": "max_simultaneous_transfer",
                "involved_equipment": "all_tie_switches",
                "forbidden_combination": "more_than_one_transfer_mode_per_task_unless_explicitly_approved",
                "required_sequence": "select_one_transfer_idx_for_one_maintenance_candidate",
                "important_load_constraint": "",
                "transfer_limit": "one_mode_per_candidate",
                "operator_note": "自制 v0 规则：单个检修候选只对应一个预定义运行方式/转供方案。",
                "data_source": "self_prepared_v0_rule",
                "confidence_level": "medium",
                "editable_note": "如果实际允许多点联动转供，可在此放宽",
            },
        ]
    )
    constraint_id += 2
    for from_feeder, values in (tie_map.items() if isinstance(tie_map, dict) else []):
        for item in values:
            line_idx = int(item.get("line", -1))
            switch_ids = [int(sw) for sw in item.get("switch_pair", []) or []]
            equipment = [f"line:{line_idx}"] + [f"switch:{sw}" for sw in switch_ids]
            constraint_rows.append(
                {
                    "feeder_id": group,
                    "constraint_id": f"{group}_RULE_{constraint_id:03d}",
                    "constraint_type": "tie_transfer_candidate",
                    "involved_equipment": ";".join(equipment),
                    "forbidden_combination": "",
                    "required_sequence": "verify_source_capacity;verify_radiality;close_tie;open_or_keep_section_as_candidate_defines",
                    "important_load_constraint": "no_unserved_important_load_unless_approved",
                    "transfer_limit": "line_loading<=100%;voltage_within_limit;full_physics_must_converge",
                    "operator_note": f"自制 v0 转供约束：from_feeder={from_feeder}, with_feeder={item.get('with_feeder')}, bus_pair={item.get('bus1')}->{item.get('bus2')}",
                    "data_source": "self_prepared_v0_from_inter_feeder_switch_map",
                    "confidence_level": "low_to_medium",
                    "editable_note": "此为联络线枚举候选，不等同已审批操作票",
                }
            )
            constraint_id += 1

    readiness_rows = [
        {
            "feeder_group": group,
            "input_table": "self_prepared_task_ledger_v0",
            "row_count": len(task_rows),
            "status": "generated",
            "claim_boundary": "proxy/self_prepared only; not actual work order ledger",
        },
        {
            "feeder_group": group,
            "input_table": "self_prepared_equipment_capacity_v0",
            "row_count": len(capacity_rows),
            "status": "generated",
            "claim_boundary": "capacity is assumed from network max_i_ka; replace with verified ledger",
        },
        {
            "feeder_group": group,
            "input_table": "self_prepared_operation_constraints_v0",
            "row_count": len(constraint_rows),
            "status": "generated",
            "claim_boundary": "rule proxy only; not approved switching instruction",
        },
        {
            "feeder_group": group,
            "input_table": "real_forecast_error_replay",
            "row_count": 0,
            "status": "still_missing",
            "claim_boundary": "cannot self-prepare as real forecast; only synthetic replay is possible",
        },
    ]
    return {
        "tasks": task_rows,
        "capacity": capacity_rows,
        "constraints": constraint_rows,
        "readiness": readiness_rows,
        "stats": [
            {
                "feeder_group": group,
                "bus_count": summary.get("bus_count", ""),
                "line_count": len(lines),
                "switch_count": len(switches),
                "load_count": len(loads),
                "tie_line_count": len(tie_lines),
                "tie_switch_count": len(tie_switches),
                "generated_task_count": len(task_rows),
                "generated_capacity_count": len(capacity_rows),
                "generated_constraint_count": len(constraint_rows),
            }
        ],
    }


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Generate self-prepared v0 input tables for actual feeder pilot")
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"actual_feeder_self_prepared_inputs_{timestamp}"))
    parser.add_argument("--pilot-groups", nargs="*", default=DEFAULT_PILOT_GROUPS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    converted_root = Path(args.converted_root)
    all_tasks: List[Dict[str, Any]] = []
    all_capacity: List[Dict[str, Any]] = []
    all_constraints: List[Dict[str, Any]] = []
    all_readiness: List[Dict[str, Any]] = []
    all_stats: List[Dict[str, Any]] = []
    for group in args.pilot_groups:
        generated = generate_for_group(converted_root, group)
        all_tasks.extend(generated["tasks"])
        all_capacity.extend(generated["capacity"])
        all_constraints.extend(generated["constraints"])
        all_readiness.extend(generated["readiness"])
        all_stats.extend(generated["stats"])

    task_fields = [
        "task_id",
        "feeder_id",
        "feeder_names",
        "target_equipment",
        "target_equipment_name",
        "equipment_type",
        "fixed_duration_h",
        "priority",
        "allowed_start_window",
        "can_skip_current_window",
        "maintenance_type",
        "planned_date_range",
        "risk_tag",
        "data_source",
        "confidence_level",
        "anonymized_flag",
        "editable_note",
    ]
    capacity_fields = [
        "feeder_id",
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
        "thermal_limit",
        "normal_status",
        "is_tie_line",
        "data_source",
        "assumption",
        "confidence_level",
        "editable_note",
    ]
    constraint_fields = [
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
        "confidence_level",
        "editable_note",
    ]
    readiness_fields = ["feeder_group", "input_table", "row_count", "status", "claim_boundary"]
    stats_fields = [
        "feeder_group",
        "bus_count",
        "line_count",
        "switch_count",
        "load_count",
        "tie_line_count",
        "tie_switch_count",
        "generated_task_count",
        "generated_capacity_count",
        "generated_constraint_count",
    ]

    table_dir = output_dir / "tables"
    write_csv(table_dir / "self_prepared_task_ledger_v0.csv", all_tasks, task_fields)
    write_csv(table_dir / "self_prepared_equipment_capacity_v0.csv", all_capacity, capacity_fields)
    write_csv(table_dir / "self_prepared_operation_constraints_v0.csv", all_constraints, constraint_fields)
    write_csv(table_dir / "self_prepared_input_readiness.csv", all_readiness, readiness_fields)
    write_csv(table_dir / "self_prepared_generation_stats.csv", all_stats, stats_fields)
    maybe_write_xlsx(table_dir / "self_prepared_task_ledger_v0.xlsx", all_tasks, task_fields)
    maybe_write_xlsx(table_dir / "self_prepared_equipment_capacity_v0.xlsx", all_capacity, capacity_fields)
    maybe_write_xlsx(table_dir / "self_prepared_operation_constraints_v0.xlsx", all_constraints, constraint_fields)

    summary = {
        "scope": "self_prepared_v0_actual_feeder_pilot_inputs",
        "report_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "pilot_groups": args.pilot_groups,
        "task_rows": len(all_tasks),
        "capacity_rows": len(all_capacity),
        "constraint_rows": len(all_constraints),
        "can_use_for_actual_engineering_claim": False,
        "can_use_for_offline_pilot_debug": True,
        "still_missing": [
            "real_forecast_error_pairs",
            "verified_capacity_ledger",
            "approved_operation_constraints",
            "actual_work_order_ledger_if_available",
            "provenance_or_anonymization_document",
        ],
    }
    write_json(output_dir / "self_prepared_inputs_summary.json", summary)
    write_text(
        output_dir / "self_prepared_inputs_report.md",
        "\n".join(
            [
                "# 自制 actual feeder pilot v0 输入表",
                "",
                "## 结论",
                "",
                "已基于 converted network / inter-feeder switch map 生成三类可修改 v0 表：任务台账、容量表、操作约束表。这些表用于 offline pilot 调试，不能写成正式工程台账。",
                "",
                f"- 任务行数：{len(all_tasks)}",
                f"- 容量行数：{len(all_capacity)}",
                f"- 操作约束行数：{len(all_constraints)}",
                "",
                "## 表文件",
                "",
                "- `tables/self_prepared_task_ledger_v0.csv|xlsx`",
                "- `tables/self_prepared_equipment_capacity_v0.csv|xlsx`",
                "- `tables/self_prepared_operation_constraints_v0.csv|xlsx`",
                "- `tables/self_prepared_input_readiness.csv`",
                "",
                "## 仍然不能自称真实的部分",
                "",
                "- 容量表当前来自 network 的 `max_i_ka`，多为 converter 默认值，必须标记低置信。",
                "- 操作约束来自规则化假设和联络线枚举，不等于实际审批操作票。",
                "- 任务台账是自制 proxy task，不等于实际工作票。",
                "- 真实预测误差 replay 不能靠自制替代；没有真实 forecast-vs-actual 成对数据时，只能做 synthetic forecast uncertainty。",
            ]
        ),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
