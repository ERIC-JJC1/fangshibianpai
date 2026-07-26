#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare the next two-track plan after feeder provenance audit.

Outputs a Chinese execution package for:
1) controlled converted-feeder validation, and
2) actual-data feeder pilot readiness.

The script does not run planner experiments.  It only inspects existing raw and
converted feeder assets, writes gap checklists, and creates data templates needed
before any actual-feeder pilot can be called an engineering validation.
"""

from __future__ import annotations

import argparse
import csv
import json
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
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def feeder_names(raw_dir: Path) -> List[str]:
    return sorted(path.stem.replace("branch_", "", 1) for path in raw_dir.glob("branch_F*.xlsx"))


def inspect_raw_columns(raw_dir: Path) -> Dict[str, Any]:
    result = {
        "branch_columns": [],
        "raw_contains_asset_ids": False,
        "raw_contains_chinese_equipment_names": False,
        "openpyxl_available": False,
    }
    try:
        from openpyxl import load_workbook  # type: ignore
    except Exception:
        return result

    branch_path = raw_dir / "branch.xlsx"
    if not branch_path.exists():
        return result
    try:
        wb = load_workbook(branch_path, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(min_row=1, max_row=6, values_only=True))
        if rows:
            result["branch_columns"] = [str(value) for value in rows[0] if value is not None]
        flat = [str(value) for row in rows[1:] for value in row if value is not None]
        result["raw_contains_asset_ids"] = any(token in value for value in flat for token in ("NODE_", "SWITCH_", "TRANS_", "BUSBAR_", "SEG_"))
        result["raw_contains_chinese_equipment_names"] = any(("站" in value or "线" in value or "配电" in value) for value in flat)
        result["openpyxl_available"] = True
        wb.close()
    except Exception:
        return result
    return result


def summarize_group(raw_root: Path, converted_root: Path, group: str) -> Dict[str, Any]:
    raw_dir = raw_root / group
    converted_dir = converted_root / group
    summary = read_json(converted_dir / "conversion_summary.json", {})
    switch_map = read_json(converted_dir / "inter_feeder_switch_map.json", {})
    loads = read_json(converted_dir / "loads.json", {})
    raw_info = inspect_raw_columns(raw_dir)

    missing_converted = [
        name
        for name in ["network.json", "feeders.json", "loads.json", "inter_feeder_switch_map.json", "conversion_summary.json"]
        if not (converted_dir / name).exists()
    ]
    missing_raw = [
        name
        for name in ["branch.xlsx", "节点对照表.xlsx", "支路对照表.xlsx", "load_P.xlsx", "load_Q.xlsx", "联络线支路序号表.xlsx"]
        if not (raw_dir / name).exists()
    ]
    has_load_profile = bool(loads.get("p_active_profiles") if isinstance(loads, dict) else False)
    has_tie = bool(switch_map) and int(summary.get("tie_link_count", 0) or 0) > 0
    schema_ready_for_proxy = raw_dir.exists() and converted_dir.exists() and not missing_converted and has_load_profile
    blockers = [
        "缺少可直接引用的外部 provenance / 脱敏说明",
        "缺少实际检修任务台账，当前只能生成 proxy task snapshot",
        "线路容量仍需核验；converter 当前默认 max_i_ka=1.0",
        "缺少真实操作票/运行方式约束或已审批转供方案清单",
    ]
    if not has_tie:
        blockers.append("联络/转供关系不足或未转换，sidecar 很难产生有效候选空间")
    if missing_raw:
        blockers.append(f"raw 关键文件缺失: {'; '.join(missing_raw)}")
    if missing_converted:
        blockers.append(f"converted 关键文件缺失: {'; '.join(missing_converted)}")

    if schema_ready_for_proxy and has_tie:
        readiness = "actual_data_shape_ready_but_engineering_data_incomplete"
    elif schema_ready_for_proxy:
        readiness = "proxy_ready_transfer_limited"
    else:
        readiness = "not_ready"

    return {
        "feeder_group": group,
        "raw_source": str(raw_dir),
        "converted_source": str(converted_dir),
        "feeder_names": "; ".join(feeder_names(raw_dir)),
        "bus_count": summary.get("bus_count", ""),
        "line_count": summary.get("line_count", ""),
        "switch_count": summary.get("switch_count", ""),
        "load_count": summary.get("load_count", ""),
        "feeder_count": summary.get("feeder_count", ""),
        "tie_link_count": summary.get("tie_link_count", ""),
        "has_load_profile": has_load_profile,
        "has_transfer_map": has_tie,
        "schema_ready_for_proxy": schema_ready_for_proxy,
        "capacity_status": "placeholder_default_max_i_ka_from_converter",
        "task_status": "missing_actual_task_ledger",
        "operation_constraint_status": "missing_actual_operation_ticket_or_rulebook",
        "provenance_status": "missing_external_source_or_anonymization_doc",
        "raw_contains_asset_ids": raw_info["raw_contains_asset_ids"],
        "raw_contains_chinese_equipment_names": raw_info["raw_contains_chinese_equipment_names"],
        "readiness": readiness,
        "blocking_items": "; ".join(blockers),
        "recommended_action": "先补齐 blockers，再跑 backbone_only vs gated sidecar actual-data pilot",
    }


def write_templates(output_dir: Path) -> None:
    template_dir = output_dir / "templates"
    task_rows = [
        {
            "task_id": "T001",
            "task_type": "line|switch|node|transformer",
            "target_equipment_id": "LINE_OR_SWITCH_ID",
            "feeder_group": "馈线组29",
            "feeder_name": "F15区府线",
            "fixed_duration_h": 4,
            "allowed_start_time_min": "2025-05-01 07:00",
            "allowed_start_time_max": "2025-05-30 18:00",
            "priority": 1,
            "can_skip_current_window": "true|false",
            "requires_transfer": "true|false",
            "notes": "实际检修台账映射模板；duration_h 是固定输入，不是优化变量",
        }
    ]
    write_csv(
        template_dir / "actual_task_schema_template.csv",
        task_rows,
        [
            "task_id",
            "task_type",
            "target_equipment_id",
            "feeder_group",
            "feeder_name",
            "fixed_duration_h",
            "allowed_start_time_min",
            "allowed_start_time_max",
            "priority",
            "can_skip_current_window",
            "requires_transfer",
            "notes",
        ],
    )
    capacity_rows = [
        {
            "equipment_id": "LINE_OR_TRANSFORMER_ID",
            "equipment_type": "line|transformer",
            "rated_capacity": "",
            "rated_current_ka": "",
            "voltage_level_kv": 10.0,
            "thermal_limit_source": "台账/规程/设备参数",
            "replace_default_max_i_ka": "true",
        }
    ]
    write_csv(
        template_dir / "capacity_completion_template.csv",
        capacity_rows,
        ["equipment_id", "equipment_type", "rated_capacity", "rated_current_ka", "voltage_level_kv", "thermal_limit_source", "replace_default_max_i_ka"],
    )
    operation_rows = [
        {
            "mode_idx": 1,
            "feeder_group": "馈线组29",
            "from_feeder": "F15区府线",
            "to_feeder": "F22瑞林线",
            "switch_ops": "[{\"switch_id\": 26, \"closed\": true}]",
            "allowed": "true|false",
            "forbidden_reason": "",
            "source": "调度规程/操作票/专家规则",
        }
    ]
    write_csv(
        template_dir / "operation_constraint_template.csv",
        operation_rows,
        ["mode_idx", "feeder_group", "from_feeder", "to_feeder", "switch_ops", "allowed", "forbidden_reason", "source"],
    )


def write_reports(output_dir: Path, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    summary = {
        "scope": "two_track_parallel_next_step",
        "track_a": "controlled converted/simplified feeder-group validation",
        "track_b": "actual-data feeder pilot readiness",
        "pilot_groups": [row["feeder_group"] for row in rows],
        "track_b_ready_for_true_engineering_validation": False,
        "reason_not_ready": "actual task ledger, verified capacity, operation constraints, and provenance docs are still missing",
        "recommended_execution": "两条线并行：A 线继续方法泛化，B 线补齐实际馈线 pilot 数据，不混用结论口径",
    }
    write_json(output_dir / "two_track_execution_summary.json", summary)

    write_csv(
        output_dir / "pilot_readiness" / "pilot_preflight_results.csv",
        rows,
        [
            "feeder_group",
            "raw_source",
            "converted_source",
            "feeder_names",
            "bus_count",
            "line_count",
            "switch_count",
            "load_count",
            "feeder_count",
            "tie_link_count",
            "has_load_profile",
            "has_transfer_map",
            "schema_ready_for_proxy",
            "capacity_status",
            "task_status",
            "operation_constraint_status",
            "provenance_status",
            "readiness",
            "blocking_items",
            "recommended_action",
        ],
    )

    plan_lines = [
        "# 两条线并行执行计划",
        "",
        "## 什么叫“两条线并行”",
        "",
        "两条线并行不是同时把所有东西都扩出去，也不是把 converted feeder 的结果包装成实际工程验证。它是把后续工作分成两个互不混淆的目标：",
        "",
        "### A 线：方法泛化验证线",
        "",
        "- 数据对象：`data/converted_feeder_groups/` 中已转换的 simplified/converted feeder groups。",
        "- 目标：验证 `softshield_v2 + applicability gate` 在更多 feeder 结构上是否 safety-first 不退化。",
        "- 可以继续做：feeder30 controlled validation 或更多 converted feeder 受控验证。",
        "- 不能声称：实际工程验证。",
        "- 报告口径：converted/simplified feeder-group controlled validation。",
        "",
        "### B 线：实际馈线接入 pilot 线",
        "",
        "- 数据对象：从 raw Excel 或后续真实台账中补齐的实际馈线数据。",
        "- 目标：验证实际数据能否进入当前 schema、能否生成真实 task snapshot 和 candidate bundle、full physics 是否可靠。",
        "- 当前先做 readiness/preflight，不直接跑实际工程结论。",
        "- 必须补齐：实际检修任务台账、线路/变压器容量、操作约束、数据来源/脱敏说明。",
        "- 报告口径：actual-data pilot readiness / actual feeder pilot。",
        "",
        "## 两线关系",
        "",
        "- A 线回答：方法在不同 converted feeder 结构上是否泛化。",
        "- B 线回答：真实工程数据是否能接入，以及接入后指标是否可信。",
        "- 两线可以共享代码和 schema，但不能共享结论标签。",
        "",
        "## 本轮已推进内容",
        "",
        "- 固定了 pilot 候选：`馈线组29`、`馈线组37`、`馈线组28`。",
        "- 生成了实际任务台账模板、容量补齐模板、操作约束模板。",
        "- 对三组 pilot 候选做了 schema/readiness 预检。",
        "",
        "## 建议推进顺序",
        "",
        "1. A 线继续保守推进 feeder30 controlled validation，但报告必须明确是 converted/simplified feeder validation。",
        "2. B 线先补齐三类表：实际任务台账、设备容量、操作约束。",
        "3. B 线补齐后，只跑 `backbone_only` vs `backbone_plus_sidecar_softshield_v2_applicability_gate`。",
        "4. B 线通过后，再讨论是否把实际 pilot 扩到更多馈线。",
        "",
    ]
    (output_dir / "two_track_execution_plan.md").write_text("\n".join(plan_lines), encoding="utf-8")

    gap_lines = [
        "# 实际馈线 pilot readiness 预检",
        "",
        "## 预检结论",
        "",
        "三条 pilot 候选都已经具备当前 proxy pipeline 所需的 converted schema，但还不能直接称为实际工程验证，因为真实任务、容量、操作约束和 provenance 尚未补齐。",
        "",
        "| feeder_group | 组内馈线 | schema_ready_for_proxy | readiness | 主要缺口 |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        gap_lines.append(
            f"| {row['feeder_group']} | {row['feeder_names']} | {row['schema_ready_for_proxy']} | {row['readiness']} | {row['blocking_items']} |"
        )
    gap_lines.extend(
        [
            "",
            "## 模板文件",
            "",
            "- `templates/actual_task_schema_template.csv`：实际检修任务台账映射模板。",
            "- `templates/capacity_completion_template.csv`：线路/变压器容量补齐模板。",
            "- `templates/operation_constraint_template.csv`：实际运行方式/操作约束模板。",
        ]
    )
    (output_dir / "pilot_readiness" / "pilot_gap_checklist.md").parent.mkdir(parents=True, exist_ok=True)
    (output_dir / "pilot_readiness" / "pilot_gap_checklist.md").write_text("\n".join(gap_lines), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Prepare two-track next-step package after feeder provenance audit")
    parser.add_argument("--raw-root", default=str(PROJECT_ROOT / "data" / "Data_format_conversion"))
    parser.add_argument("--converted-root", default=str(PROJECT_ROOT / "data" / "converted_feeder_groups"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / f"real_feeder_parallel_next_{timestamp}"))
    parser.add_argument("--pilot-groups", nargs="*", default=DEFAULT_PILOT_GROUPS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_root = Path(args.raw_root)
    converted_root = Path(args.converted_root)
    rows = [summarize_group(raw_root, converted_root, group) for group in args.pilot_groups]
    write_templates(output_dir)
    summary = write_reports(output_dir, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
