#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 `data/Data_format_conversion/馈线组*` 原始 Excel 数据转换为当前检修编排器可消费的统一 bundle。
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from unittest.mock import Mock

os.environ.setdefault("MPLBACKEND", "Agg")
sys.modules.setdefault("matplotlib", Mock())
sys.modules.setdefault("matplotlib.pyplot", Mock())
sys.modules.setdefault("matplotlib.rcsetup", Mock())
sys.modules.setdefault("matplotlib.colors", Mock())
sys.modules.setdefault("matplotlib.scale", Mock())
sys.modules.setdefault("matplotlib.ticker", Mock())
sys.modules.setdefault("matplotlib.transforms", Mock())
sys.modules.setdefault("matplotlib._path", Mock())
sys.modules.setdefault("matplotlib.backend_bases", Mock())
sys.modules.setdefault("seaborn", Mock())

import pandas as pd
import pandapower as pp


PROFILE_HOURS = [f"{hour:02d}:00:00" for hour in range(6, 19)]
SWITCH_TYPES = {"断路器", "刀闸"}
MIN_IMPEDANCE_OHM = 1e-6


def natural_sort_key(text: str) -> Tuple[object, ...]:
    parts = re.split(r"(\d+)", text)
    key: List[object] = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part)
    return tuple(key)


def _read_excel(path: Path) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=0)


def _first_column_values(df: pd.DataFrame) -> List[int]:
    if df.empty:
        return []
    series = df.iloc[:, 0].dropna()
    values: List[int] = []
    for value in series.tolist():
        try:
            values.append(int(value))
        except (TypeError, ValueError):
            continue
    return values


def _safe_float(value, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _build_profile_row(row: pd.Series) -> List[float]:
    available_cols = [col for col in PROFILE_HOURS if col in row.index]
    if len(available_cols) != len(PROFILE_HOURS):
        fallback_cols = [col for col in row.index if isinstance(col, str)]
        available_cols = fallback_cols[: len(PROFILE_HOURS)]

    if not available_cols:
        return [0.0] * (7 * len(PROFILE_HOURS))

    daily_profile = [_safe_float(row[col]) for col in available_cols]
    return daily_profile * 7


def _sanitize_switch_type(raw_type: str) -> str:
    if raw_type == "断路器":
        return "CB"
    if raw_type == "刀闸":
        return "DS"
    return "LBS"


def _load_feeder_names(feeder_dir: Path) -> List[str]:
    feeder_names = []
    for path in sorted(feeder_dir.glob("branch_F*.xlsx"), key=lambda p: natural_sort_key(p.stem)):
        feeder_names.append(path.stem.replace("branch_", "", 1))
    return feeder_names


def _load_feeder_bus_sets(
    feeder_dir: Path,
    feeder_names: Iterable[str],
    original_to_simplified: Dict[int, int],
) -> Tuple[List[List[int]], Dict[str, int]]:
    feeders: List[List[int]] = []
    feeder_name_to_id: Dict[str, int] = {}

    for feeder_id, feeder_name in enumerate(feeder_names, start=1):
        feeder_path = feeder_dir / f"branch_{feeder_name}.xlsx"
        feeder_df = _read_excel(feeder_path)
        original_buses = set(_first_column_values(feeder_df[["F-Node"]])) | set(_first_column_values(feeder_df[["T-Node"]]))
        simplified_buses = sorted(
            original_to_simplified[bus]
            for bus in original_buses
            if bus in original_to_simplified
        )
        feeders.append(simplified_buses)
        feeder_name_to_id[feeder_name] = feeder_id

    return feeders, feeder_name_to_id


def convert_feeder_group_to_bundle(
    feeder_dir: Path | str,
    output_dir: Path | str,
    vn_kv: float = 10.0,
    default_max_i_ka: float = 1.0,
) -> Dict[str, object]:
    """
    把一个馈线组目录转换成统一 bundle。

    输出文件:
    - network.json
    - feeders.json
    - inter_feeder_switch_map.json
    - loads.json
    - conversion_summary.json
    """

    feeder_dir = Path(feeder_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    branch_df = _read_excel(feeder_dir / "branch.xlsx")
    node_map_df = _read_excel(feeder_dir / "节点对照表.xlsx")
    edge_map_df = _read_excel(feeder_dir / "支路对照表.xlsx")
    load_p_df = _read_excel(feeder_dir / "load_P.xlsx")
    load_q_df = _read_excel(feeder_dir / "load_Q.xlsx")
    tie_edge_df = _read_excel(feeder_dir / "联络线支路序号表.xlsx") if (feeder_dir / "联络线支路序号表.xlsx").exists() else pd.DataFrame()
    power_source_df = _read_excel(feeder_dir / "power_source.xlsx") if (feeder_dir / "power_source.xlsx").exists() else pd.DataFrame()
    root_bus_df = _read_excel(feeder_dir / "电源节点序号.xlsx") if (feeder_dir / "电源节点序号.xlsx").exists() else pd.DataFrame()

    idx_col = node_map_df.columns[0]
    raw_bus_col = node_map_df.columns[1]
    node_map_df = node_map_df[[idx_col, raw_bus_col]].dropna()

    simplified_to_original = {
        int(row[idx_col]): int(row[raw_bus_col])
        for _, row in node_map_df.iterrows()
    }
    original_to_simplified = {raw: idx for idx, raw in simplified_to_original.items()}

    feeder_names = _load_feeder_names(feeder_dir)
    feeders, feeder_name_to_id = _load_feeder_bus_sets(feeder_dir, feeder_names, original_to_simplified)

    feeder_map: Dict[str, int] = {}
    for feeder_id, buses in enumerate(feeders, start=1):
        for bus in buses:
            feeder_map[str(int(bus))] = feeder_id

    root_nodes = _first_column_values(power_source_df)
    if not root_nodes:
        root_nodes = [
            original_to_simplified[raw]
            for raw in _first_column_values(root_bus_df)
            if raw in original_to_simplified
        ]

    net = pp.create_empty_network(name=feeder_dir.name)

    for bus_idx in sorted(simplified_to_original.keys()):
        original_bus = simplified_to_original[bus_idx]
        pp.create_bus(
            net,
            vn_kv=vn_kv,
            index=int(bus_idx),
            name=f"bus_{original_bus}",
        )

    for root_bus in root_nodes:
        if root_bus in net.bus.index:
            pp.create_ext_grid(net, bus=int(root_bus), vm_pu=1.0, va_degree=0.0)

    line_to_switch_ids: Dict[int, List[int]] = {}
    for line_idx, row in branch_df.reset_index(drop=True).iterrows():
        line_idx = int(line_idx)
        from_bus = int(row["F-Node"])
        to_bus = int(row["T-Node"])
        r_ohm = _safe_float(row.get("r"), 0.0)
        x_ohm = _safe_float(row.get("x"), 0.0)
        switch_state = int(_safe_float(row.get("SwitchState"), -1))
        branch_type = str(row.get("type", "")).strip()
        has_explicit_switch = switch_state in (0, 1) or branch_type in SWITCH_TYPES

        # 原始馈线组里大量开关支路使用 0 阻抗，会导致 pandapower 在大系统上出现 divide by zero。
        # 这里保留“近似理想开关”的语义，但抬到极小阻抗，避免潮流数值崩掉。
        if abs(r_ohm) < MIN_IMPEDANCE_OHM and abs(x_ohm) < MIN_IMPEDANCE_OHM:
            r_ohm = MIN_IMPEDANCE_OHM
            x_ohm = MIN_IMPEDANCE_OHM

        pp.create_line_from_parameters(
            net,
            index=line_idx,
            from_bus=from_bus,
            to_bus=to_bus,
            length_km=1.0,
            r_ohm_per_km=r_ohm,
            x_ohm_per_km=x_ohm,
            c_nf_per_km=0.0,
            max_i_ka=default_max_i_ka,
            name=str(row.get("desc") or row.get("ID") or f"line_{line_idx}"),
        )

        if has_explicit_switch:
            switch_id = line_idx
            pp.create_switch(
                net,
                index=switch_id,
                bus=from_bus,
                element=line_idx,
                et="l",
                closed=(switch_state != 0),
                type=_sanitize_switch_type(branch_type),
                name=str(row.get("ID") or f"switch_{switch_id}"),
            )
            line_to_switch_ids[line_idx] = [switch_id]

    node_indices = node_map_df[idx_col].astype(int).tolist()
    if len(load_p_df) != len(node_indices) or len(load_q_df) != len(node_indices):
        raise ValueError(
            f"{feeder_dir.name}: 负荷表行数与节点映射不一致，无法安全转换"
        )

    p_active_peak = [0.0] * len(node_indices)
    q_reactive_peak = [0.0] * len(node_indices)
    p_active_mean = [0.0] * len(node_indices)
    q_reactive_mean = [0.0] * len(node_indices)
    p_active_profiles: List[List[float]] = [[0.0] * (7 * len(PROFILE_HOURS)) for _ in node_indices]
    q_reactive_profiles: List[List[float]] = [[0.0] * (7 * len(PROFILE_HOURS)) for _ in node_indices]

    for row_idx, bus_idx in enumerate(node_indices):
        p_row = load_p_df.iloc[row_idx]
        q_row = load_q_df.iloc[row_idx]
        p_values = [_safe_float(value) for value in p_row.tolist()]
        q_values = [_safe_float(value) for value in q_row.tolist()]

        p_peak = max(p_values) if p_values else 0.0
        q_peak = max(q_values) if q_values else 0.0
        p_mean = sum(p_values) / len(p_values) if p_values else 0.0
        q_mean = sum(q_values) / len(q_values) if q_values else 0.0

        p_active_peak[bus_idx] = p_peak
        q_reactive_peak[bus_idx] = q_peak
        p_active_mean[bus_idx] = p_mean
        q_reactive_mean[bus_idx] = q_mean
        p_active_profiles[bus_idx] = _build_profile_row(p_row)
        q_reactive_profiles[bus_idx] = _build_profile_row(q_row)

        if abs(p_peak) > 0 or abs(q_peak) > 0:
            pp.create_load(
                net,
                bus=int(bus_idx),
                p_mw=p_mean / 1000.0,
                q_mvar=q_mean / 1000.0,
                name=f"load_{bus_idx}",
            )

    original_edge_to_line_idx = {
        int(row["EdgeNo"]): int(row[edge_map_df.columns[0]])
        for _, row in edge_map_df.iterrows()
        if not pd.isna(row["EdgeNo"])
    }

    inter_feeder_switch_map: Dict[str, List[Dict[str, object]]] = {}
    seen_links = set()

    for _, row in tie_edge_df.iterrows():
        original_edge_no = int(row["EdgeNo"])
        line_idx = original_edge_to_line_idx.get(original_edge_no)
        if line_idx is None:
            continue

        switch_pair = line_to_switch_ids.get(line_idx, [line_idx])
        from_name = str(row["F-feeder"]).strip()
        to_name = str(row["T-feeder"]).strip()
        from_feeder = feeder_name_to_id.get(from_name)
        to_feeder = feeder_name_to_id.get(to_name)
        if from_feeder is None or to_feeder is None:
            continue

        from_bus_raw = int(row["F-Bus"])
        to_bus_raw = int(row["T-Bus"])
        from_bus = original_to_simplified.get(from_bus_raw)
        to_bus = original_to_simplified.get(to_bus_raw)
        if from_bus is None or to_bus is None:
            continue

        directions = [
            (from_feeder, to_feeder, from_bus, to_bus),
            (to_feeder, from_feeder, to_bus, from_bus),
        ]
        for home_feeder, peer_feeder, bus1, bus2 in directions:
            dedupe_key = (home_feeder, peer_feeder, line_idx, tuple(switch_pair))
            if dedupe_key in seen_links:
                continue
            seen_links.add(dedupe_key)
            inter_feeder_switch_map.setdefault(str(home_feeder), []).append(
                {
                    "with_feeder": peer_feeder,
                    "switch_pair": switch_pair,
                    "line": line_idx,
                    "bus1": bus1,
                    "bus2": bus2,
                }
            )

    loads_payload = {
        "p_active_peak": p_active_peak,
        "q_reactive_peak": q_reactive_peak,
        "p_active_mean": p_active_mean,
        "q_reactive_mean": q_reactive_mean,
        "p_active_profiles": p_active_profiles,
        "q_reactive_profiles": q_reactive_profiles,
        "pv_capacity": [0.0] * len(node_indices),
        "pv_output_profiles": [[0.0] * (7 * len(PROFILE_HOURS)) for _ in node_indices],
        "has_pv": [False] * len(node_indices),
        "bus_types": ["unknown"] * len(node_indices),
        "description": f"{feeder_dir.name} converted from raw feeder-group Excel bundle",
    }

    feeders_payload = {
        "feeders": feeders,
        "feeder_map": feeder_map,
        "root_nodes": root_nodes,
        "feeder_names": feeder_names,
    }

    summary = {
        "group_name": feeder_dir.name,
        "bus_count": len(net.bus),
        "line_count": len(net.line),
        "switch_count": len(net.switch),
        "load_count": len(net.load),
        "root_count": len(root_nodes),
        "feeder_count": len(feeders),
        "feeder_names": feeder_names,
        "tie_link_count": sum(len(v) for v in inter_feeder_switch_map.values()),
        "source_dir": str(feeder_dir),
        "output_dir": str(output_dir),
    }

    pp.to_json(net, output_dir / "network.json")
    (output_dir / "feeders.json").write_text(
        json.dumps(feeders_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "inter_feeder_switch_map.json").write_text(
        json.dumps(inter_feeder_switch_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "loads.json").write_text(
        json.dumps(loads_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return summary


def discover_feeder_groups(source_root: Path | str) -> List[Path]:
    source_root = Path(source_root)
    return sorted(
        [path for path in source_root.iterdir() if path.is_dir() and path.name.startswith("馈线组")],
        key=lambda path: natural_sort_key(path.name),
    )
