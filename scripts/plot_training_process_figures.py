#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build presentation-ready SVG figures for the current training/evaluation story.

The environment used by this project may not have a working matplotlib stack, so
this script intentionally uses only the Python standard library and writes SVG
directly. The figures are meant for a mid-term presentation: they separate
supervised critic/actor training signals from planner-level reward validation.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"

FONT = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', Arial, sans-serif"
BLUE = "#2563eb"
LIGHT_BLUE = "#dbeafe"
GREEN = "#16a34a"
LIGHT_GREEN = "#dcfce7"
YELLOW = "#d97706"
LIGHT_YELLOW = "#fef3c7"
RED = "#dc2626"
LIGHT_RED = "#fee2e2"
PURPLE = "#7c3aed"
LIGHT_PURPLE = "#ede9fe"
SLATE = "#334155"
MUTED = "#64748b"
GRID = "#cbd5e1"
BG = "#ffffff"


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: Any, default: float = math.nan) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def text(x: float, y: float, value: Any, size: int = 18, weight: int = 400,
         fill: str = SLATE, anchor: str = "start", extra: str = "") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" {extra}>{esc(value)}</text>'
    )


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str = "none",
         rx: float = 0, sw: float = 1.0, extra: str = "") -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}" {extra}/>'
    )


def line(x1: float, y1: float, x2: float, y2: float, stroke: str = SLATE,
         sw: float = 2.0, extra: str = "") -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{sw:.1f}" {extra}/>'
    )


def polyline(points: Sequence[Tuple[float, float]], stroke: str, sw: float = 3.0,
             extra: str = "") -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{stroke}" stroke-width="{sw:.1f}" stroke-linejoin="round" stroke-linecap="round" {extra}/>'


def circle(x: float, y: float, r: float, fill: str, stroke: str = "none", sw: float = 1.0) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}"/>'


def svg_wrap(width: int, height: int, body: Iterable[str]) -> str:
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<defs>",
        f"<style>text {{ font-family: {FONT}; }} .small-note {{ letter-spacing: 0; }}</style>",
        "</defs>",
        rect(0, 0, width, height, BG),
        *body,
        "</svg>",
        "",
    ])


def write_svg(path: Path, width: int, height: int, body: Iterable[str]) -> None:
    path.write_text(svg_wrap(width, height, body), encoding="utf-8")


def bar_chart_vertical(
    title: str,
    subtitle: str,
    labels: Sequence[str],
    values: Sequence[float],
    colors: Sequence[str],
    y_label: str,
    note: str = "",
    width: int = 1200,
    height: int = 720,
) -> str:
    left, right, top, bottom = 115, 60, 135, 120
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_v = max([0.0, *[v for v in values if not math.isnan(v)]])
    max_v = max_v * 1.15 if max_v > 0 else 1.0
    body: List[str] = [
        text(width / 2, 55, title, 30, 700, "#0f172a", "middle"),
        text(width / 2, 88, subtitle, 16, 400, MUTED, "middle"),
        line(left, top + plot_h, left + plot_w, top + plot_h, GRID, 1.4),
        line(left, top, left, top + plot_h, GRID, 1.4),
        text(28, top + plot_h / 2, y_label, 15, 600, MUTED, "middle", 'transform="rotate(-90 28 %.1f)"' % (top + plot_h / 2)),
    ]
    for i in range(5):
        v = max_v * i / 4
        y = top + plot_h - (v / max_v) * plot_h
        body.append(line(left, y, left + plot_w, y, "#e2e8f0", 1.0))
        body.append(text(left - 12, y + 5, f"{v:.0f}", 13, 400, MUTED, "end"))
    n = len(values)
    band = plot_w / max(n, 1)
    bar_w = min(82, band * 0.58)
    for i, (label, value, color) in enumerate(zip(labels, values, colors)):
        x = left + band * i + (band - bar_w) / 2
        h = 0 if math.isnan(value) else (value / max_v) * plot_h
        y = top + plot_h - h
        body.append(rect(x, y, bar_w, h, color, "none", 6))
        body.append(text(x + bar_w / 2, y - 10, f"{value:.0f}", 14, 700, SLATE, "middle"))
        wrapped = label.split("\\n")
        for j, part in enumerate(wrapped):
            body.append(text(x + bar_w / 2, top + plot_h + 32 + j * 18, part, 13, 500, SLATE, "middle"))
    if note:
        body.append(rect(75, height - 58, width - 150, 35, "#f8fafc", "#e2e8f0", 8))
        body.append(text(width / 2, height - 35, note, 14, 500, MUTED, "middle"))
    return svg_wrap(width, height, body)


def line_chart(
    title: str,
    subtitle: str,
    series: Sequence[Tuple[str, Sequence[Tuple[float, float]], str]],
    x_label: str,
    y_label: str,
    note: str = "",
    width: int = 1200,
    height: int = 720,
    y_min: float | None = None,
    y_max: float | None = None,
) -> str:
    left, right, top, bottom = 105, 185, 135, 110
    plot_w = width - left - right
    plot_h = height - top - bottom
    xs = [x for _, pts, _ in series for x, y in pts if not math.isnan(y)]
    ys = [y for _, pts, _ in series for x, y in pts if not math.isnan(y)]
    if not xs or not ys:
        xs, ys = [0, 1], [0, 1]
    min_x, max_x = min(xs), max(xs)
    min_y = min(ys) if y_min is None else y_min
    max_y = max(ys) if y_max is None else y_max
    if min_x == max_x:
        min_x -= 1
        max_x += 1
    if min_y == max_y:
        min_y -= 1
        max_y += 1
    pad = (max_y - min_y) * 0.08
    if y_min is None:
        min_y -= pad
    if y_max is None:
        max_y += pad

    def sx(x: float) -> float:
        return left + (x - min_x) / (max_x - min_x) * plot_w

    def sy(y: float) -> float:
        return top + plot_h - (y - min_y) / (max_y - min_y) * plot_h

    body: List[str] = [
        text(width / 2, 55, title, 30, 700, "#0f172a", "middle"),
        text(width / 2, 88, subtitle, 16, 400, MUTED, "middle"),
        line(left, top + plot_h, left + plot_w, top + plot_h, GRID, 1.4),
        line(left, top, left, top + plot_h, GRID, 1.4),
        text(width / 2, height - 35, x_label, 15, 600, MUTED, "middle"),
        text(28, top + plot_h / 2, y_label, 15, 600, MUTED, "middle", 'transform="rotate(-90 28 %.1f)"' % (top + plot_h / 2)),
    ]
    for i in range(5):
        v = min_y + (max_y - min_y) * i / 4
        y = sy(v)
        body.append(line(left, y, left + plot_w, y, "#e2e8f0", 1.0))
        body.append(text(left - 10, y + 5, f"{v:.2f}", 13, 400, MUTED, "end"))
    for i in range(5):
        v = min_x + (max_x - min_x) * i / 4
        x = sx(v)
        body.append(line(x, top + plot_h, x, top + plot_h + 7, GRID, 1.0))
        body.append(text(x, top + plot_h + 27, f"{v:.0f}", 13, 400, MUTED, "middle"))
    legend_x = left + plot_w + 25
    legend_y = top + 10
    for idx, (name, pts, color) in enumerate(series):
        clean = [(sx(x), sy(y)) for x, y in pts if not math.isnan(y)]
        if len(clean) >= 2:
            body.append(polyline(clean, color, 3.0))
        for x, y in clean:
            body.append(circle(x, y, 4.5, color, "#ffffff", 1.0))
        ly = legend_y + idx * 30
        body.append(line(legend_x, ly, legend_x + 32, ly, color, 3.0))
        body.append(text(legend_x + 42, ly + 5, name, 14, 500, SLATE))
    if note:
        body.append(rect(75, height - 72, width - 150, 34, "#f8fafc", "#e2e8f0", 8))
        body.append(text(width / 2, height - 49, note, 14, 500, MUTED, "middle"))
    return svg_wrap(width, height, body)


def plot_sample_bank(out: Path, data_index: List[Dict[str, str]]) -> None:
    configs = [
        ("medium", REPORTS / "llm_sample_bank_402_medium_20260421/sample_bank/sample_bank_summary.json"),
        ("scaleup", REPORTS / "llm_sample_bank_402_scaleup_20260421/sample_bank/sample_bank_summary.json"),
        ("xlarge", REPORTS / "llm_sample_bank_402_xlarge_20260421/sample_bank/sample_bank_summary.json"),
    ]
    rows = [(name, read_json(path), path) for name, path in configs]
    width, height = 1420, 760
    body = [
        text(width / 2, 55, "历史物理样本库规模与样本类型", 30, 700, "#0f172a", "middle"),
        text(width / 2, 88, "候选样本与成对偏好样本均由历史候选方案和真实物理校核结果整理得到", 16, 400, MUTED, "middle"),
    ]
    panels = [
        ("单候选样本", ["strong_negative", "boundary", "strong_positive"], [RED, YELLOW, GREEN], 95),
        ("成对偏好样本", ["teacher_disagreement", "failure_seed", "boundary"], [PURPLE, RED, YELLOW], 760),
    ]
    for title, keys, colors, x0 in panels:
        body.append(text(x0, 145, title, 20, 700, SLATE))
        base_y = 610
        chart_w = 560
        chart_h = 390
        max_total = max(1, *[
            sum(int((d.get("candidate_bucket_breakdown" if title.startswith("单") else "pair_bucket_breakdown", {}) or {}).get(k, 0)) for k in keys)
            for _, d, _ in rows
        ])
        body.append(line(x0, base_y, x0 + chart_w, base_y, GRID, 1.2))
        for i in range(4):
            v = max_total * i / 3
            y = base_y - (v / max_total) * chart_h
            body.append(line(x0, y, x0 + chart_w, y, "#e2e8f0", 1.0))
            body.append(text(x0 - 10, y + 4, f"{v:.0f}", 12, 400, MUTED, "end"))
        band = chart_w / len(rows)
        bar_w = 82
        for i, (name, d, path) in enumerate(rows):
            x = x0 + band * i + band / 2 - bar_w / 2
            y_cursor = base_y
            breakdown = d.get("candidate_bucket_breakdown" if title.startswith("单") else "pair_bucket_breakdown", {}) or {}
            total = 0
            for key, color in zip(keys, colors):
                value = int(breakdown.get(key, 0))
                h = value / max_total * chart_h
                y_cursor -= h
                body.append(rect(x, y_cursor, bar_w, h, color, "none", 3))
                if h > 22:
                    body.append(text(x + bar_w / 2, y_cursor + h / 2 + 5, str(value), 12, 700, "#ffffff", "middle"))
                total += value
            body.append(text(x + bar_w / 2, y_cursor - 10, f"n={total}", 13, 700, SLATE, "middle"))
            body.append(text(x + bar_w / 2, base_y + 30, name, 14, 600, SLATE, "middle"))
            data_index.append({"figure": "fig1_sample_bank_composition", "source": str(path), "usage": "sample-bank scale and bucket composition"})
        legend_y = 655
        for j, (key, color) in enumerate(zip(keys, colors)):
            lx = x0 + j * 170
            body.append(rect(lx, legend_y, 16, 16, color, "none", 3))
            body.append(text(lx + 24, legend_y + 13, key, 12, 500, SLATE))
    body.append(rect(95, 700, width - 190, 36, "#f8fafc", "#e2e8f0", 8))
    body.append(text(width / 2, 724, "展示要点：历史样本被显式划分为风险样本、边界样本、安全优选样本和困难/分歧样本，用于增强 LLM critic 的安全边界识别能力。", 14, 500, MUTED, "middle"))
    write_svg(out / "fig1_sample_bank_composition.svg", width, height, body)


def plot_finetuning_setup(out: Path, data_index: List[Dict[str, str]]) -> None:
    mixed = read_json(REPORTS / "mixed_physics_preference_402_gpu_20260419_234500/training_summary.json")
    frozen = read_json(REPORTS / "mixed_physics_preference_frozen_402_gpu_20260420_001200/training_summary.json")
    pref = read_json(REPORTS / "plan_preference_dataset_402_gpu_20260419_223837/preference_train_gpu/training_summary.json")
    critic_x = read_json(REPORTS / "llm_sample_bank_402_xlarge_20260421/critic_train_smoke/training_summary.json")
    labels = ["历史物理样本", "402 偏好样本"]
    values = [float(mixed.get("legacy_row_count", 0)), float(mixed.get("preference_row_count", 0))]
    colors = [YELLOW, BLUE]
    svg = bar_chart_vertical(
        "LLM Critic 微调数据来源",
        "402 微调采用物理保持型偏好学习：历史物理监督 + 402 候选偏好监督",
        labels,
        values,
        colors,
        "样本行数",
        "说明：这里展示的是 critic 微调数据，不是让 LLM 直接生成完整检修计划。",
        1200,
        720,
    )
    insert = [
        rect(710, 165, 405, 210, "#f8fafc", "#cbd5e1", 12),
        text(735, 200, "训练摘要", 20, 700, SLATE),
        text(735, 235, f"Mixed physics-preference best val loss: {to_float(mixed.get('best_val_loss')):.4f}", 14, 500, SLATE),
        text(735, 263, f"Pure preference best val loss: {to_float(pref.get('best_val_loss')):.4f}", 14, 500, SLATE),
        text(735, 291, f"Frozen physics-head best val loss: {to_float(frozen.get('best_val_loss')):.4f}", 14, 500, SLATE),
        text(735, 319, f"Critic-v2 multitask best val loss: {to_float(critic_x.get('best_val_loss')):.4f}", 14, 500, SLATE),
        text(735, 350, "LoRA 微调对象：LLM-based progress critic", 14, 700, PURPLE),
    ]
    svg = svg.replace("</svg>\n", "\n" + "\n".join(insert) + "\n</svg>\n")
    (out / "fig2_llm_critic_finetuning_setup.svg").write_text(svg, encoding="utf-8")
    for path in [
        "reports/mixed_physics_preference_402_gpu_20260419_234500/training_summary.json",
        "reports/plan_preference_dataset_402_gpu_20260419_223837/preference_train_gpu/training_summary.json",
        "reports/mixed_physics_preference_frozen_402_gpu_20260420_001200/training_summary.json",
        "reports/llm_sample_bank_402_xlarge_20260421/critic_train_smoke/training_summary.json",
    ]:
        data_index.append({"figure": "fig2_llm_critic_finetuning_setup", "source": path, "usage": "critic fine-tuning data and validation loss"})


def history_series(path: Path, y_key: str) -> List[Tuple[float, float]]:
    data = read_json(path)
    hist = data.get("history", []) or []
    return [(float(row.get("epoch", i + 1)), to_float(row.get(y_key))) for i, row in enumerate(hist)]


def plot_learning_curves(out: Path, data_index: List[Dict[str, str]]) -> None:
    actor_paths = {
        "medium train": (REPORTS / "llm_sample_bank_402_medium_20260421/actor_train_smoke/training_summary.json", "train_pair_accuracy", BLUE),
        "medium val": (REPORTS / "llm_sample_bank_402_medium_20260421/actor_train_smoke/training_summary.json", "val_pair_accuracy", GREEN),
        "scaleup train": (REPORTS / "llm_sample_bank_402_scaleup_20260421/actor_train_smoke/training_summary.json", "train_pair_accuracy", PURPLE),
        "scaleup val": (REPORTS / "llm_sample_bank_402_scaleup_20260421/actor_train_smoke/training_summary.json", "val_pair_accuracy", RED),
    }
    series = [(name, history_series(path, key), color) for name, (path, key, color) in actor_paths.items()]
    svg = line_chart(
        "结构化候选 Actor 的排序学习曲线",
        "Pair accuracy 表示模型能否把优选候选排在被拒绝候选之前",
        series,
        "epoch",
        "pair accuracy",
        "注：该曲线来自 actor/候选排序训练摘要，用于展示候选选择器学习过程。",
        y_min=0.55,
        y_max=0.86,
    )
    (out / "fig3_actor_pair_accuracy_curve.svg").write_text(svg, encoding="utf-8")
    for path in sorted({str(p) for p, _, _ in actor_paths.values()}):
        data_index.append({"figure": "fig3_actor_pair_accuracy_curve", "source": path, "usage": "actor pair-ranking learning curve"})

    surrogate_paths = {
        "medium overload MAE": (REPORTS / "llm_sample_bank_402_medium_20260421/surrogate_train_smoke/training_summary.json", "val_overload_mae", RED),
        "medium voltage MAE": (REPORTS / "llm_sample_bank_402_medium_20260421/surrogate_train_smoke/training_summary.json", "val_voltage_mae", BLUE),
        "scaleup overload MAE": (REPORTS / "llm_sample_bank_402_scaleup_20260421/surrogate_train_smoke/training_summary.json", "val_overload_mae", PURPLE),
        "scaleup voltage MAE": (REPORTS / "llm_sample_bank_402_scaleup_20260421/surrogate_train_smoke/training_summary.json", "val_voltage_mae", GREEN),
    }
    series2 = [(name, history_series(path, key), color) for name, (path, key, color) in surrogate_paths.items()]
    svg2 = line_chart(
        "物理风险辅助模型的验证误差变化",
        "MAE 越低表示对电压/过载风险的近似预测越准确",
        series2,
        "epoch",
        "validation MAE",
        "注：辅助模型不替代真实潮流校核，只用于训练过程和预筛信号展示。",
        y_min=0.18,
        y_max=0.42,
    )
    (out / "fig4_surrogate_risk_error_curve.svg").write_text(svg2, encoding="utf-8")
    for path in sorted({str(p) for p, _, _ in surrogate_paths.values()}):
        data_index.append({"figure": "fig4_surrogate_risk_error_curve", "source": path, "usage": "surrogate risk validation error curve"})


def rolling(values: Sequence[float], window: int = 15) -> List[float]:
    result = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        result.append(mean(values[lo:i + 1]))
    return result


def plot_reward_trace(out: Path, data_index: List[Dict[str, str]]) -> None:
    path = REPORTS / "real_1000step_layout_20260411_190000/reward_curve_1000.csv"
    rows = read_csv(path)
    pts_reward: List[Tuple[float, float]] = []
    pts_best: List[Tuple[float, float]] = []
    rewards: List[float] = []
    for row in rows:
        step = to_float(row.get("step"))
        reward = to_float(row.get("reward"))
        best = to_float(row.get("best_reward_so_far"))
        if not math.isnan(step) and not math.isnan(reward):
            rewards.append(reward)
            pts_reward.append((step, reward))
        if not math.isnan(step) and not math.isnan(best):
            pts_best.append((step, best))
    smooth = list(zip([x for x, _ in pts_reward], rolling(rewards, 15))) if rewards else []
    series = [
        ("单步 reward", pts_reward, LIGHT_BLUE),
        ("15步滑动平均", smooth, BLUE),
        ("历史最优 reward", pts_best, RED),
    ]
    svg = line_chart(
        "早期迭代过程中的 Reward 变化",
        "该图展示搜索/策略迭代过程的 reward trace；LLM critic 微调本身主要看 loss 与 pair accuracy",
        series,
        "step",
        "reward",
        "展示时建议表述为“早期迭代 reward 轨迹”，不要称为 LLM critic 的标准 RL 训练曲线。",
        y_min=0,
        y_max=max([y for _, y in pts_best] + [1]) * 1.08,
    )
    (out / "fig5_iterative_reward_trace.svg").write_text(svg, encoding="utf-8")
    data_index.append({"figure": "fig5_iterative_reward_trace", "source": str(path), "usage": "early iterative reward trace"})


def plot_post_training_validation(out: Path, data_index: List[Dict[str, str]]) -> None:
    path = REPORTS / "feeder10_metric_audit_validation_20260507_145434/tables/paper_ready_result_table.csv"
    rows = read_csv(path)
    rows = [r for r in rows if r.get("method_name") == "backbone_plus_sidecar_softshield_v2_applicability_gate"]
    rows.sort(key=lambda r: r.get("feeder_group", ""))
    width, height = 1450, 800
    body = [
        text(width / 2, 55, "训练后方法验证：Feeder10 安全指标与收益变化", 30, 700, "#0f172a", "middle"),
        text(width / 2, 88, "相对 backbone_only 的变化量；负的 overload / voltage delta 表示安全指标改善", 16, 400, MUTED, "middle"),
    ]
    x0, y0 = 105, 155
    panel_w, panel_h = 585, 500
    panels = [
        ("Reward delta", "reward_delta", BLUE, x0),
        ("Line overload delta", "line_overloads_delta", RED, x0 + 715),
    ]
    for title, key, color, px in panels:
        vals = [to_float(r.get(key)) for r in rows]
        max_abs = max(1.0, max(abs(v) for v in vals if not math.isnan(v)))
        zero_y = y0 + panel_h / 2
        body.append(text(px, 130, title, 20, 700, SLATE))
        body.append(line(px, zero_y, px + panel_w, zero_y, "#94a3b8", 1.4))
        body.append(line(px, y0, px, y0 + panel_h, GRID, 1.0))
        band = panel_w / max(len(rows), 1)
        bar_w = min(36, band * 0.62)
        for i, r in enumerate(rows):
            v = vals[i]
            x = px + band * i + (band - bar_w) / 2
            h = 0 if math.isnan(v) else abs(v) / max_abs * (panel_h / 2 - 18)
            y = zero_y - h if v >= 0 else zero_y
            fill = color if v >= 0 else GREEN
            body.append(rect(x, y, bar_w, h, fill, "none", 3))
            body.append(text(x + bar_w / 2, y0 + panel_h + 24, r.get("feeder_group", "").replace("馈线组", "F"), 11, 500, SLATE, "middle"))
        body.append(text(px - 10, zero_y + 5, "0", 12, 400, MUTED, "end"))
        body.append(text(px - 10, y0 + 8, f"+{max_abs:.1f}", 12, 400, MUTED, "end"))
        body.append(text(px - 10, y0 + panel_h, f"-{max_abs:.1f}", 12, 400, MUTED, "end"))
    body.append(rect(105, 708, width - 210, 50, "#f8fafc", "#e2e8f0", 10))
    body.append(text(width / 2, 730, "审计口径：max_line_loading 存在 NaN 的馈线不用于宣称最大负载率改善；这里优先展示 reward、过载和电压等可审计指标。", 14, 600, MUTED, "middle"))
    write_svg(out / "fig6_post_training_feeder10_validation.svg", width, height, body)
    data_index.append({"figure": "fig6_post_training_feeder10_validation", "source": str(path), "usage": "audited feeder10 post-training method validation"})


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    rows = dedupe_rows(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def dedupe_rows(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    seen = set()
    unique: List[Dict[str, str]] = []
    for row in rows:
        key = tuple((k, row.get(k, "")) for k in sorted(row))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def build_report(out_root: Path, data_index: List[Dict[str, str]]) -> None:
    data_index = dedupe_rows(data_index)
    lines = [
        "# Training Process Visualization Package",
        "",
        "## 生成内容",
        "",
        "- `fig1_sample_bank_composition.svg`: 历史物理样本库构成。",
        "- `fig2_llm_critic_finetuning_setup.svg`: LLM critic 微调数据来源与训练摘要。",
        "- `fig3_actor_pair_accuracy_curve.svg`: 结构化候选 actor 的排序学习曲线。",
        "- `fig4_surrogate_risk_error_curve.svg`: 物理风险辅助模型验证误差变化。",
        "- `fig5_iterative_reward_trace.svg`: 早期迭代 reward 轨迹。",
        "- `fig6_post_training_feeder10_validation.svg`: 训练后 feeder10 审计口径验证效果。",
        "",
        "## 展示口径建议",
        "",
        "1. LLM critic 微调属于监督/偏好学习，主训练指标应表述为 loss、pair accuracy、risk-head error，而不是标准 RL reward。",
        "2. Reward 曲线来自早期搜索/策略迭代 trace，可用于说明系统优化过程中的收益变化，但不要称为 LLM critic 的训练 reward。",
        "3. Feeder10 结果是训练后方法验证结果，用于展示 sidecar + gate 在安全优先口径下的效果。",
        "4. `max_line_loading` 曾发现 NaN 聚合问题，展示时应使用审计后的结果，不要使用未审计的 `-132.9` 这类数值。",
        "",
        "## 数据来源索引",
        "",
        "| figure | source | usage |",
        "|---|---|---|",
    ]
    for row in data_index:
        lines.append(f"| {row['figure']} | `{row['source']}` | {row['usage']} |")
    (out_root / "training_process_visualization_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_root / "training_process_visualization_summary.json").write_text(
        json.dumps({
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "figure_count": 6,
            "figures": sorted({row["figure"] for row in data_index}),
            "notes": [
                "LLM critic fine-tuning is supervised/preference learning, not standard RL reward training.",
                "Reward trace is an early iterative optimization record.",
                "Post-training feeder10 validation uses audited metrics.",
            ],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SVG figures for training process presentation.")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.output_dir) if args.output_dir else REPORTS / f"training_process_visualization_{timestamp}"
    fig_dir = out_root / "figures"
    ensure_dir(fig_dir)
    data_index: List[Dict[str, str]] = []
    plot_sample_bank(fig_dir, data_index)
    plot_finetuning_setup(fig_dir, data_index)
    plot_learning_curves(fig_dir, data_index)
    plot_reward_trace(fig_dir, data_index)
    plot_post_training_validation(fig_dir, data_index)
    write_csv(out_root / "figure_data_sources.csv", data_index)
    build_report(out_root, data_index)
    print(json.dumps({
        "output_dir": str(out_root),
        "figures": [str(p) for p in sorted(fig_dir.glob("*.svg"))],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
