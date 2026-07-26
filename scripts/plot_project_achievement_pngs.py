#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate raster PNG figures for project achievement presentation.

This script intentionally uses Pillow instead of matplotlib because the local
matplotlib stack is not usable in the current environment. The output figures
are PPT-ready PNGs, not SVGs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_MED = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

NAVY = "#0f172a"
SLATE = "#334155"
MUTED = "#64748b"
GRID = "#cbd5e1"
BG = "#ffffff"
PANEL = "#f8fafc"
BLUE = "#2563eb"
BLUE_L = "#dbeafe"
GREEN = "#16a34a"
GREEN_L = "#dcfce7"
RED = "#dc2626"
RED_L = "#fee2e2"
YELLOW = "#d97706"
YELLOW_L = "#fef3c7"
PURPLE = "#7c3aed"
PURPLE_L = "#ede9fe"
CYAN = "#0891b2"
CYAN_L = "#cffafe"


def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if weight == "bold" else FONT_MED if weight == "medium" else FONT_REG
    return ImageFont.truetype(path, size=size)


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(value: Any, default: float = math.nan) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except Exception:
        return default


def draw_text(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], s: str, size: int = 28,
              fill: str = SLATE, weight: str = "regular", anchor: str | None = None) -> None:
    draw.text(xy, str(s), fill=fill, font=font(size, weight), anchor=anchor)


def text_size(draw: ImageDraw.ImageDraw, s: str, size: int, weight: str = "regular") -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), str(s), font=font(size, weight))
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def wrap_text(draw: ImageDraw.ImageDraw, s: str, max_width: int, size: int, weight: str = "regular") -> List[str]:
    chars = list(str(s))
    lines: List[str] = []
    cur = ""
    for ch in chars:
        test = cur + ch
        if text_size(draw, test, size, weight)[0] <= max_width or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def rounded(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], fill: str, outline: str = "#e2e8f0",
            radius: int = 18, width: int = 2) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def title(draw: ImageDraw.ImageDraw, main: str, sub: str, w: int) -> None:
    draw_text(draw, (w // 2, 52), main, 38, NAVY, "bold", "mm")
    draw_text(draw, (w // 2, 98), sub, 21, MUTED, "regular", "mm")


def save(img: Image.Image, path: Path) -> None:
    img.save(path, "PNG", optimize=True)


def canvas(w: int = 1920, h: int = 1080) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w, h), BG)
    return img, ImageDraw.Draw(img)


def source_note(draw: ImageDraw.ImageDraw, text: str, w: int, h: int) -> None:
    rounded(draw, (70, h - 82, w - 70, h - 36), PANEL, "#e2e8f0", 14, 2)
    draw_text(draw, (w // 2, h - 59), text, 18, MUTED, "regular", "mm")


def figure_overview(out: Path) -> None:
    f10 = read_json(REPORTS / "feeder10_metric_audit_validation_20260507_145434/feeder10_metric_audit_summary.json")
    f20 = read_json(REPORTS / "feeder20_applicability_20260507_005326/feeder20_applicability_summary.json")
    f30 = read_json(REPORTS / "feeder30_formal_resume_20260507_133955/feeder30_formal_resume_summary.json")
    soft = read_json(REPORTS / "softshield_consolidation_402_20260506_150335/softshield_consolidation_summary.json")
    img, d = canvas()
    title(d, "目前项目成果总览", "安全主干 + LLM 进展评价侧车 + 安全保持型重排序屏蔽器 + 适用域门控", 1920)
    steps = [
        ("402-only", "侧车机制验证", "softshield_v2 保留为 402 默认研究主线\nfallback≈0，允许进入 5 组验证", GREEN, str(soft.get("next_scope", "受控扩展"))),
        ("Feeder10", "审计后 GO", f"{f10.get('reliable_not_weaker_count', 0)}/{f10.get('feeder_count', 10)} 不劣于 backbone\nharmful fallback = {f10.get('harmful_fallback_count', 0)}", BLUE, "converted/simplified validation"),
        ("Feeder20", "GO", f"{f20.get('not_weaker_feeder_count', 0)}/{f20.get('feeder_count', 20)} 不劣于 backbone\nsafety regression = {f20.get('safety_regression_count', 0)}", PURPLE, "允许扩到 feeder30"),
        ("Feeder30", "PARTIAL-GO", f"{f30.get('completed_feeder_count', 0)}/30 完成，{f30.get('not_weaker_feeder_count', 0)} 组不劣于 backbone\nsafety regression = {f30.get('safety_regression_count', 0)}，harmful fallback = {f30.get('harmful_fallback_count', 0)}", YELLOW, "6 组为 physics_slow，需继续补跑"),
    ]
    x0, y0, cw, ch, gap = 105, 180, 390, 270, 45
    for i, (name, status, desc, color, foot) in enumerate(steps):
        x = x0 + i * (cw + gap)
        rounded(d, (x, y0, x + cw, y0 + ch), "#ffffff", "#cbd5e1", 22, 2)
        d.ellipse((x + 28, y0 + 28, x + 86, y0 + 86), fill=color)
        draw_text(d, (x + 57, y0 + 58), str(i + 1), 25, "#ffffff", "bold", "mm")
        draw_text(d, (x + 105, y0 + 50), name, 30, NAVY, "bold")
        draw_text(d, (x + 105, y0 + 88), status, 23, color, "bold")
        yy = y0 + 135
        for line in desc.split("\n"):
            draw_text(d, (x + 30, yy), line, 20, SLATE, "medium")
            yy += 34
        d.line((x + 28, y0 + ch - 58, x + cw - 28, y0 + ch - 58), fill="#e2e8f0", width=2)
        for j, line in enumerate(wrap_text(d, foot, cw - 56, 17)):
            draw_text(d, (x + 30, y0 + ch - 30 + j * 22), line, 17, MUTED)
        if i < len(steps) - 1:
            d.line((x + cw + 8, y0 + ch // 2, x + cw + gap - 8, y0 + ch // 2), fill=MUTED, width=4)
            d.polygon([(x + cw + gap - 8, y0 + ch // 2), (x + cw + gap - 24, y0 + ch // 2 - 10), (x + cw + gap - 24, y0 + ch // 2 + 10)], fill=MUTED)

    rounded(d, (140, 535, 1780, 885), "#f8fafc", "#e2e8f0", 22, 2)
    draw_text(d, (180, 590), "可以在中期展示中强调的核心成果", 30, NAVY, "bold")
    bullets = [
        ("问题边界清楚", "固定工期任务的 start_slot + transfer_idx 候选选择，不是完整排程黑盒。"),
        ("LLM 角色清楚", "LLM 经 LoRA/偏好学习后作为 progress critic，只在安全候选集内做局部评价。"),
        ("安全机制闭环", "物理安全 backbone 保底，安全保持型重排序屏蔽器限制 LLM 介入，最终真实潮流校核裁判。"),
        ("泛化验证推进", "402 → 10 → 20 converted feeder groups 形成连续证据；feeder30 已完成 24 组且无 safety regression。"),
    ]
    yy = 650
    for head, body in bullets:
        d.ellipse((185, yy - 18, 215, yy + 12), fill=GREEN)
        draw_text(d, (235, yy), head, 23, NAVY, "bold")
        draw_text(d, (430, yy), body, 23, SLATE)
        yy += 58
    source_note(d, "注：converted feeder controlled validation 不能表述为实际工程验证；actual feeder pilot 仍是 readiness/preflight 阶段。", 1920, 1080)
    save(img, out / "00_project_achievement_overview.png")


def bar_stacked(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, values: List[Tuple[str, int, str]], max_total: int) -> None:
    cur = y + h
    for label, value, color in values:
        bh = int(h * value / max_total) if max_total else 0
        cur -= bh
        draw.rounded_rectangle((x, cur, x + w, cur + bh), radius=6, fill=color)
        if bh > 26:
            draw_text(draw, (x + w // 2, cur + bh // 2), str(value), 17, "#ffffff", "bold", "mm")


def figure_sample_bank(out: Path) -> None:
    configs = [
        ("medium", read_json(REPORTS / "llm_sample_bank_402_medium_20260421/sample_bank/sample_bank_summary.json")),
        ("scaleup", read_json(REPORTS / "llm_sample_bank_402_scaleup_20260421/sample_bank/sample_bank_summary.json")),
        ("xlarge", read_json(REPORTS / "llm_sample_bank_402_xlarge_20260421/sample_bank/sample_bank_summary.json")),
    ]
    img, d = canvas()
    title(d, "历史物理样本库构成", "候选样本和成对偏好样本来自历史方案与真实物理校核结果", 1920)
    panels = [
        ("单候选样本", "candidate_bucket_breakdown", [("strong_negative", RED), ("boundary", YELLOW), ("strong_positive", GREEN)]),
        ("成对偏好样本", "pair_bucket_breakdown", [("teacher_disagreement", PURPLE), ("failure_seed", RED), ("boundary", YELLOW)]),
    ]
    for pi, (ptitle, key, keys) in enumerate(panels):
        px = 120 + pi * 880
        rounded(d, (px, 165, px + 780, 820), "#ffffff", "#dbe3ef", 22, 2)
        draw_text(d, (px + 40, 215), ptitle, 30, NAVY, "bold")
        max_total = max(1, *[sum(int((cfg.get(key, {}) or {}).get(k, 0)) for k, _ in keys) for _, cfg in configs])
        chart_x, chart_y, chart_w, chart_h = px + 100, 290, 560, 390
        d.line((chart_x, chart_y + chart_h, chart_x + chart_w, chart_y + chart_h), fill=GRID, width=2)
        for i in range(4):
            gy = chart_y + chart_h - int(chart_h * i / 3)
            d.line((chart_x, gy, chart_x + chart_w, gy), fill="#e2e8f0", width=1)
            draw_text(d, (chart_x - 15, gy), f"{int(max_total*i/3)}", 15, MUTED, anchor="rm")
        band = chart_w // 3
        for i, (name, cfg) in enumerate(configs):
            x = chart_x + i * band + 58
            vals = [(k, int((cfg.get(key, {}) or {}).get(k, 0)), c) for k, c in keys]
            total = sum(v for _, v, _ in vals)
            bar_stacked(d, x, chart_y, 90, chart_h, vals, max_total)
            draw_text(d, (x + 45, chart_y - 20), f"n={total}", 18, SLATE, "bold", "mm")
            draw_text(d, (x + 45, chart_y + chart_h + 38), name, 20, SLATE, "bold", "mm")
        ly = 725
        for j, (k, c) in enumerate(keys):
            lx = px + 80 + j * 230
            rounded(d, (lx, ly, lx + 24, ly + 24), c, c, 4, 1)
            draw_text(d, (lx + 34, ly + 19), k, 17, SLATE)
    source_note(d, "展示要点：历史案例被分成安全优选、风险、边界、困难种子和教师分歧样本，为 LLM critic 学习安全边界提供数据基础。", 1920, 1080)
    save(img, out / "01_historical_sample_bank.png")


def figure_finetuning(out: Path) -> None:
    mixed = read_json(REPORTS / "mixed_physics_preference_402_gpu_20260419_234500/training_summary.json")
    pref = read_json(REPORTS / "plan_preference_dataset_402_gpu_20260419_223837/preference_train_gpu/training_summary.json")
    frozen = read_json(REPORTS / "mixed_physics_preference_frozen_402_gpu_20260420_001200/training_summary.json")
    critic = read_json(REPORTS / "llm_sample_bank_402_xlarge_20260421/critic_train_smoke/training_summary.json")
    img, d = canvas()
    title(d, "LLM Progress Critic 微调数据与训练摘要", "微调目标是物理进展/风险评价，不是让 LLM 直接生成检修计划", 1920)
    rounded(d, (120, 170, 910, 840), "#ffffff", "#dbe3ef", 22, 2)
    draw_text(d, (170, 225), "混合监督数据", 32, NAVY, "bold")
    vals = [
        ("历史物理样本", int(mixed.get("legacy_row_count", 0)), YELLOW),
        ("402 偏好样本", int(mixed.get("preference_row_count", 0)), BLUE),
    ]
    max_v = max(v for _, v, _ in vals)
    x0, y0, bw, max_h = 250, 660, 170, 340
    for i, (label, value, color) in enumerate(vals):
        x = x0 + i * 300
        h = int(max_h * value / max_v)
        rounded(d, (x, y0 - h, x + bw, y0), color, color, 14, 1)
        draw_text(d, (x + bw // 2, y0 - h - 28), str(value), 26, NAVY, "bold", "mm")
        draw_text(d, (x + bw // 2, y0 + 42), label, 24, SLATE, "bold", "mm")
    draw_text(d, (170, 765), "训练策略：LoRA-based mixed physics-preference fine-tuning", 24, PURPLE, "bold")
    draw_text(d, (170, 805), "含义：保留物理风险识别能力，同时吸收 402 候选偏好信号。", 22, SLATE)

    rounded(d, (1010, 170, 1800, 840), "#f8fafc", "#dbe3ef", 22, 2)
    draw_text(d, (1060, 225), "可展示训练指标", 32, NAVY, "bold")
    metrics = [
        ("mixed physics-preference", f"best val loss = {fnum(mixed.get('best_val_loss')):.4f}", BLUE),
        ("pure preference", f"best val loss = {fnum(pref.get('best_val_loss')):.4f}", PURPLE),
        ("frozen physics-head", f"best val loss = {fnum(frozen.get('best_val_loss')):.4f}", YELLOW),
        ("critic-v2 multitask", f"best val loss = {fnum(critic.get('best_val_loss')):.4f}", GREEN),
        ("structured_dim", f"{critic.get('structured_dim', 29)} 个结构化数值特征", RED),
    ]
    yy = 300
    for name, val, color in metrics:
        rounded(d, (1065, yy - 28, 1095, yy + 2), color, color, 8, 1)
        draw_text(d, (1120, yy), name, 24, NAVY, "bold")
        draw_text(d, (1440, yy), val, 24, SLATE)
        yy += 74
    source_note(d, "展示口径：这里是 LLM critic 的监督/偏好微调过程，主指标是 loss 和风险/排序学习信号，不是标准 RL reward。", 1920, 1080)
    save(img, out / "02_llm_critic_finetuning.png")


def line_plot(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], series: List[Tuple[str, List[Tuple[float, float]], str]],
              ymin: float | None = None, ymax: float | None = None) -> None:
    x1, y1, x2, y2 = box
    xs = [x for _, pts, _ in series for x, y in pts if not math.isnan(y)]
    ys = [y for _, pts, _ in series for x, y in pts if not math.isnan(y)]
    if not xs or not ys:
        return
    xmin, xmax = min(xs), max(xs)
    if xmin == xmax:
        xmin -= 1
        xmax += 1
    ymin = min(ys) if ymin is None else ymin
    ymax = max(ys) if ymax is None else ymax
    if ymin == ymax:
        ymin -= 1
        ymax += 1
    for i in range(5):
        gy = y2 - int((y2 - y1) * i / 4)
        draw.line((x1, gy, x2, gy), fill="#e2e8f0", width=1)
        val = ymin + (ymax - ymin) * i / 4
        draw_text(draw, (x1 - 12, gy), f"{val:.2f}", 16, MUTED, anchor="rm")
    draw.line((x1, y2, x2, y2), fill=GRID, width=2)
    draw.line((x1, y1, x1, y2), fill=GRID, width=2)

    def sx(x: float) -> int:
        return x1 + int((x - xmin) / (xmax - xmin) * (x2 - x1))

    def sy(y: float) -> int:
        return y2 - int((y - ymin) / (ymax - ymin) * (y2 - y1))

    for name, pts, color in series:
        points = [(sx(x), sy(y)) for x, y in pts if not math.isnan(y)]
        if len(points) >= 2:
            draw.line(points, fill=color, width=5, joint="curve")
        for p in points:
            draw.ellipse((p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5), fill=color, outline="#ffffff", width=2)


def hist(path: Path, key: str) -> List[Tuple[float, float]]:
    d = read_json(path)
    return [(float(i + 1), fnum(r.get(key))) for i, r in enumerate(d.get("history", []) or [])]


def figure_learning_curves(out: Path) -> None:
    img, d = canvas()
    title(d, "训练过程中的学习指标变化", "展示候选排序学习和物理风险辅助模型的训练趋势", 1920)
    rounded(d, (110, 165, 910, 850), "#ffffff", "#dbe3ef", 22, 2)
    draw_text(d, (160, 220), "结构化候选 Actor：pair accuracy", 28, NAVY, "bold")
    series1 = [
        ("medium train", hist(REPORTS / "llm_sample_bank_402_medium_20260421/actor_train_smoke/training_summary.json", "train_pair_accuracy"), BLUE),
        ("medium val", hist(REPORTS / "llm_sample_bank_402_medium_20260421/actor_train_smoke/training_summary.json", "val_pair_accuracy"), GREEN),
        ("scaleup train", hist(REPORTS / "llm_sample_bank_402_scaleup_20260421/actor_train_smoke/training_summary.json", "train_pair_accuracy"), PURPLE),
        ("scaleup val", hist(REPORTS / "llm_sample_bank_402_scaleup_20260421/actor_train_smoke/training_summary.json", "val_pair_accuracy"), RED),
    ]
    line_plot(d, (210, 300, 820, 700), series1, 0.55, 0.86)
    legend_y = 745
    for i, (name, _, color) in enumerate(series1):
        x = 180 + (i % 2) * 330
        y = legend_y + (i // 2) * 34
        d.line((x, y, x + 42, y), fill=color, width=5)
        draw_text(d, (x + 55, y + 6), name, 18, SLATE, anchor="lm")

    rounded(d, (1010, 165, 1810, 850), "#ffffff", "#dbe3ef", 22, 2)
    draw_text(d, (1060, 220), "风险辅助模型：验证 MAE", 28, NAVY, "bold")
    series2 = [
        ("medium overload", hist(REPORTS / "llm_sample_bank_402_medium_20260421/surrogate_train_smoke/training_summary.json", "val_overload_mae"), RED),
        ("medium voltage", hist(REPORTS / "llm_sample_bank_402_medium_20260421/surrogate_train_smoke/training_summary.json", "val_voltage_mae"), BLUE),
        ("scaleup overload", hist(REPORTS / "llm_sample_bank_402_scaleup_20260421/surrogate_train_smoke/training_summary.json", "val_overload_mae"), PURPLE),
        ("scaleup voltage", hist(REPORTS / "llm_sample_bank_402_scaleup_20260421/surrogate_train_smoke/training_summary.json", "val_voltage_mae"), GREEN),
    ]
    line_plot(d, (1110, 300, 1720, 700), series2, 0.18, 0.42)
    for i, (name, _, color) in enumerate(series2):
        x = 1080 + (i % 2) * 330
        y = legend_y + (i // 2) * 34
        d.line((x, y, x + 42, y), fill=color, width=5)
        draw_text(d, (x + 55, y + 6), name, 18, SLATE, anchor="lm")
    source_note(d, "说明：这些是监督/辅助模型训练指标；LLM critic 主训练过程应展示 loss、pair accuracy 和风险误差，而不是标准 RL reward。", 1920, 1080)
    save(img, out / "03_training_learning_curves.png")


def rolling(vals: List[float], w: int) -> List[float]:
    return [mean(vals[max(0, i - w + 1): i + 1]) for i in range(len(vals))]


def figure_reward_trace(out: Path) -> None:
    rows = read_csv(REPORTS / "real_1000step_layout_20260411_190000/reward_curve_1000.csv")
    rewards = [fnum(r.get("reward")) for r in rows]
    steps = [fnum(r.get("step")) for r in rows]
    best = [fnum(r.get("best_reward_so_far")) for r in rows]
    pts1 = [(s, v) for s, v in zip(steps, rewards) if not math.isnan(s) and not math.isnan(v)]
    pts2 = [(s, v) for s, v in zip(steps, rolling(rewards, 15)) if not math.isnan(s) and not math.isnan(v)]
    pts3 = [(s, v) for s, v in zip(steps, best) if not math.isnan(s) and not math.isnan(v)]
    img, d = canvas()
    title(d, "早期迭代过程中的 Reward 变化", "单步收益、滑动平均和历史最优收益共同展示策略迭代收益趋势", 1920)
    rounded(d, (130, 165, 1790, 850), "#ffffff", "#dbe3ef", 22, 2)
    line_plot(d, (240, 260, 1640, 720), [("reward", pts1, "#93c5fd"), ("15-step mean", pts2, BLUE), ("best", pts3, RED)], 0, max([v for _, v in pts3] or [1]) * 1.08)
    draw_text(d, (940, 785), "step", 22, MUTED, "bold", "mm")
    draw_text(d, (110, 500), "reward", 22, MUTED, "bold", "mm")
    for i, (name, color) in enumerate([("单步 reward", "#93c5fd"), ("15步滑动平均", BLUE), ("历史最优 reward", RED)]):
        x = 560 + i * 260
        d.line((x, 810, x + 55, 810), fill=color, width=6)
        draw_text(d, (x + 70, 815), name, 20, SLATE, anchor="lm")
    source_note(d, "展示口径：这是早期搜索/策略迭代 reward 轨迹，可展示优化过程收益变化；不要写成 LLM critic 的标准 RL 训练曲线。", 1920, 1080)
    save(img, out / "04_iterative_reward_trace.png")


def figure_feeder10_results(out: Path) -> None:
    rows = read_csv(REPORTS / "feeder10_metric_audit_validation_20260507_145434/tables/paper_ready_result_table.csv")
    rows = [r for r in rows if r.get("method_name") == "backbone_plus_sidecar_softshield_v2_applicability_gate"]
    rows.sort(key=lambda r: int(r.get("feeder_group", "馈线组0").replace("馈线组", "") or 0))
    img, d = canvas()
    title(d, "Feeder10 审计口径下的方法效果", "相对 backbone_only：负的过载/电压 delta 表示安全指标改善；reward delta 表示收益变化", 1920)
    rounded(d, (90, 155, 1830, 870), "#ffffff", "#dbe3ef", 22, 2)
    panel_specs = [
        ("Reward Δ", "reward_delta", BLUE, 150, -1.2, 0.6),
        ("Line overload Δ", "line_overloads_delta", GREEN, 720, -210, 20),
        ("Voltage violation Δ", "voltage_violations_delta", PURPLE, 1290, -1100, 60),
    ]
    for title_txt, key, color, px, minv, maxv in panel_specs:
        draw_text(d, (px, 220), title_txt, 25, NAVY, "bold")
        x1, y1, x2, y2 = px, 285, px + 460, 735
        zero = y2 - int((0 - minv) / (maxv - minv) * (y2 - y1))
        d.line((x1, zero, x2, zero), fill="#94a3b8", width=2)
        d.line((x1, y1, x1, y2), fill=GRID, width=2)
        band = (x2 - x1) / max(len(rows), 1)
        bw = max(16, int(band * 0.58))
        for i, r in enumerate(rows):
            v = fnum(r.get(key))
            cx = int(x1 + band * i + (band - bw) / 2)
            if math.isnan(v):
                draw_text(d, (cx + bw // 2, zero - 8), "NA", 14, RED, "bold", "mm")
                continue
            yv = y2 - int((v - minv) / (maxv - minv) * (y2 - y1))
            top, bot = min(yv, zero), max(yv, zero)
            fill = color if v >= 0 else GREEN
            rounded(d, (cx, top, cx + bw, bot), fill, fill, 4, 1)
            fg = r.get("feeder_group", "").replace("馈线组", "F")
            draw_text(d, (cx + bw // 2, y2 + 28), fg, 13, SLATE, "medium", "mm")
        draw_text(d, (x1 - 8, zero), "0", 14, MUTED, anchor="rm")
        draw_text(d, (x1 - 8, y1), f"{maxv:g}", 14, MUTED, anchor="rm")
        draw_text(d, (x1 - 8, y2), f"{minv:g}", 14, MUTED, anchor="rm")
    source_note(d, "审计说明：max_line_loading 含 NaN 的馈线不用于宣称最大负载率改善；本图展示可审计的 reward、过载和电压变化。", 1920, 1080)
    save(img, out / "05_feeder10_audited_results.png")


def figure_validation_milestones(out: Path) -> None:
    f5 = read_json(REPORTS / "feeder5_applicability_20260506_174702/feeder5_applicability_summary.json")
    f10 = read_json(REPORTS / "feeder10_metric_audit_validation_20260507_145434/feeder10_metric_audit_summary.json")
    f20 = read_json(REPORTS / "feeder20_applicability_20260507_005326/feeder20_applicability_summary.json")
    f30 = read_json(REPORTS / "feeder30_formal_resume_20260507_133955/feeder30_formal_resume_summary.json")
    milestones = [
        ("5组", int(f5.get("not_weaker_feeder_count", 5)), int(f5.get("feeder_count", 5)), "GO", GREEN),
        ("10组", int(f10.get("reliable_not_weaker_count", 10)), int(f10.get("feeder_count", 10)), "AUDITED-GO", BLUE),
        ("20组", int(f20.get("not_weaker_feeder_count", 20)), int(f20.get("feeder_count", 20)), "GO", PURPLE),
        ("30组", int(f30.get("not_weaker_feeder_count", 24)), int(f30.get("target_feeder_count", 30)), "PARTIAL-GO", YELLOW),
    ]
    img, d = canvas()
    title(d, "Converted Feeder 受控验证推进情况", "结果口径：converted/simplified feeder-group controlled validation，不是实际工程验证", 1920)
    rounded(d, (120, 170, 1800, 850), "#ffffff", "#dbe3ef", 22, 2)
    max_total = 30
    x0, y0, chart_w, chart_h = 260, 285, 1250, 410
    d.line((x0, y0 + chart_h, x0 + chart_w, y0 + chart_h), fill=GRID, width=2)
    d.line((x0, y0, x0, y0 + chart_h), fill=GRID, width=2)
    for i in range(0, 31, 5):
        x = x0 + int(chart_w * i / max_total)
        d.line((x, y0, x, y0 + chart_h), fill="#e2e8f0", width=1)
        draw_text(d, (x, y0 + chart_h + 32), str(i), 16, MUTED, anchor="mm")
    band = chart_h // len(milestones)
    for i, (name, good, total, decision, color) in enumerate(milestones):
        y = y0 + i * band + 28
        draw_text(d, (x0 - 35, y + 22), name, 24, NAVY, "bold", "rm")
        rounded(d, (x0, y, x0 + chart_w, y + 48), "#f1f5f9", "#e2e8f0", 12, 1)
        good_w = int(chart_w * good / max_total)
        rounded(d, (x0, y, x0 + good_w, y + 48), color, color, 12, 1)
        draw_text(d, (x0 + good_w + 18, y + 25), f"{good}/{total} 不劣于 backbone", 21, SLATE, "bold", "lm")
        draw_text(d, (x0 + chart_w + 40, y + 25), decision, 22, color, "bold", "lm")
    rounded(d, (250, 760, 1580, 55 + 760), PANEL, "#e2e8f0", 14, 2)
    draw_text(d, (285, 796), "安全结论：10组和20组均为 0 safety regression、0 harmful fallback；30组已完成24组且同样无 safety regression，剩余6组主要为 physics_slow。", 21, SLATE, "medium")
    save(img, out / "06_feeder_validation_milestones.png")


def write_report(out: Path) -> None:
    lines = [
        "# Project Achievement PNG Figures",
        "",
        "本目录生成的是 PNG 图片，不是 SVG。适合直接插入中期展示 PPT。",
        "",
        "## 图片清单",
        "",
        "- `00_project_achievement_overview.png`: 项目成果总览。",
        "- `01_historical_sample_bank.png`: 历史物理样本库构成。",
        "- `02_llm_critic_finetuning.png`: LLM progress critic 微调数据与训练摘要。",
        "- `03_training_learning_curves.png`: 候选 actor 与风险辅助模型训练指标变化。",
        "- `04_iterative_reward_trace.png`: 早期迭代 reward 轨迹。",
        "- `05_feeder10_audited_results.png`: feeder10 审计口径下的效果展示。",
        "- `06_feeder_validation_milestones.png`: feeder5/10/20/30 受控验证推进情况。",
        "",
        "## 使用口径",
        "",
        "1. LLM critic 微调不是标准 RL reward 训练，训练图应展示 loss、pair accuracy 和风险误差。",
        "2. Reward trace 是早期搜索/策略迭代轨迹，不应称为 LLM critic 的训练 reward。",
        "3. Feeder 图表是 converted/simplified feeder controlled validation，不是实际工程验证。",
        "4. max_line_loading 存在 NaN 审计问题，展示最大负载率时必须使用审计后的有效口径。",
        "",
    ]
    (out / "png_achievement_figures_report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "png_achievement_figures_summary.json").write_text(json.dumps({
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "format": "PNG",
        "figure_count": 7,
        "warning": "Do not describe converted feeder validation as actual engineering validation.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    out = Path(args.output_dir) if args.output_dir else REPORTS / f"project_achievement_pngs_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    figure_overview(out)
    figure_sample_bank(out)
    figure_finetuning(out)
    figure_learning_curves(out)
    figure_reward_trace(out)
    figure_feeder10_results(out)
    figure_validation_milestones(out)
    write_report(out)
    print(json.dumps({"output_dir": str(out), "pngs": [str(p) for p in sorted(out.glob("*.png"))]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
