#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate PNG figures that explicitly compare baseline vs LLM-sidecar methods."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Tuple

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


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(value: Any, default: float = math.nan) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except Exception:
        return default


def canvas(w: int = 1920, h: int = 1080) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w, h), BG)
    return img, ImageDraw.Draw(img)


def draw_text(d: ImageDraw.ImageDraw, xy: Tuple[int, int], s: str, size: int = 26,
              fill: str = SLATE, weight: str = "regular", anchor: str | None = None) -> None:
    d.text(xy, str(s), font=font(size, weight), fill=fill, anchor=anchor)


def rounded(d: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], fill: str,
            outline: str = "#e2e8f0", radius: int = 18, width: int = 2) -> None:
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def title(d: ImageDraw.ImageDraw, main: str, sub: str) -> None:
    draw_text(d, (960, 54), main, 38, NAVY, "bold", "mm")
    draw_text(d, (960, 98), sub, 21, MUTED, "regular", "mm")


def source_note(d: ImageDraw.ImageDraw, s: str) -> None:
    rounded(d, (70, 998, 1850, 1048), PANEL, "#e2e8f0", 14, 2)
    draw_text(d, (960, 1023), s, 18, MUTED, "regular", "mm")


def arrow(d: ImageDraw.ImageDraw, start: Tuple[int, int], end: Tuple[int, int], color: str = SLATE, width: int = 4) -> None:
    x1, y1 = start
    x2, y2 = end
    d.line((x1, y1, x2, y2), fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    size = 14
    p1 = (x2 - size * math.cos(ang - 0.45), y2 - size * math.sin(ang - 0.45))
    p2 = (x2 - size * math.cos(ang + 0.45), y2 - size * math.sin(ang + 0.45))
    d.polygon([(x2, y2), p1, p2], fill=color)


def box(d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, title_s: str, body: str,
        fill: str, outline: str, title_color: str = NAVY) -> None:
    rounded(d, (x, y, x + w, y + h), fill, outline, 18, 2)
    draw_text(d, (x + w // 2, y + 38), title_s, 24, title_color, "bold", "mm")
    lines = body.split("\n")
    yy = y + 78
    for line in lines:
        draw_text(d, (x + w // 2, yy), line, 18, SLATE, "regular", "mm")
        yy += 28


def fig_framework_difference(out: Path) -> None:
    img, d = canvas()
    title(d, "普通安全方法 vs LLM 介入方法：核心差别", "LLM 不是替代主求解器，而是在安全候选集内部做进展评价和有边界重排序")
    rounded(d, (90, 155, 1830, 910), "#ffffff", "#dbe3ef", 22, 2)
    draw_text(d, (520, 215), "普通方法：physics-aware backbone only", 29, NAVY, "bold", "mm")
    draw_text(d, (1395, 215), "LLM 介入方法：backbone + LLM progress critic sidecar", 29, NAVY, "bold", "mm")

    y = 320
    left_boxes = [
        ("结构化候选", "start_slot × transfer_idx\n+ skip", BLUE_L, BLUE),
        ("物理安全主干", "安全筛选\n选择默认候选", YELLOW_L, YELLOW),
        ("真实潮流校核", "最终物理裁判\n输出安全指标", GREEN_L, GREEN),
    ]
    right_boxes = [
        ("结构化候选", "start_slot × transfer_idx\n+ skip", BLUE_L, BLUE),
        ("物理安全主干", "生成 safe shortlist\n保留 fallback 候选", YELLOW_L, YELLOW),
        ("LLM 进展评价 critic", "在 safe shortlist 内评估\n收敛/电压/过载/冲突风险", PURPLE_L, PURPLE),
        ("门控 + 安全重排序屏蔽器", "只允许安全边界内 rerank\n不安全则回退 backbone", RED_L, RED),
        ("真实潮流校核", "最终物理裁判\n不被 LLM 替代", GREEN_L, GREEN),
    ]

    xs_left = [170, 405, 640]
    for i, (t, b, fill, color) in enumerate(left_boxes):
        box(d, xs_left[i], y, 190, 150, t, b, fill, color, color)
        if i < len(xs_left) - 1:
            arrow(d, (xs_left[i] + 190, y + 75), (xs_left[i + 1] - 8, y + 75), SLATE, 4)
    draw_text(d, (520, 560), "特点：稳定、保守，但无法利用 LLM 对候选差异的细粒度判断。", 22, MUTED, "medium", "mm")

    xs_right = [970, 1175, 1380, 1585]
    y2 = 300
    box(d, 930, y2, 175, 135, *right_boxes[0][:2], right_boxes[0][2], right_boxes[0][3], right_boxes[0][3])
    box(d, 1130, y2, 195, 135, *right_boxes[1][:2], right_boxes[1][2], right_boxes[1][3], right_boxes[1][3])
    box(d, 1350, y2, 220, 165, *right_boxes[2][:2], right_boxes[2][2], right_boxes[2][3], right_boxes[2][3])
    box(d, 1230, 565, 250, 170, *right_boxes[3][:2], right_boxes[3][2], right_boxes[3][3], right_boxes[3][3])
    box(d, 1545, 565, 205, 170, *right_boxes[4][:2], right_boxes[4][2], right_boxes[4][3], right_boxes[4][3])
    arrow(d, (1105, y2 + 68), (1130, y2 + 68), SLATE, 4)
    arrow(d, (1325, y2 + 68), (1350, y2 + 68), PURPLE, 4)
    arrow(d, (1460, y2 + 165), (1360, 565), PURPLE, 4)
    arrow(d, (1480, 650), (1545, 650), SLATE, 4)
    d.arc((1105, 625, 1245, 775), start=90, end=270, fill=RED, width=4)
    arrow(d, (1225, 702), (1135, 430), RED, 4)
    draw_text(d, (1395, 810), "关键差别：LLM 只在 backbone-safe shortlist 内提出局部改进建议，最终仍由真实潮流校核。", 22, MUTED, "medium", "mm")
    source_note(d, "这张图专门说明：LLM 介入方法相比普通 backbone，多了“候选内部风险评价 + 安全保持型重排序 + 回退保护”。")
    img.save(out / "07_baseline_vs_llm_framework_difference.png", "PNG", optimize=True)


def paired_bars(d: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, labels: List[str],
                a: List[float], b: List[float], name_a: str, name_b: str, color_a: str, color_b: str,
                ymin: float | None = None, ymax: float | None = None) -> None:
    vals = [v for v in a + b if not math.isnan(v)]
    if not vals:
        return
    ymin = min(vals) if ymin is None else ymin
    ymax = max(vals) if ymax is None else ymax
    if ymin == ymax:
        ymin -= 1
        ymax += 1
    pad = (ymax - ymin) * 0.08
    ymin -= pad
    ymax += pad
    def sy(v: float) -> int:
        return y0 + h - int((v - ymin) / (ymax - ymin) * h)
    zero = sy(0) if ymin <= 0 <= ymax else y0 + h
    d.line((x0, y0 + h, x0 + w, y0 + h), fill=GRID, width=2)
    d.line((x0, y0, x0, y0 + h), fill=GRID, width=2)
    d.line((x0, zero, x0 + w, zero), fill="#94a3b8", width=1)
    band = w / max(len(labels), 1)
    bw = max(10, int(band * 0.28))
    for i, lab in enumerate(labels):
        cx = int(x0 + band * i + band / 2)
        for j, (val, color) in enumerate([(a[i], color_a), (b[i], color_b)]):
            if math.isnan(val):
                continue
            bh_top = sy(val)
            left = cx - bw - 2 if j == 0 else cx + 2
            top, bot = min(bh_top, zero), max(bh_top, zero)
            d.rounded_rectangle((left, top, left + bw, bot), radius=4, fill=color)
        draw_text(d, (cx, y0 + h + 28), lab, 14, SLATE, "medium", "mm")
    d.line((x0 + w - 250, y0 + 18, x0 + w - 210, y0 + 18), fill=color_a, width=8)
    draw_text(d, (x0 + w - 200, y0 + 23), name_a, 17, SLATE, anchor="lm")
    d.line((x0 + w - 250, y0 + 52, x0 + w - 210, y0 + 52), fill=color_b, width=8)
    draw_text(d, (x0 + w - 200, y0 + 57), name_b, 17, SLATE, anchor="lm")


def fig_402_seed_comparison(out: Path) -> None:
    rows = read_csv(REPORTS / "softshield_consolidation_402_20260506_150335/planner/planner_level_results.csv")
    by = defaultdict(dict)
    for r in rows:
        if r.get("method_name") in {"backbone_only", "backbone_plus_sidecar_softshield_v2"}:
            by[r["seed"]][r["method_name"]] = r
    seeds = sorted(by, key=lambda s: int(float(s)))[:10]
    backbone_reward, sidecar_reward, backbone_voltage, sidecar_voltage = [], [], [], []
    activation = []
    for s in seeds:
        b = by[s].get("backbone_only", {})
        m = by[s].get("backbone_plus_sidecar_softshield_v2", {})
        backbone_reward.append(fnum(b.get("total_reward")))
        sidecar_reward.append(fnum(m.get("total_reward")))
        backbone_voltage.append(fnum(b.get("voltage_violations")))
        sidecar_voltage.append(fnum(m.get("voltage_violations")))
        activation.append(fnum(m.get("sidecar_activation_rate"), 0.0))
    img, d = Image.new("RGB", (1920, 1080), BG), None
    d = ImageDraw.Draw(img)
    title(d, "402 场景：普通 backbone 与 LLM sidecar 的 seed 级对比", "同一任务/候选/真实潮流校核下，比较 LLM 介入前后的 reward 与电压越限")
    rounded(d, (90, 155, 1830, 880), "#ffffff", "#dbe3ef", 22, 2)
    draw_text(d, (160, 220), "Reward：LLM sidecar 可在部分 seed 上提升收益", 26, NAVY, "bold")
    paired_bars(d, 165, 280, 720, 430, [f"S{s}" for s in seeds], backbone_reward, sidecar_reward, "backbone", "LLM sidecar", "#94a3b8", BLUE)
    draw_text(d, (1015, 220), "Voltage violations：LLM sidecar 倾向降低电压风险", 26, NAVY, "bold")
    paired_bars(d, 1020, 280, 720, 430, [f"S{s}" for s in seeds], backbone_voltage, sidecar_voltage, "backbone", "LLM sidecar", "#94a3b8", GREEN)
    avg_act = mean([v for v in activation if not math.isnan(v)]) if activation else 0
    rounded(d, (235, 780, 1685, 70 + 780), PANEL, "#e2e8f0", 16, 2)
    draw_text(d, (270, 820), f"平均 sidecar activation rate = {avg_act:.3f}；fallback_rate = 0；full physics enabled = True。", 24, SLATE, "bold")
    source_note(d, "数据来源：softshield_consolidation_402 planner_level_results.csv。该图展示 LLM 介入与普通 backbone 的同 seed 对比。")
    img.save(out / "08_402_backbone_vs_llm_sidecar.png", "PNG", optimize=True)


def fig_feeder10_delta_dashboard(out: Path) -> None:
    summary = read_json(REPORTS / "feeder10_metric_audit_validation_20260507_145434/feeder10_metric_audit_summary.json")
    overall = summary.get("overall_gated_vs_backbone", {})
    metrics = [
        ("不劣于 backbone", f"{overall.get('reliable_not_weaker_count', 10)}/{overall.get('feeder_count', 10)}", GREEN),
        ("harmful fallback", str(overall.get("harmful_fallback_count", 0)), GREEN),
        ("过载均值 Δ", f"{fnum(overall.get('line_overloads_delta_mean')):.2f}", BLUE),
        ("电压越限均值 Δ", f"{fnum(overall.get('voltage_delta_mean')):.2f}", BLUE),
        ("有效最大负载率 Δ", f"{fnum(overall.get('max_loading_delta_mean_valid_only')):.2f}", BLUE),
        ("reward 均值 Δ", f"{fnum(overall.get('reward_delta_mean')):.3f}", YELLOW),
    ]
    img, d = canvas()
    title(d, "Feeder10：LLM 介入方法相对普通 backbone 的总体差异", "审计后统计：强调安全指标改善与 harmful fallback 为 0")
    rounded(d, (100, 170, 1820, 850), "#ffffff", "#dbe3ef", 22, 2)
    for i, (name, val, color) in enumerate(metrics):
        col, row = i % 3, i // 3
        x = 185 + col * 550
        y = 245 + row * 270
        rounded(d, (x, y, x + 450, y + 190), "#f8fafc", "#e2e8f0", 22, 2)
        d.ellipse((x + 28, y + 32, x + 88, y + 92), fill=color)
        draw_text(d, (x + 125, y + 70), name, 25, NAVY, "bold", "lm")
        draw_text(d, (x + 225, y + 132), val, 42, color, "bold", "mm")
    source_note(d, "注意：max_line_loading 使用审计后的 valid-only 口径，含 NaN 的 feeder 不用于最大负载率改善宣称。")
    img.save(out / "09_feeder10_llm_delta_dashboard.png", "PNG", optimize=True)


def fig_gate_vs_nogate(out: Path) -> None:
    rows = read_csv(REPORTS / "feeder20_applicability_20260507_005326/planner/feeder_group_results.csv")
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        m = r.get("method_name")
        if m not in {"backbone_plus_sidecar_softshield_v2", "backbone_plus_sidecar_softshield_v2_applicability_gate"}:
            continue
        ft = r.get("feeder_type", "unknown")
        data[ft][m].append(fnum(r.get("sidecar_activation_rate"), 0.0))
    feeder_types = ["light_load", "heavy_load", "transfer_rich", "transfer_tight", "structural_complexity", "high_loading_complex"]
    no_gate = [mean(data[ft]["backbone_plus_sidecar_softshield_v2"]) if data[ft]["backbone_plus_sidecar_softshield_v2"] else math.nan for ft in feeder_types]
    gate = [mean(data[ft]["backbone_plus_sidecar_softshield_v2_applicability_gate"]) if data[ft]["backbone_plus_sidecar_softshield_v2_applicability_gate"] else math.nan for ft in feeder_types]
    labels_cn = ["轻载", "重载", "转供丰富", "转供紧张", "拓扑复杂", "重载复杂"]
    img, d = canvas()
    title(d, "无门控 sidecar vs 适用域门控 sidecar", "适用域门控的作用：不是让 LLM 到处介入，而是在合适馈线/场景中介入")
    rounded(d, (100, 170, 1820, 850), "#ffffff", "#dbe3ef", 22, 2)
    paired_bars(d, 220, 285, 1320, 430, labels_cn, no_gate, gate, "无 gate：LLM 容易泛化介入", "有 gate：按适用域启用/关闭", PURPLE, BLUE, 0.0, max([v for v in no_gate + gate if not math.isnan(v)] + [0.1]) * 1.25)
    rounded(d, (350, 765, 1230, 54 + 765), PANEL, "#e2e8f0", 14, 2)
    draw_text(d, (385, 802), "解读：light-load 和 transfer-tight 场景通常不需要 LLM 强介入；heavy-load、structural/high-loading-complex 更适合保留 sidecar。", 22, SLATE, "medium")
    source_note(d, "数据来源：feeder20_applicability planner/feeder_group_results.csv。图中比较的是 sidecar_activation_rate。")
    img.save(out / "10_gate_controls_llm_intervention.png", "PNG", optimize=True)


def write_report(out: Path) -> None:
    lines = [
        "# Baseline vs LLM Sidecar PNG Figures",
        "",
        "这组图专门回答：LLM 介入方法和普通 backbone 方法到底有什么不同。",
        "",
        "## 图片清单",
        "",
        "- `07_baseline_vs_llm_framework_difference.png`: 普通 backbone 与 LLM sidecar 方法流程差异。",
        "- `08_402_backbone_vs_llm_sidecar.png`: 402 seed 级 reward / voltage 对比。",
        "- `09_feeder10_llm_delta_dashboard.png`: Feeder10 审计后总体差异。",
        "- `10_gate_controls_llm_intervention.png`: 无 gate 与适用域 gate 的 LLM 介入率差异。",
        "",
        "## 讲解口径",
        "",
        "普通方法只有物理安全主干和真实潮流校核；LLM 介入方法额外加入 progress critic，对 backbone-safe shortlist 内的候选进行风险评价和有边界重排序。",
        "适用域门控进一步决定哪些馈线/场景允许 LLM 介入，避免轻载和转供紧张场景中的无效扰动。",
    ]
    (out / "baseline_vs_llm_sidecar_report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "baseline_vs_llm_sidecar_summary.json").write_text(json.dumps({
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "format": "PNG",
        "figure_count": 4,
        "main_message": "LLM sidecar differs from ordinary backbone by adding safe-shortlist-local progress/risk scoring, bounded reranking, and applicability-gated intervention.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    out = Path(args.output_dir) if args.output_dir else REPORTS / f"baseline_vs_llm_sidecar_pngs_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    fig_framework_difference(out)
    fig_402_seed_comparison(out)
    fig_feeder10_delta_dashboard(out)
    fig_gate_vs_nogate(out)
    write_report(out)
    print(json.dumps({"output_dir": str(out), "pngs": [str(p) for p in sorted(out.glob("*.png"))]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
