#!/usr/bin/env python3
"""Generate presentation-ready feeder20 comparison charts without matplotlib.

The base conda environment currently has a NumPy/Pandas/Matplotlib ABI issue, so
this script uses only the standard library plus Pillow.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/llm_vs_no_llm_comparison_tables_20260507_171947/feeder20_llm_vs_backbone.csv"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ROOT / f"reports/feeder20_presentation_charts_{STAMP}"

W, H = 1920, 1080
BG = (250, 251, 253)
INK = (31, 41, 55)
MUTED = (100, 116, 139)
GRID = (226, 232, 240)
BLUE = (37, 99, 235)
CYAN = (6, 182, 212)
GREEN = (22, 163, 74)
RED = (220, 38, 38)
ORANGE = (234, 88, 12)
PURPLE = (124, 58, 237)
SLATE = (71, 85, 105)

TYPE_COLORS = {
    "light_load": (148, 163, 184),
    "heavy_load": (37, 99, 235),
    "transfer_rich": (22, 163, 74),
    "transfer_tight": (234, 88, 12),
    "structural_complexity": (124, 58, 237),
    "high_loading_complex": (190, 24, 93),
}

TYPE_CN = {
    "light_load": "轻载",
    "heavy_load": "重载",
    "transfer_rich": "转供丰富",
    "transfer_tight": "转供紧张",
    "structural_complexity": "拓扑复杂",
    "high_loading_complex": "高负载复杂",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    if bold:
        candidates = [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_TITLE = font(54, True)
F_SUB = font(28)
F_LABEL = font(24)
F_SMALL = font(20)
F_TINY = font(16)
F_BIG = font(42, True)


def fnum(x: str | float | int, default: float = 0.0) -> float:
    try:
        if x == "" or x is None:
            return default
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def load_rows() -> list[dict]:
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in [
            "reward_delta",
            "line_overloads_delta",
            "max_line_loading_delta",
            "voltage_violations_delta",
            "sidecar_activation_rate",
            "rerank_success_rate",
            "harmful_fallback_rate",
            "backbone_line_overloads",
            "llm_gate_line_overloads",
            "backbone_voltage_violations",
            "llm_gate_voltage_violations",
        ]:
            r[k] = fnum(r.get(k, 0))
    return rows


def canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((70, 48), title, font=F_TITLE, fill=INK)
    d.text((72, 122), subtitle, font=F_SUB, fill=MUTED)
    d.line((70, 172, W - 70, 172), fill=(203, 213, 225), width=2)
    return img, d


def save(img: Image.Image, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    img.save(path)
    return path


def draw_legend(d: ImageDraw.ImageDraw, items: list[tuple[str, tuple[int, int, int]]], x: int, y: int) -> None:
    cx = x
    for text, color in items:
        d.rounded_rectangle((cx, y, cx + 28, y + 16), radius=4, fill=color)
        d.text((cx + 36, y - 6), text, font=F_SMALL, fill=INK)
        cx += 36 + int(d.textlength(text, font=F_SMALL)) + 36


def chart_safety_bars(rows: list[dict]) -> Path:
    selected = sorted(rows, key=lambda r: r["line_overloads_delta"])
    img, d = canvas(
        "20馈线组：LLM介入后的安全收益",
        "与不用LLM的安全backbone相比；负值表示过载/电压越限减少",
    )
    x0, y0, x1, y1 = 150, 250, 1780, 900
    d.text((x0, y0 - 48), "线路过载变化 overload Δ", font=F_LABEL, fill=INK)
    d.text((1060, y0 - 48), "电压越限变化 voltage Δ", font=F_LABEL, fill=INK)

    left_w = 760
    right_x0 = 1040
    bar_h = 22
    gap = 9
    max_over = max(abs(r["line_overloads_delta"]) for r in selected) or 1
    max_volt = max(abs(r["voltage_violations_delta"]) for r in selected) or 1
    for i, r in enumerate(selected):
        y = y0 + i * (bar_h + gap)
        name = r["feeder_group"]
        c = TYPE_COLORS.get(r["feeder_type"], BLUE)
        d.text((74, y - 2), name, font=F_TINY, fill=INK)
        # overload bar
        ow = int(abs(r["line_overloads_delta"]) / max_over * left_w)
        d.rounded_rectangle((x0, y, x0 + ow, y + bar_h), radius=5, fill=c if ow else GRID)
        d.text((x0 + ow + 8, y - 2), f"{r['line_overloads_delta']:.1f}", font=F_TINY, fill=MUTED)
        # voltage bar
        vw = int(abs(r["voltage_violations_delta"]) / max_volt * 610)
        d.rounded_rectangle((right_x0, y, right_x0 + vw, y + bar_h), radius=5, fill=(14, 165, 233) if vw else GRID)
        d.text((right_x0 + vw + 8, y - 2), f"{r['voltage_violations_delta']:.0f}", font=F_TINY, fill=MUTED)

    draw_legend(d, [(TYPE_CN[k], v) for k, v in TYPE_COLORS.items()], 150, 945)
    d.text((70, 1000), "解读：高负载复杂、重载、拓扑复杂、转供丰富场景的安全收益最明显；轻载/转供紧张场景更多表现为“保持不扰动”。", font=F_LABEL, fill=INK)
    return save(img, "01_feeder20_safety_improvement_bars.png")


def chart_tradeoff_scatter(rows: list[dict]) -> Path:
    img, d = canvas(
        "安全-收益权衡图：LLM是否以牺牲收益换安全？",
        "横轴为reward提升，纵轴为overload减少；越靠右上越理想",
    )
    x0, y0, x1, y1 = 170, 250, 1720, 870
    # axes
    d.rectangle((x0, y0, x1, y1), outline=(203, 213, 225), width=2)
    rewards = [r["reward_delta"] for r in rows]
    over_improve = [-r["line_overloads_delta"] for r in rows]
    xmin, xmax = min(rewards) - 0.2, max(rewards) + 0.2
    ymin, ymax = 0, max(over_improve) * 1.12 + 1
    # zero x
    zx = x0 + int((0 - xmin) / (xmax - xmin) * (x1 - x0))
    d.line((zx, y0, zx, y1), fill=(148, 163, 184), width=2)
    for j in range(6):
        yy = y1 - int(j / 5 * (y1 - y0))
        d.line((x0, yy, x1, yy), fill=GRID, width=1)
        val = ymin + j / 5 * (ymax - ymin)
        d.text((78, yy - 13), f"{val:.0f}", font=F_SMALL, fill=MUTED)
    d.text((W // 2 - 140, 930), "reward Δ（越大越好）", font=F_LABEL, fill=INK)
    d.text((70, 210), "overload减少量（越大越好）", font=F_LABEL, fill=INK)

    for r in rows:
        x = x0 + int((r["reward_delta"] - xmin) / (xmax - xmin) * (x1 - x0))
        y = y1 - int((-r["line_overloads_delta"] - ymin) / (ymax - ymin) * (y1 - y0))
        radius = 11 + int(r["rerank_success_rate"] * 15)
        c = TYPE_COLORS.get(r["feeder_type"], BLUE)
        d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=c, outline=(255, 255, 255), width=3)
        d.text((x + radius + 5, y - 12), r["feeder_group"].replace("馈线组", ""), font=F_TINY, fill=INK)
    draw_legend(d, [(TYPE_CN[k], v) for k, v in TYPE_COLORS.items()], 170, 960)
    return save(img, "02_reward_safety_tradeoff_scatter.png")


def chart_activation_success(rows: list[dict]) -> Path:
    rows = sorted(rows, key=lambda r: r["rerank_success_rate"], reverse=True)
    img, d = canvas(
        "LLM介入有效性：介入率与重排序成功率",
        "介入率说明LLM说话频率，成功率说明LLM介入后是否真的带来有效选择",
    )
    x0, y0, x1, y1 = 120, 260, 1800, 850
    n = len(rows)
    slot = (x1 - x0) / n
    for j in range(6):
        yy = y1 - int(j / 5 * (y1 - y0))
        d.line((x0, yy, x1, yy), fill=GRID, width=1)
        d.text((70, yy - 12), f"{j*20}%", font=F_SMALL, fill=MUTED)
    for i, r in enumerate(rows):
        cx = int(x0 + i * slot + slot * 0.5)
        w = int(slot * 0.34)
        act_h = int(r["sidecar_activation_rate"] * (y1 - y0))
        suc_h = int(r["rerank_success_rate"] * (y1 - y0))
        d.rounded_rectangle((cx - w, y1 - act_h, cx - 2, y1), radius=5, fill=CYAN)
        d.rounded_rectangle((cx + 2, y1 - suc_h, cx + w, y1), radius=5, fill=GREEN)
        d.text((cx - 16, y1 + 18), r["feeder_group"].replace("馈线组", ""), font=F_TINY, fill=INK)
    d.text((x0, y1 + 65), "馈线组编号", font=F_LABEL, fill=INK)
    draw_legend(d, [("LLM介入率", CYAN), ("重排序成功率", GREEN)], 1220, 215)
    d.text((120, 940), "解读：成功率高但介入率不过高，说明LLM不是全局接管，而是在安全候选内有选择地介入。", font=F_LABEL, fill=INK)
    return save(img, "03_llm_activation_success_rates.png")


def chart_type_summary(rows: list[dict]) -> Path:
    by = defaultdict(list)
    for r in rows:
        by[r["feeder_type"]].append(r)
    order = ["light_load", "heavy_load", "transfer_rich", "transfer_tight", "structural_complexity", "high_loading_complex"]
    data = []
    for t in order:
        rs = by.get(t, [])
        if not rs:
            continue
        data.append(
            {
                "type": t,
                "over": mean([-r["line_overloads_delta"] for r in rs]),
                "volt": mean([-r["voltage_violations_delta"] for r in rs]),
                "reward": mean([r["reward_delta"] for r in rs]),
                "act": mean([r["sidecar_activation_rate"] for r in rs]),
            }
        )
    img, d = canvas(
        "按馈线类型汇总：哪里最适合启用LLM sidecar？",
        "高负载复杂、转供丰富、拓扑复杂场景收益更集中；轻载/转供紧张更多应由门控限制介入",
    )
    x0, y0, x1, y1 = 160, 285, 1760, 830
    max_over = max(x["over"] for x in data) or 1
    max_volt = max(x["volt"] for x in data) or 1
    group_w = (x1 - x0) / len(data)
    for j in range(5):
        yy = y1 - int(j / 4 * (y1 - y0))
        d.line((x0, yy, x1, yy), fill=GRID)
    for i, x in enumerate(data):
        gx = int(x0 + i * group_w + group_w * 0.12)
        bw = int(group_w * 0.18)
        over_h = int(x["over"] / max_over * (y1 - y0))
        volt_h = int(x["volt"] / max_volt * (y1 - y0))
        act_h = int(x["act"] / 0.35 * (y1 - y0))
        c = TYPE_COLORS[x["type"]]
        d.rounded_rectangle((gx, y1 - over_h, gx + bw, y1), radius=7, fill=c)
        d.rounded_rectangle((gx + bw + 10, y1 - volt_h, gx + bw * 2 + 10, y1), radius=7, fill=CYAN)
        d.rounded_rectangle((gx + bw * 2 + 20, y1 - act_h, gx + bw * 3 + 20, y1), radius=7, fill=GREEN)
        label = TYPE_CN[x["type"]]
        d.text((gx - 12, y1 + 24), label, font=F_SMALL, fill=INK)
        d.text((gx - 6, y1 + 54), f"rewardΔ {x['reward']:+.2f}", font=F_TINY, fill=MUTED)
    draw_legend(d, [("平均overload减少", BLUE), ("平均voltage减少", CYAN), ("平均介入率", GREEN)], 1030, 220)
    return save(img, "04_feeder_type_summary.png")


def chart_cumulative(rows: list[dict]) -> Path:
    rows = sorted(rows, key=lambda r: int(r["feeder_group"].replace("馈线组", "")))
    img, d = canvas(
        "随馈线组扩展的累计安全收益曲线",
        "曲线持续上升表示增加测试馈线后，LLM sidecar的累计安全收益仍在扩大",
    )
    x0, y0, x1, y1 = 150, 250, 1780, 840
    cum_over, cum_volt = [], []
    so = sv = 0.0
    for r in rows:
        so += -r["line_overloads_delta"]
        sv += -r["voltage_violations_delta"]
        cum_over.append(so)
        cum_volt.append(sv)
    max_over, max_volt = max(cum_over), max(cum_volt)
    for j in range(6):
        yy = y1 - int(j / 5 * (y1 - y0))
        d.line((x0, yy, x1, yy), fill=GRID)
    def pts(vals, maxv):
        return [
            (
                x0 + int(i / (len(vals) - 1) * (x1 - x0)),
                y1 - int(v / maxv * (y1 - y0)),
            )
            for i, v in enumerate(vals)
        ]
    p1 = pts(cum_over, max_over)
    p2 = pts(cum_volt, max_volt)
    d.line(p1, fill=BLUE, width=6)
    d.line(p2, fill=CYAN, width=6)
    for x, y in p1:
        d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=BLUE)
    for x, y in p2:
        d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=CYAN)
    d.text((x0, y1 + 28), "馈线组按编号累加", font=F_LABEL, fill=INK)
    d.text((x1 - 330, p1[-1][1] - 40), f"累计overload减少 {max_over:.1f}", font=F_LABEL, fill=BLUE)
    d.text((x1 - 390, p2[-1][1] + 14), f"累计voltage减少 {max_volt:.1f}", font=F_LABEL, fill=CYAN)
    draw_legend(d, [("累计overload减少", BLUE), ("累计voltage减少", CYAN)], 150, 930)
    return save(img, "05_cumulative_safety_gain_curve.png")


def chart_heatmap(rows: list[dict]) -> Path:
    metrics = [
        ("reward Δ", "reward_delta", "pos"),
        ("overload改善", "line_overloads_delta", "neg"),
        ("max loading改善", "max_line_loading_delta", "neg"),
        ("voltage改善", "voltage_violations_delta", "neg"),
        ("介入率", "sidecar_activation_rate", "pos"),
        ("成功率", "rerank_success_rate", "pos"),
    ]
    img, d = canvas(
        "多指标热力图：每个馈线组的LLM收益画像",
        "绿色表示更优或改善更明显；浅色表示变化小；该图适合快速展示整体稳定性",
    )
    x0, y0 = 250, 245
    cell_w, cell_h = 230, 34
    rows = sorted(rows, key=lambda r: int(r["feeder_group"].replace("馈线组", "")))
    # Normalize per metric
    norms = {}
    for label, key, direction in metrics:
        vals = [(-r[key] if direction == "neg" else r[key]) for r in rows]
        mn, mx = min(vals), max(vals)
        norms[key] = (mn, mx, direction)
    for j, (label, _, _) in enumerate(metrics):
        d.text((x0 + j * cell_w + 10, y0 - 48), label, font=F_SMALL, fill=INK)
    for i, r in enumerate(rows):
        y = y0 + i * cell_h
        d.text((88, y + 5), f"{r['feeder_group']}  {TYPE_CN.get(r['feeder_type'], r['feeder_type'])}", font=F_TINY, fill=INK)
        for j, (_, key, direction) in enumerate(metrics):
            raw = -r[key] if direction == "neg" else r[key]
            mn, mx, _ = norms[key]
            t = 0 if mx == mn else (raw - mn) / (mx - mn)
            # white to green, with mild blue tint for activity metrics
            base = (236, 253, 245)
            top = (22, 163, 74) if j < 4 else (37, 99, 235)
            color = tuple(int(base[k] * (1 - t) + top[k] * t) for k in range(3))
            x = x0 + j * cell_w
            d.rectangle((x, y, x + cell_w - 8, y + cell_h - 4), fill=color, outline=(226, 232, 240))
            val = r[key]
            text = f"{val:+.1f}" if key.endswith("delta") else f"{val*100:.1f}%"
            d.text((x + 12, y + 5), text, font=F_TINY, fill=INK if t < 0.62 else (255, 255, 255))
    d.text((90, 980), "解读：该图突出“哪些馈线安全收益明显、哪些馈线LLM主要保持沉默”。轻载和转供紧张类浅色较多，符合适用域门控逻辑。", font=F_LABEL, fill=INK)
    return save(img, "06_multi_metric_heatmap.png")


def write_report(paths: list[Path], rows: list[dict]) -> None:
    summary = {
        "source": str(SOURCE),
        "output_dir": str(OUT),
        "row_count": len(rows),
        "mean_reward_delta": mean(r["reward_delta"] for r in rows),
        "mean_line_overloads_delta": mean(r["line_overloads_delta"] for r in rows),
        "mean_voltage_violations_delta": mean(r["voltage_violations_delta"] for r in rows),
        "mean_sidecar_activation_rate": mean(r["sidecar_activation_rate"] for r in rows),
        "mean_rerank_success_rate": mean(r["rerank_success_rate"] for r in rows),
        "harmful_fallback_positive_count": sum(1 for r in rows if r["harmful_fallback_rate"] > 0),
        "figures": [str(p) for p in paths],
    }
    (OUT / "feeder20_presentation_charts_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = [
        "# Feeder20 多馈线展示图说明",
        "",
        "这些图均基于 `with_LLM_sidecar_gate - backbone_only` 口径生成。负的 overload / voltage / max loading delta 表示安全指标改善。",
        "",
        "## 生成图件",
    ]
    for p in paths:
        report.append(f"- `{p.name}`")
    report += [
        "",
        "## 推荐展示顺序",
        "",
        "1. `01_feeder20_safety_improvement_bars.png`：先展示多馈线安全收益总览。",
        "2. `02_reward_safety_tradeoff_scatter.png`：说明不是简单牺牲 reward 换安全。",
        "3. `03_llm_activation_success_rates.png`：说明 LLM 是有边界、有选择地介入。",
        "4. `04_feeder_type_summary.png`：说明方法适用域。",
        "5. `05_cumulative_safety_gain_curve.png`：说明扩展馈线后累计安全收益保持增长。",
        "6. `06_multi_metric_heatmap.png`：作为论文实验结果总览图。",
        "",
        "## 重要口径",
        "",
        "- 这些是 converted/simplified feeder-group controlled validation，不是实际工程验证。",
        "- LLM 不是 planner，而是 safe shortlist 内的 progress critic / sidecar。",
        "- max loading 指标在部分早期结果中存在缺失/NaN口径风险，论文主结论应优先采用 overload、voltage、harmful fallback 和审计有效的 max loading。",
    ]
    (OUT / "feeder20_presentation_charts_report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    rows = load_rows()
    paths = [
        chart_safety_bars(rows),
        chart_tradeoff_scatter(rows),
        chart_activation_success(rows),
        chart_type_summary(rows),
        chart_cumulative(rows),
        chart_heatmap(rows),
    ]
    write_report(paths, rows)
    print(OUT)
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
