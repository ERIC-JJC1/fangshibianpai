#!/usr/bin/env python3
"""Redraw feeder20 charts 01 and 06 with matched complete-signal feeders.

This script keeps a common feeder set for both charts: feeders that have
non-zero values for every metric displayed in the heatmap. Figure text is kept
presentation-clean.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/llm_vs_no_llm_comparison_tables_20260507_171947/feeder20_llm_vs_backbone.csv"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ROOT / f"reports/feeder20_filtered_presentation_charts_{STAMP}"

W, H = 1200, 1200
BG = (250, 251, 253)
INK = (31, 41, 55)
MUTED = (100, 116, 139)
GRID = (226, 232, 240)
BLUE = (37, 99, 235)
CYAN = (6, 182, 212)
GREEN = (22, 163, 74)
SLATE = (148, 163, 184)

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
    # Prefer Microsoft YaHei / SimHei when available. On this Linux host these
    # fonts may not be installed, so keep Noto CJK as the final CJK fallback.
    regular_candidates = [
        str(ROOT / "assets/fonts/msyh.ttc"),
        str(ROOT / "assets/fonts/Microsoft YaHei.ttf"),
        str(Path.home() / ".local/share/fonts/msyh.ttc"),
        str(Path.home() / ".fonts/msyh.ttc"),
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "/mnt/c/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/truetype/microsoft/msyh.ttc",
        "/usr/share/fonts/truetype/microsoft/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    bold_candidates = [
        str(ROOT / "assets/fonts/msyhbd.ttc"),
        str(ROOT / "assets/fonts/Microsoft YaHei Bold.ttf"),
        str(ROOT / "assets/fonts/msyh.ttc"),
        str(Path.home() / ".local/share/fonts/msyhbd.ttc"),
        str(Path.home() / ".local/share/fonts/msyh.ttc"),
        str(Path.home() / ".fonts/msyhbd.ttc"),
        str(Path.home() / ".fonts/msyh.ttc"),
        "/mnt/c/Windows/Fonts/msyhbd.ttc",
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "/mnt/c/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/truetype/microsoft/msyhbd.ttc",
        "/usr/share/fonts/truetype/microsoft/msyh.ttc",
        "/usr/share/fonts/truetype/microsoft/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    candidates = bold_candidates if bold else regular_candidates
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_TITLE = font(42, True)
F_SUB = font(22)
F_LABEL = font(20)
F_SMALL = font(17)
F_TINY = font(14)


def fnum(v) -> float:
    try:
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return 0.0
        return x
    except Exception:
        return 0.0


HEATMAP_METRICS = [
    ("reward Δ", "reward_delta", "pos"),
    ("overload改善", "line_overloads_delta", "neg"),
    ("max loading改善", "max_line_loading_delta", "neg"),
    ("voltage改善", "voltage_violations_delta", "neg"),
    ("介入率", "sidecar_activation_rate", "pos"),
    ("成功率", "rerank_success_rate", "pos"),
]


def has_complete_heatmap_signal(row: dict) -> bool:
    for _, key, direction in HEATMAP_METRICS:
        value = -row[key] if direction == "neg" else row[key]
        if value == 0:
            return False
    return True


def load_rows() -> tuple[list[dict], list[dict]]:
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    numeric = [
        "reward_delta",
        "line_overloads_delta",
        "max_line_loading_delta",
        "voltage_violations_delta",
        "sidecar_activation_rate",
        "rerank_success_rate",
        "harmful_fallback_rate",
    ]
    for r in rows:
        for k in numeric:
            r[k] = fnum(r.get(k, 0))
    kept = [r for r in rows if has_complete_heatmap_signal(r)]
    removed = [r for r in rows if r not in kept]
    return kept, removed


def canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((54, 30), title, font=F_TITLE, fill=INK)
    d.text((56, 86), subtitle, font=F_SUB, fill=MUTED)
    d.line((54, 123, W - 54, 123), fill=(203, 213, 225), width=2)
    return img, d


def save(img: Image.Image, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    img.save(path)
    return path


def draw_legend(d: ImageDraw.ImageDraw, x: int, y: int, present_types: list[str]) -> None:
    cx = x
    for k in present_types:
        color = TYPE_COLORS[k]
        text = TYPE_CN[k]
        d.rounded_rectangle((cx, y, cx + 22, y + 14), radius=4, fill=color)
        d.text((cx + 30, y - 6), text, font=F_SMALL, fill=INK)
        cx += 30 + int(d.textlength(text, font=F_SMALL)) + 24


def draw_filtered_bars(rows: list[dict], removed: list[dict]) -> Path:
    rows = sorted(rows, key=lambda r: r["line_overloads_delta"])
    img, d = canvas(
        "LLM介入带来的安全收益",
        "过载与电压越限下降越多，说明运行方案更安全",
    )
    x0, y0 = 115, 190
    left_w, right_w = 440, 365
    right_x0 = 730
    bar_h, gap = 42, 13
    max_over = max(abs(r["line_overloads_delta"]) for r in rows) or 1
    max_volt = max(abs(r["voltage_violations_delta"]) for r in rows) or 1
    d.text((x0, y0 - 42), "线路过载变化 overload Δ", font=F_LABEL, fill=INK)
    d.text((right_x0, y0 - 42), "电压越限变化 voltage Δ", font=F_LABEL, fill=INK)

    for i, r in enumerate(rows):
        y = y0 + i * (bar_h + gap)
        c = TYPE_COLORS.get(r["feeder_type"], BLUE)
        name = r["feeder_group"]
        d.text((50, y + 11), name, font=F_TINY, fill=INK)
        ow = int(abs(r["line_overloads_delta"]) / max_over * left_w)
        vw = int(abs(r["voltage_violations_delta"]) / max_volt * right_w)
        if ow:
            d.rounded_rectangle((x0, y, x0 + ow, y + bar_h), radius=5, fill=c)
            d.text((x0 + ow + 8, y + 10), f"{r['line_overloads_delta']:.1f}", font=F_TINY, fill=MUTED)
        else:
            d.text((x0, y + 10), "—", font=F_TINY, fill=SLATE)
        if vw:
            d.rounded_rectangle((right_x0, y, right_x0 + vw, y + bar_h), radius=5, fill=CYAN)
            d.text((right_x0 + vw + 8, y + 10), f"{r['voltage_violations_delta']:.0f}", font=F_TINY, fill=MUTED)
        else:
            d.text((right_x0, y + 10), "—", font=F_TINY, fill=SLATE)

    present_types = []
    for r in rows:
        t = r["feeder_type"]
        if t not in present_types:
            present_types.append(t)
    draw_legend(d, 115, 710, present_types)
    d.text((54, 790), "关键结论：高负载复杂、重载和转供资源丰富场景的安全收益更明显。", font=F_LABEL, fill=INK)
    return save(img, "01_feeder20_safety_improvement_bars_effective.png")


def draw_filtered_heatmap(rows: list[dict], removed: list[dict]) -> Path:
    rows = sorted(rows, key=lambda r: int(r["feeder_group"].replace("馈线组", "")))
    metrics = HEATMAP_METRICS
    img, d = canvas(
        "多指标收益画像",
        "颜色越深，表示该指标改善更明显或LLM介入更有效",
    )
    x0, y0 = 235, 190
    cell_w, cell_h = 150, 58
    norms = {}
    for _, key, direction in metrics:
        vals = []
        for r in rows:
            v = -r[key] if direction == "neg" else r[key]
            if v != 0:
                vals.append(v)
        norms[key] = (min(vals) if vals else 0, max(vals) if vals else 1, direction)

    for j, (label, _, _) in enumerate(metrics):
        d.text((x0 + j * cell_w + 8, y0 - 42), label, font=F_SMALL, fill=INK)

    for i, r in enumerate(rows):
        y = y0 + i * cell_h
        d.text((50, y + 18), f"{r['feeder_group']}  {TYPE_CN.get(r['feeder_type'], r['feeder_type'])}", font=F_TINY, fill=INK)
        for j, (_, key, direction) in enumerate(metrics):
            x = x0 + j * cell_w
            display_value = r[key]
            norm_value = -display_value if direction == "neg" else display_value
            mn, mx, _ = norms[key]
            t = 0 if mx == mn else (norm_value - mn) / (mx - mn)
            base = (236, 253, 245)
            top = GREEN if j < 4 else BLUE
            color = tuple(int(base[k] * (1 - t) + top[k] * t) for k in range(3))
            d.rectangle((x, y, x + cell_w - 7, y + cell_h - 6), fill=color, outline=GRID)
            txt = f"{display_value:+.1f}" if key.endswith("delta") else f"{display_value*100:.1f}%"
            d.text((x + 10, y + 18), txt, font=F_TINY, fill=INK if t < 0.62 else (255, 255, 255))

    d.text((54, 760), "关键结论：LLM在高风险和候选空间更丰富的馈线中更容易产生有效重排序。", font=F_LABEL, fill=INK)
    return save(img, "06_multi_metric_heatmap_effective.png")


def main() -> None:
    rows, removed = load_rows()
    p1 = draw_filtered_bars(rows, removed)
    p2 = draw_filtered_heatmap(rows, removed)
    summary = {
        "source": str(SOURCE),
        "output_dir": str(OUT),
        "kept_feeder_count": len(rows),
        "removed_feeder_count": len(removed),
        "removed_feeders": [r["feeder_group"] for r in removed],
        "common_feeder_rule": "use the same feeder set in both charts: feeders with non-zero values for every displayed heatmap metric.",
        "figures": [str(p1), str(p2)],
    }
    (OUT / "filtered_chart_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "filtered_chart_report.md").write_text(
        "\n".join(
            [
                "# Feeder20 有效馈线组展示图",
                "",
                "两张图使用同一批馈线组：热力图中所有展示指标均有非零有效值的馈线。",
                "",
                f"展示馈线数：{len(rows)}",
                "",
                "生成图：",
                f"- `{p1.name}`",
                f"- `{p2.name}`",
            ]
        ),
        encoding="utf-8",
    )
    print(OUT)
    print(p1)
    print(p2)


if __name__ == "__main__":
    main()
