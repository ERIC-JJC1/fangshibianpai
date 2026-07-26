#!/usr/bin/env python3
"""Build a paper-style analysis package for feeder44 fixed-gate multiseed results.

The script is intentionally read-only with respect to benchmark results. It
summarizes an existing formal validation directory and writes tables, figures,
and a Chinese report for presentation/paper drafting.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception as exc:  # pragma: no cover - handled at runtime
    raise SystemExit(
        "Pillow is required for PNG generation. Install with: "
        "DN_Maintenance/venv/bin/python -m pip install pillow"
    ) from exc


METHOD_BACKBONE = "backbone_only"
METHOD_NO_GATE = "backbone_plus_sidecar_softshield_v2"
METHOD_GATE = "backbone_plus_sidecar_softshield_v2_fixed_applicability_gate"


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def _safe_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, size: int = 28, fill=(30, 34, 42), bold: bool = False) -> None:
    draw.text(xy, text, font=_font(size, bold), fill=fill)


def _fmt(v: float, digits: int = 2) -> str:
    if pd.isna(v):
        return "-"
    return f"{float(v):.{digits}f}"


def _ensure_dirs(root: Path) -> None:
    for sub in ["tables", "figures"]:
        (root / sub).mkdir(parents=True, exist_ok=True)


def _bar_chart(
    path: Path,
    title: str,
    labels: list[str],
    series: list[tuple[str, list[float], tuple[int, int, int]]],
    y_label: str = "",
    note: str = "",
    width: int = 1500,
    height: int = 920,
) -> None:
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    margin_l, margin_r, margin_t, margin_b = 150, 70, 120, 170
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    _text(draw, (margin_l, 34), title, 38, bold=True)
    if note:
        _text(draw, (margin_l, 82), note, 22, fill=(92, 99, 112))
    if y_label:
        _text(draw, (28, margin_t + plot_h // 2 - 40), y_label, 22, fill=(80, 87, 100))

    all_values = [v for _, values, _ in series for v in values]
    min_v = min(0.0, min(all_values) if all_values else 0.0)
    max_v = max(0.0, max(all_values) if all_values else 1.0)
    if abs(max_v - min_v) < 1e-9:
        max_v += 1.0
    pad = (max_v - min_v) * 0.12
    min_v -= pad
    max_v += pad

    def y_pos(value: float) -> int:
        return int(margin_t + (max_v - value) / (max_v - min_v) * plot_h)

    # grid
    for i in range(6):
        val = min_v + (max_v - min_v) * i / 5
        y = y_pos(val)
        draw.line((margin_l, y, width - margin_r, y), fill=(228, 232, 238), width=1)
        _text(draw, (45, y - 14), _fmt(val, 1), 20, fill=(110, 116, 128))

    zero_y = y_pos(0)
    draw.line((margin_l, zero_y, width - margin_r, zero_y), fill=(80, 87, 100), width=2)
    draw.line((margin_l, margin_t, margin_l, margin_t + plot_h), fill=(160, 166, 178), width=2)

    n = len(labels)
    m = len(series)
    group_w = plot_w / max(n, 1)
    bar_w = min(64, group_w * 0.68 / max(m, 1))
    for i, label in enumerate(labels):
        center = margin_l + group_w * (i + 0.5)
        for j, (_, values, color) in enumerate(series):
            value = values[i]
            x0 = int(center - (m * bar_w + (m - 1) * 10) / 2 + j * (bar_w + 10))
            x1 = int(x0 + bar_w)
            y = y_pos(value)
            draw.rectangle((x0, min(y, zero_y), x1, max(y, zero_y)), fill=color)
            label_txt = _fmt(value, 1)
            bbox = draw.textbbox((0, 0), label_txt, font=_font(18))
            draw.text((x0 + (bar_w - (bbox[2] - bbox[0])) / 2, min(y, zero_y) - 25 if value >= 0 else max(y, zero_y) + 5), label_txt, font=_font(18), fill=(30, 34, 42))
        # compact x label
        short = label.replace("structural_complexity", "structural").replace("high_loading_complex", "high-complex")
        bbox = draw.textbbox((0, 0), short, font=_font(18))
        draw.text((center - (bbox[2] - bbox[0]) / 2, margin_t + plot_h + 22), short, font=_font(18), fill=(50, 56, 68))

    # legend
    lx, ly = margin_l, height - 92
    for name, _, color in series:
        draw.rectangle((lx, ly, lx + 28, ly + 18), fill=color)
        _text(draw, (lx + 38, ly - 6), name, 20, fill=(60, 66, 78))
        lx += 280

    img.save(path)


def _horizontal_bar_chart(
    path: Path,
    title: str,
    rows: list[tuple[str, float, str]],
    note: str = "",
    width: int = 1500,
    height: int = 920,
) -> None:
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    _text(draw, (80, 34), title, 38, bold=True)
    if note:
        _text(draw, (80, 82), note, 22, fill=(92, 99, 112))
    left, right, top, row_h = 260, 80, 150, 58
    max_v = max([abs(v) for _, v, _ in rows] or [1.0])
    max_v = max(max_v, 1.0)
    for idx, (name, value, subtitle) in enumerate(rows):
        y = top + idx * row_h
        _text(draw, (60, y + 4), name, 22, fill=(40, 45, 56))
        bar_w = int((width - left - right) * abs(value) / max_v)
        color = (36, 130, 90) if value >= 0 else (188, 76, 70)
        draw.rectangle((left, y + 8, left + bar_w, y + 34), fill=color)
        _text(draw, (left + bar_w + 12, y + 2), f"{value:.1f}", 22, bold=True)
        if subtitle:
            _text(draw, (left + bar_w + 92, y + 4), subtitle, 18, fill=(105, 111, 124))
    img.save(path)


def _summary_cards(path: Path, items: list[tuple[str, str, str]], title: str) -> None:
    width, height = 1500, 900
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    _text(draw, (70, 36), title, 40, bold=True)
    card_w, card_h = 420, 180
    gap_x, gap_y = 45, 45
    start_x, start_y = 70, 130
    colors = [(235, 246, 241), (238, 244, 255), (250, 243, 230), (246, 238, 248), (238, 247, 250), (247, 247, 238)]
    for idx, (k, v, desc) in enumerate(items):
        r, c = divmod(idx, 3)
        x = start_x + c * (card_w + gap_x)
        y = start_y + r * (card_h + gap_y)
        draw.rounded_rectangle((x, y, x + card_w, y + card_h), radius=18, fill=colors[idx % len(colors)], outline=(220, 226, 235), width=2)
        _text(draw, (x + 28, y + 22), k, 23, fill=(70, 76, 88))
        _text(draw, (x + 28, y + 64), v, 40, bold=True, fill=(28, 34, 48))
        _text(draw, (x + 28, y + 124), desc, 19, fill=(92, 99, 112))
    _text(draw, (70, height - 70), "边界：converted/simplified feeder controlled validation，不是实际工程验证。", 22, fill=(120, 65, 55))
    img.save(path)


def build_package(source_dir: Path, output_dir: Path) -> None:
    _ensure_dirs(output_dir)
    planner_dir = source_dir / "planner"
    cond_dir = source_dir / "conditional"
    summary = json.loads((source_dir / "feeder44_fixed_gate_multiseed_summary.json").read_text(encoding="utf-8"))

    feeder_results = _read_csv(planner_dir / "feeder_group_results.csv")
    paired = _read_csv(planner_dir / "paired_seed_results.csv")
    fixed_type = _read_csv(planner_dir / "fixed_gate_feeder_type_summary.csv")
    no_gate_type = _read_csv(planner_dir / "no_gate_feeder_type_summary.csv")
    fixed_decisions = _read_csv(planner_dir / "fixed_gate_feeder_decisions.csv")
    cond_type = _read_csv(cond_dir / "conditional_gain_by_feeder_type.csv")
    cond_app = _read_csv(cond_dir / "conditional_gain_by_applicability.csv")

    # Overall method table.
    method_table = (
        feeder_results.groupby("method_name", as_index=False)
        .agg(
            feeder_count=("feeder_group", "nunique"),
            mean_reward=("reward", "mean"),
            mean_convergence=("convergence_ratio", "mean"),
            mean_line_overloads=("line_overloads", "mean"),
            mean_max_line_loading=("max_line_loading", "mean"),
            mean_voltage_violations=("voltage_violations", "mean"),
            mean_completion=("completion", "mean"),
            mean_activation_rate=("sidecar_activation_rate", "mean"),
            mean_rerank_success_rate=("rerank_success_rate", "mean"),
            mean_fallback_rate=("fallback_rate", "mean"),
        )
    )
    method_table.to_csv(output_dir / "tables" / "overall_method_comparison.csv", index=False, encoding="utf-8-sig")

    # Paired safety summary.
    paired["safety_not_worse_bool"] = _safe_bool(paired["safety_not_worse"])
    paired_summary = (
        paired.groupby("candidate_method", as_index=False)
        .agg(
            paired_cases=("case_id", "count"),
            feeder_count=("feeder_group", "nunique"),
            safety_not_worse_cases=("safety_not_worse_bool", "sum"),
            mean_reward_delta=("reward_delta", "mean"),
            mean_overload_delta=("line_overloads_delta", "mean"),
            mean_max_loading_delta=("max_line_loading_delta", "mean"),
            mean_voltage_delta=("voltage_violations_delta", "mean"),
            mean_completion_delta=("completion_delta", "mean"),
        )
    )
    paired_summary["safety_not_worse_rate"] = paired_summary["safety_not_worse_cases"] / paired_summary["paired_cases"]
    paired_summary.to_csv(output_dir / "tables" / "paired_seed_safety_summary.csv", index=False, encoding="utf-8-sig")

    # Top feeders by safety improvements.
    fd = fixed_decisions.copy()
    for col in ["line_overloads_delta", "max_loading_delta", "voltage_delta", "reward_delta", "activation_rate", "rerank_success_rate"]:
        fd[col] = pd.to_numeric(fd[col], errors="coerce").fillna(0.0)
    fd["overload_improvement"] = -fd["line_overloads_delta"]
    fd["max_loading_improvement"] = -fd["max_loading_delta"]
    fd["voltage_improvement"] = -fd["voltage_delta"]
    fd["safety_gain_score"] = fd["overload_improvement"] + fd["max_loading_improvement"] * 2.0 + fd["voltage_improvement"] / 100.0
    top_feeders = fd.sort_values("safety_gain_score", ascending=False).head(15)
    top_feeders.to_csv(output_dir / "tables" / "top_safety_gain_feeders.csv", index=False, encoding="utf-8-sig")

    fixed_type.to_csv(output_dir / "tables" / "fixed_gate_feeder_type_summary.csv", index=False, encoding="utf-8-sig")
    no_gate_type.to_csv(output_dir / "tables" / "no_gate_feeder_type_summary.csv", index=False, encoding="utf-8-sig")
    cond_type.to_csv(output_dir / "tables" / "conditional_gain_by_feeder_type.csv", index=False, encoding="utf-8-sig")
    cond_app.to_csv(output_dir / "tables" / "conditional_gain_by_applicability.csv", index=False, encoding="utf-8-sig")

    claim_rows = [
        {
            "claim": "44组多seed下fixed gate方法不劣于安全backbone",
            "supported": "yes",
            "evidence": f"{summary['gate_safety_not_worse_count']}/44 feeders, losses={summary['gate_losses']}, safety_regression={summary['gate_safety_regression_count']}",
            "caveat": "converted/simplified feeder controlled validation only",
        },
        {
            "claim": "LLM/progress critic在safe shortlist内有条件增益",
            "supported": "yes",
            "evidence": f"activation={summary['conditional_after_gate']['sidecar_activation_count_after_gate']}, rerank_success_rate={summary['conditional_after_gate']['rerank_success_rate_after_gate']:.4f}",
            "caveat": "LLM不是全局planner；增益按sidecar激活样本统计",
        },
        {
            "claim": "适用域门控能够保持安全边界",
            "supported": "yes",
            "evidence": f"gate losses={summary['gate_losses']}, gate safety regression={summary['gate_safety_regression_count']}",
            "caveat": "门控是基于converted feeder类型和case风险的工程规则",
        },
        {
            "claim": "已经完成实际工程验证",
            "supported": "no",
            "evidence": "当前数据口径为converted/simplified feeder",
            "caveat": "actual feeder仍需单独pilot/preflight",
        },
    ]
    pd.DataFrame(claim_rows).to_csv(output_dir / "tables" / "claim_boundary_table.csv", index=False, encoding="utf-8-sig")

    # Figures.
    _summary_cards(
        output_dir / "figures" / "01_key_result_cards.png",
        [
            ("正式口径", "44组 × 5 seeds", "formal=True, smoke=False"),
            ("完成case", str(summary["completed_case_count"]), "每个feeder 5个seed"),
            ("安全不退化", f"{summary['gate_safety_not_worse_count']}/44", "fixed gate vs backbone"),
            ("安全退化", str(summary["gate_safety_regression_count"]), "overload/max_loading无明显退化"),
            ("LLM有效介入", str(summary["conditional_after_gate"]["sidecar_activation_count_after_gate"]), "gate后sidecar激活次数"),
            ("重排序成功率", f"{summary['conditional_after_gate']['rerank_success_rate_after_gate']:.3f}", "rerank_success_rate_after_gate"),
        ],
        "44组多seed fixed applicability gate 核心结果",
    )

    _bar_chart(
        output_dir / "figures" / "02_win_tie_loss.png",
        "fixed gate 与 no-gate 的 feeder级胜平负",
        ["no-gate", "fixed gate"],
        [
            ("wins", [summary["no_gate_wins"], summary["gate_wins"]], (38, 132, 92)),
            ("ties", [summary["no_gate_ties"], summary["gate_ties"]], (92, 141, 214)),
            ("losses", [summary["no_gate_losses"], summary["gate_losses"]], (202, 84, 78)),
        ],
        y_label="feeder count",
        note="losses=0 是本轮最关键的 safety-first 结论",
    )

    labels = fixed_type["feeder_type"].astype(str).tolist()
    _bar_chart(
        output_dir / "figures" / "03_feeder_type_safety_delta.png",
        "不同馈线类型下 fixed gate 相对 backbone 的安全指标变化",
        labels,
        [
            ("overload Δ", fixed_type["mean_line_overloads_delta"].astype(float).tolist(), (48, 132, 88)),
            ("max_loading Δ", fixed_type["mean_max_loading_delta"].astype(float).tolist(), (72, 119, 190)),
        ],
        y_label="delta; 负值表示改善",
        note="展示 overload 与 max_loading；voltage 因量级较大单独在表中给出",
        width=1700,
    )

    _bar_chart(
        output_dir / "figures" / "04_activation_success_by_type.png",
        "不同馈线类型下 sidecar 启用率与重排序成功率",
        labels,
        [
            ("activation rate", fixed_type["mean_activation_rate"].astype(float).tolist(), (57, 137, 205)),
            ("rerank success", fixed_type["mean_rerank_success_rate"].astype(float).tolist(), (229, 148, 76)),
        ],
        y_label="rate",
        note="transfer-rich 的成功率最高，heavy-load/high-loading-complex安全收益更明显",
        width=1700,
    )

    top_rows = [
        (
            str(r["feeder_group"]),
            float(r["overload_improvement"]),
            f"{r['feeder_type']} | voltage改善 {float(r['voltage_improvement']):.1f}",
        )
        for _, r in top_feeders.head(10).iterrows()
    ]
    _horizontal_bar_chart(
        output_dir / "figures" / "05_top_overload_improvement_feeders.png",
        "fixed gate 下 overload 改善最明显的馈线组",
        top_rows,
        note="数值为 -line_overloads_delta；越大表示overload减少越多",
    )

    report = f"""# 44组馈线 fixed gate 多seed正式测试结果分析

## 结论

本轮结果支持将 `backbone_plus_sidecar_softshield_v2_fixed_applicability_gate`
作为 converted/simplified feeder 口径下的主结果之一。

- formal_validation: `{summary['formal_validation']}`
- smoke_cap: `{summary['smoke_cap']}`
- selected_feeder_count: `{summary['selected_feeder_count']}`
- planner_seeds: `{summary['planner_seeds']}`
- completed_case_count: `{summary['completed_case_count']}`
- fixed gate safety_not_worse: `{summary['gate_safety_not_worse_count']}/44`
- fixed gate wins/ties/losses: `{summary['gate_wins']}/{summary['gate_ties']}/{summary['gate_losses']}`
- gate_safety_regression_count: `{summary['gate_safety_regression_count']}`

## LLM/progress critic 的条件增益

gate 后 sidecar 激活 `{summary['conditional_after_gate']['sidecar_activation_count_after_gate']}` 次，
重排序成功 `{summary['conditional_after_gate']['rerank_success_count_after_gate']}` 次，
rerank_success_rate = `{summary['conditional_after_gate']['rerank_success_rate_after_gate']:.4f}`。

激活样本上的平均条件改善为：

- overload improvement: `{summary['conditional_after_gate']['conditional_overload_improvement_after_gate']:.4f}`
- max loading improvement: `{summary['conditional_after_gate']['conditional_max_loading_improvement_after_gate']:.4f}`
- voltage improvement: `{summary['conditional_after_gate']['conditional_voltage_improvement_after_gate']:.4f}`
- reward improvement: `{summary['conditional_after_gate']['conditional_reward_improvement_after_gate']:.4f}`

## 适用域解释

从 feeder type 汇总看，`transfer_rich` 的 rerank success rate 较高；
`high_loading_complex`、`transfer_rich` 和部分 `heavy_load` 场景贡献了更明显的安全收益。
`light_load` 与低风险场景应保持保守启用，避免无意义扰动。

## 推荐展示图

- `figures/01_key_result_cards.png`
- `figures/02_win_tie_loss.png`
- `figures/03_feeder_type_safety_delta.png`
- `figures/04_activation_success_by_type.png`
- `figures/05_top_overload_improvement_feeders.png`

## 论文表述边界

本轮是 converted/simplified feeder controlled validation，不是 actual engineering validation。
LLM/progress critic 只作为 safe shortlist 内 sidecar / process verifier，不是全局 planner、
不是全局 veto 中心，也不是操作票生成器。
"""
    (output_dir / "feeder44_multiseed_paper_analysis_report.md").write_text(report, encoding="utf-8")

    next_plan = """# 下一步建议

1. 将本分析包中的 5 张 PNG 图纳入中期展示和论文实验部分。
2. 对 top safety gain feeders 做 2-3 个 case trace 讲解，突出 LLM sidecar 为什么能选出更安全候选。
3. 对 light-load / transfer-tight 场景单独说明：方法不是强行启用 LLM，而是通过 applicability gate 保持克制。
4. 下一轮若继续实验，应转向 actual feeder pilot readiness 或真实 forecast replay，而不是继续堆 converted feeder 数量。
"""
    (output_dir / "next_step_plan.md").write_text(next_plan, encoding="utf-8")

    analysis_summary = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "decision": summary["decision"],
        "formal_validation": summary["formal_validation"],
        "smoke_cap": summary["smoke_cap"],
        "selected_feeder_count": summary["selected_feeder_count"],
        "planner_seeds": summary["planner_seeds"],
        "completed_case_count": summary["completed_case_count"],
        "gate_safety_not_worse_count": summary["gate_safety_not_worse_count"],
        "gate_wins": summary["gate_wins"],
        "gate_ties": summary["gate_ties"],
        "gate_losses": summary["gate_losses"],
        "gate_safety_regression_count": summary["gate_safety_regression_count"],
        "sidecar_activation_count_after_gate": summary["conditional_after_gate"]["sidecar_activation_count_after_gate"],
        "rerank_success_rate_after_gate": summary["conditional_after_gate"]["rerank_success_rate_after_gate"],
        "artifacts": {
            "report": "feeder44_multiseed_paper_analysis_report.md",
            "next_step_plan": "next_step_plan.md",
            "figures": [p.name for p in sorted((output_dir / "figures").glob("*.png"))],
            "tables": [p.name for p in sorted((output_dir / "tables").glob("*.csv"))],
        },
    }
    (output_dir / "feeder44_multiseed_paper_analysis_summary.json").write_text(
        json.dumps(analysis_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        default="reports/feeder44_fixed_gate_multiseed_formal_20260517_112309",
        help="Formal feeder44 fixed-gate multiseed result directory.",
    )
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir)
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(f"reports/feeder44_multiseed_paper_analysis_{ts}")
    output_dir.mkdir(parents=True, exist_ok=True)
    build_package(source_dir, output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
