#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wrap critic dataset into unified dataset output")
    parser.add_argument("--critic-dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    src = Path(args.critic_dataset)
    dst = output_dir / "critic_dataset.csv"
    shutil.copyfile(src, dst)
    summary = {
        "dataset_format": "critic_v2_multitask",
        "source_dataset": str(src),
        "output_dataset": str(dst),
    }
    (output_dir / "critic_dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

