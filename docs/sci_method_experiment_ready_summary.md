# SCI-style Method and Experiment Package

- Method short name: **SB-Sidecar**
- Full name: **Safety-Backboned Structured Candidate Selection with a Progress-Critic Sidecar**
- Problem: fixed-duration maintenance start-time selection + predefined transfer/operation mode selection.
- Main chain: physics-aware safety backbone + safe shortlist + progress critic sidecar + softshield_v2 + applicability gate + full physics verification.

## Files

- Method explanation: `sections/method_core_advantages.md`
- Experiment success section: `sections/experiment_section_success_results.md`
- Captions: `sections/figure_captions.md`
- Figures: `figures/*.svg`
- Tables: `tables/*.csv`

## Successful Evidence Snapshot

| stage | success ratio | safety regression | harmful fallback |
|---|---:|---:|---:|
| 402-only consolidation | 10/10 | 0 | 0 |
| 5 feeder applicability validation | 5/5 | 0 | 0 |
| 10 feeder applicability validation | 10/10 | 0 | 0 |
| 20 feeder applicability validation | 20/20 | 0 | 0 |
| 30 feeder formal resume completed subset | 24/24 | 0 | 0 |


## Boundary

Only successful and safety-valid evidence is included. Feeder30 is reported as completed-subset evidence, because the formal run entered all 30 feeders but only 24 feeders completed before physics-slow timeout classification. Converted/simplified feeder results must not be described as actual engineering validation.


See full package under `reports/sci_method_package_20260507_141623`.
