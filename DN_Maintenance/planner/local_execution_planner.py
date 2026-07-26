from __future__ import annotations

import copy
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from DN_Maintenance.actor.actor_features import build_actor_feature_payload
    from DN_Maintenance.actor.candidate_actor import CandidateActorService
    from DN_Maintenance.benchmark.run_method_effectiveness_benchmark import (
        CandidateScorer,
        compare_metric_rows,
        evaluate_plan,
        summarize_candidate,
        task_sort_key,
    )
    from DN_Maintenance.planner.horizon_manager import SchedulingHorizonManager
    from DN_Maintenance.planner.schedule_state import ScheduleState
    from DN_Maintenance.shield.fast_surrogate_screen import FastSurrogateScreen
    from DN_Maintenance.shield.runtime_shield import RuntimeSafetyShield
    from DN_Maintenance.shield.static_validator import StaticRuleValidator
except ImportError:  # pragma: no cover - fallback for direct script execution
    from actor.actor_features import build_actor_feature_payload
    from actor.candidate_actor import CandidateActorService
    from benchmark.run_method_effectiveness_benchmark import (
        CandidateScorer,
        compare_metric_rows,
        evaluate_plan,
        summarize_candidate,
        task_sort_key,
    )
    from planner.horizon_manager import SchedulingHorizonManager
    from planner.schedule_state import ScheduleState
    from shield.fast_surrogate_screen import FastSurrogateScreen
    from shield.runtime_shield import RuntimeSafetyShield
    from shield.static_validator import StaticRuleValidator


@dataclass
class PlannerServices:
    actor: CandidateActorService
    critic: Optional[CandidateScorer]
    static_validator: StaticRuleValidator
    surrogate: Optional[FastSurrogateScreen]
    runtime_shield: RuntimeSafetyShield


class LocalExecutionPlanner:
    VERSION = "local_execution_planner_v1"

    def __init__(
        self,
        services: PlannerServices,
        actor_top_k: int = 5,
        runtime_top_k: int = 3,
    ) -> None:
        self.services = services
        self.actor_top_k = int(actor_top_k)
        self.runtime_top_k = int(runtime_top_k)
        self.last_trace: List[Dict[str, Any]] = []
        self.module_stats: Counter[str] = Counter()
        self.intervention_examples: List[Dict[str, Any]] = []
        self.candidate_trace: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.last_trace = []
        self.module_stats = Counter()
        self.intervention_examples = []
        self.candidate_trace = []
        self.services.runtime_shield.reset()

    def _build_state(self, case_info: Dict[str, Any], plan: Optional[Dict[int, Dict[str, Any]]] = None) -> ScheduleState:
        manager = SchedulingHorizonManager(
            planning_start_date=case_info["planning_start_date"],
            target_horizon_days=int(case_info["planning_horizon_days"]),
            eval_window_days=int(case_info["eval_window_days"]),
        )
        state = manager.create_schedule_state(window_index=0)
        state.register_tasks(list(case_info["task_snapshot"]))
        if plan:
            for task in sorted(case_info["task_snapshot"], key=task_sort_key):
                selected = plan.get(int(task["task_id"]))
                if selected is not None:
                    state.update_selection(int(task["task_id"]), selected, reason="restore_plan")
        return state

    def _risk_penalty(self, assessment: Dict[str, Any]) -> Tuple[float, bool]:
        confidence = float(assessment.get("critic_confidence", 0.0))
        if confidence < 0.18:
            return 0.0, False
        converge_prob = float(assessment.get("converge_prob", 0.5))
        voltage_risk = float(assessment.get("predicted_voltage_risk", 0.0))
        overload_risk = float(assessment.get("overload_risk", 0.0))
        schedule_conflict_risk = float(assessment.get("schedule_conflict_risk", 0.0))
        physical_risk = max(
            float(assessment.get("physical_risk_max", 0.0)),
            1.0 - converge_prob,
            voltage_risk,
            overload_risk,
        )
        penalty = confidence * (
            0.52 * max(0.0, 1.0 - converge_prob)
            + 0.26 * voltage_risk
            + 0.28 * overload_risk
            + 0.08 * schedule_conflict_risk
        )
        intervened = penalty >= 0.015 or physical_risk >= 0.70
        return float(penalty), bool(intervened)

    def _build_candidate_payloads(
        self,
        task: Dict[str, Any],
        candidates: Sequence[Dict[str, Any]],
        case_info: Dict[str, Any],
        schedule_state: ScheduleState,
    ) -> List[Dict[str, Any]]:
        region_id = int(task.get("region_id", -1))
        overlap_intervals = schedule_state.build_region_intervals(region_id, exclude_task_id=int(task["task_id"]))
        validator_result = self.services.static_validator.validate_candidates(
            task=task,
            candidates=candidates,
            total_slots=int(case_info["eval_total_slots"]),
            overlap_intervals=overlap_intervals,
        )
        self.module_stats["raw_candidates"] += int(len(candidates))
        self.module_stats["static_filtered"] += int(validator_result["filtered_count"])
        payloads: List[Dict[str, Any]] = []
        scheduled_tasks = schedule_state.build_scheduled_task_context(exclude_task_id=int(task["task_id"]))
        for candidate in validator_result["kept"]:
            actor_features = build_actor_feature_payload(
                task=task,
                candidate=candidate,
                eval_total_slots=int(case_info["eval_total_slots"]),
                planning_start_date=case_info["planning_start_date"],
                load_data=case_info.get("load_data"),
                scheduled_tasks=scheduled_tasks,
                overlap_intervals=overlap_intervals,
                last_risk_summary=None,
            )
            payloads.append(
                {
                    "task": task,
                    "candidate": dict(candidate),
                    "scheduled_tasks": list(scheduled_tasks),
                    "overlap_intervals": list(overlap_intervals),
                    "actor_features": actor_features,
                    "validator_reasons": list(candidate.get("validator_reasons", [])),
                }
            )
        return payloads

    def _score_candidates(
        self,
        task: Dict[str, Any],
        payloads: List[Dict[str, Any]],
        case_info: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        if not payloads:
            return []
        surviving_payloads = payloads
        if self.services.surrogate is not None:
            surrogate_result = self.services.surrogate.filter_candidates(
                payloads,
                reserve_top_k=max(2, self.actor_top_k // 2),
            )
            self.module_stats["surrogate_filtered"] += int(surrogate_result["shield_filtered_count"])
            surviving_payloads = list(surrogate_result["kept"])
            if not surviving_payloads:
                surviving_payloads = payloads
        if hasattr(self.services.actor, "score_candidate_payloads"):
            actor_outputs = self.services.actor.score_candidate_payloads(surviving_payloads)
        else:
            feature_rows = [payload["actor_features"]["numeric_vector"] for payload in surviving_payloads]
            actor_outputs = self.services.actor.score_feature_rows(feature_rows)
        scored_payloads: List[Dict[str, Any]] = []
        for payload, actor_output in zip(surviving_payloads, actor_outputs):
            scored_payloads.append(
                {
                    **payload,
                    **actor_output,
                    "final_score": float(actor_output["actor_score"]),
                }
            )
        scored_payloads.sort(key=lambda item: (item["actor_score"], item["candidate"]["candidate_id"]), reverse=True)
        for actor_rank, item in enumerate(scored_payloads, start=1):
            item["actor_rank"] = int(actor_rank)
            item["shortlist_topk"] = bool(actor_rank <= self.actor_top_k)
        shortlist = scored_payloads[: self.actor_top_k]
        if self.services.critic is not None and self.services.critic.llm_backend_available:
            critic = self.services.critic
            critic.score_candidates(
                task,
                [item["candidate"] for item in shortlist],
                total_slots=int(case_info["eval_total_slots"]),
                scheduled_tasks=shortlist[0]["scheduled_tasks"] if shortlist else [],
                overlap_intervals=shortlist[0]["overlap_intervals"] if shortlist else [],
                planning_start_date=case_info["planning_start_date"],
            )
            for rank, item in enumerate(shortlist):
                candidate = item["candidate"]
                assessment = critic.score_candidate(
                    task,
                    int(candidate.get("start_slot", 0)),
                    int(candidate.get("transfer_idx", 0)),
                    duration_h=int(candidate.get("duration_h", 0)),
                    total_slots=int(case_info["eval_total_slots"]),
                    scheduled_tasks=item["scheduled_tasks"],
                    overlap_intervals=item["overlap_intervals"],
                    planning_start_date=case_info["planning_start_date"],
                )
                penalty, intervened = self._risk_penalty(assessment)
                item["critic_assessment"] = assessment
                item["critic_penalty"] = float(penalty)
                item["critic_intervened"] = bool(intervened)
                item["final_score"] = float(item["actor_score"] - penalty)
                critic.critic_decisions += 1
                critic.critic_confidence_sum += float(assessment.get("critic_confidence", 0.0))
                critic.critic_reason_counts[str(assessment.get("critic_reason_top1", ""))] += 1
                for head_name, head_value in dict(assessment.get("critic_head_scores", {})).items():
                    critic.critic_head_sums[str(head_name)] += float(head_value)
                if intervened:
                    critic.critic_interventions += 1
                    self.intervention_examples.append(
                        {
                            "task_id": int(task["task_id"]),
                            "candidate_id": str(candidate["candidate_id"]),
                            "candidate_rank_before": int(rank),
                            "critic_penalty": float(penalty),
                            "critic_confidence": float(assessment.get("critic_confidence", 0.0)),
                            "critic_reason_top1": str(assessment.get("critic_reason_top1", "")),
                            "critic_head_scores": dict(assessment.get("critic_head_scores", {})),
                            "local_max_loading_proxy": float(
                                (assessment.get("structured_summary") or {}).get("local_max_loading_proxy", 0.0)
                            ),
                            "partial_schedule_conflict_count": float(
                                (assessment.get("structured_summary") or {}).get("partial_schedule_conflict_count", 0.0)
                            ),
                            "affected_task_count": float(
                                (assessment.get("structured_summary") or {}).get("affected_task_count", 0.0)
                            ),
                            "transfer_idx": int(candidate.get("transfer_idx", 0)),
                        }
                    )
        shortlist.sort(key=lambda item: (item["final_score"], item["candidate"]["candidate_id"]), reverse=True)
        runtime_result = self.services.runtime_shield.apply_runtime_policy(
            shortlist[: self.runtime_top_k],
            confidence_threshold=0.22,
            veto_risk_threshold=0.78,
        )
        kept = list(runtime_result["kept"])[: self.runtime_top_k]
        if not kept:
            kept = shortlist[:1]
        kept.sort(key=lambda item: (item["final_score"], item["candidate"]["candidate_id"]), reverse=True)
        self.module_stats["shield_vetoes"] += int(runtime_result["shield_veto_count"])
        self.module_stats["shield_fallbacks"] += int(1 if runtime_result["fallback_triggered"] else 0)
        kept_ids = {str(item["candidate"]["candidate_id"]) for item in kept}
        vetoed_ids = {str(item["candidate"]["candidate_id"]) for item in runtime_result.get("vetoed", [])}
        candidate_profiles: List[Dict[str, Any]] = []
        for rank, item in enumerate(shortlist):
            assessment = item.get("critic_assessment") or {}
            structured_summary = dict(assessment.get("structured_summary") or {})
            head_scores = dict(assessment.get("critic_head_scores") or {})
            candidate_id = str(item["candidate"]["candidate_id"])
            profile = {
                "task_id": int(task["task_id"]),
                "candidate_id": candidate_id,
                "candidate_rank_after_actor": int(rank),
                "actor_rank": int(item.get("actor_rank", rank + 1)),
                "shortlist_topk": bool(item.get("shortlist_topk", False)),
                "candidate_start_slot": int(item["candidate"].get("start_slot", -1)),
                "candidate_transfer_idx": int(item["candidate"].get("transfer_idx", 0)),
                "actor_score": float(item.get("actor_score", 0.0)),
                "model_actor_score": float(item.get("model_actor_score", item.get("actor_score", 0.0))),
                "structured_actor_bonus": float(item.get("structured_actor_bonus", 0.0)),
                "actor_method": str(item.get("actor_method", "")),
                "actor_feature_version": str((item.get("actor_features") or {}).get("feature_version", "")),
                "critic_total_score": float(assessment.get("safety_score", 0.5)),
                "critic_confidence": float(assessment.get("critic_confidence", 0.0)),
                "calibrated_confidence": float(assessment.get("calibrated_confidence", assessment.get("critic_confidence", 0.0))),
                "critic_uncertainty": float(assessment.get("critic_uncertainty", 1.0 - assessment.get("critic_confidence", 0.0))),
                "critic_reason_top1": str(assessment.get("critic_reason_top1", "")),
                "critic_head_scores": head_scores,
                "progress_head_scores": dict(assessment.get("progress_head_scores") or {}),
                "physical_risk_max": float(assessment.get("physical_risk_max", 0.0)),
                "critic_penalty": float(item.get("critic_penalty", 0.0)),
                "shield_penalty": float(item.get("shield_penalty", 0.0)),
                "final_score": float(item.get("final_score", 0.0)),
                "shield_decision": dict(item.get("shield_decision") or {}),
                "critic_intervened": bool(item.get("critic_intervened", False)),
                "critic_vetoed": candidate_id in vetoed_ids,
                "selected_by_runtime": candidate_id in kept_ids,
                "local_max_loading_proxy": float(structured_summary.get("local_max_loading_proxy", 0.0) or 0.0),
                "local_min_voltage_proxy": float(structured_summary.get("local_min_voltage_proxy", 1.0) or 1.0),
                "precheck_convergence_proxy": float(structured_summary.get("precheck_convergence_proxy", 0.0) or 0.0),
                "partial_schedule_conflict_count": int(structured_summary.get("partial_schedule_conflict_count", 0) or 0),
                "overload_case_marker": bool(
                    float(structured_summary.get("local_max_loading_proxy", 0.0) or 0.0) >= 100.0
                    or float(head_scores.get("overload_risk", assessment.get("overload_risk", 0.0)) or 0.0) >= 0.46
                ),
            }
            candidate_profiles.append(profile)
            self.candidate_trace.append(profile)
        self.last_trace.append(
            {
                "task_id": int(task["task_id"]),
                "candidate_count": int(len(payloads)),
                "shortlist_count": int(len(shortlist)),
                "runtime_kept_count": int(len(kept)),
                "top_candidate_id": str(kept[0]["candidate"]["candidate_id"]) if kept else "",
                "shield_veto_count": int(runtime_result["shield_veto_count"]),
                "shield_profile": str(runtime_result.get("profile", "")),
                "candidate_profiles": candidate_profiles,
                "selected_candidate_profile": next(
                    (profile for profile in candidate_profiles if profile["candidate_id"] == str(kept[0]["candidate"]["candidate_id"])),
                    {},
                ) if kept else {},
            }
        )
        return kept

    def _construct_initial_plan(
        self,
        case_info: Dict[str, Any],
        rng: random.Random,
    ) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
        schedule_state = self._build_state(case_info)
        plan: Dict[int, Dict[str, Any]] = {}
        for task in sorted(case_info["task_snapshot"], key=task_sort_key):
            payloads = self._build_candidate_payloads(
                task=task,
                candidates=list(case_info["candidate_bundle"]["candidates_by_task"][str(task["task_id"])]),
                case_info=case_info,
                schedule_state=schedule_state,
            )
            scored = self._score_candidates(task, payloads, case_info)
            if not scored:
                continue
            top_choices = scored[: min(2, len(scored))]
            chosen_item = top_choices[0]
            if len(top_choices) > 1 and rng.random() < 0.12:
                chosen_item = rng.choice(top_choices)
            chosen = dict(chosen_item["candidate"])
            plan[int(task["task_id"])] = chosen
            schedule_state.update_selection(int(task["task_id"]), chosen, reason="actor_critic_shield")
        return plan, schedule_state.summarize_window()

    def _propose_mutation(
        self,
        current_plan: Dict[int, Dict[str, Any]],
        case_info: Dict[str, Any],
        task: Dict[str, Any],
    ) -> Optional[Dict[int, Dict[str, Any]]]:
        state = self._build_state(case_info, current_plan)
        payloads = self._build_candidate_payloads(
            task=task,
            candidates=list(case_info["candidate_bundle"]["candidates_by_task"][str(task["task_id"])]),
            case_info=case_info,
            schedule_state=state,
        )
        scored = self._score_candidates(task, payloads, case_info)
        if not scored:
            return None
        current_candidate_id = current_plan[int(task["task_id"])]["candidate_id"]
        for item in scored:
            if item["candidate"]["candidate_id"] == current_candidate_id:
                continue
            mutated = copy.deepcopy(current_plan)
            mutated[int(task["task_id"])] = dict(item["candidate"])
            return mutated
        return None

    def run_case(
        self,
        case_info: Dict[str, Any],
        search_mutation_steps: int = 1,
    ) -> Dict[str, Any]:
        self.reset()
        if self.services.critic is not None and hasattr(self.services.critic, "reset_for_case"):
            self.services.critic.reset_for_case(case_info.get("load_data"))
        rng = random.Random(int(case_info["seed"]))
        plan_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        initial_plan, window_summary = self._construct_initial_plan(case_info, rng)
        best_plan = copy.deepcopy(initial_plan)
        best_eval = evaluate_plan(
            data_dir=case_info["data_dir"],
            task_snapshot=case_info["task_snapshot"],
            plan=best_plan,
            eval_window_days=int(case_info["eval_window_days"]),
            planning_horizon_days=int(case_info["planning_horizon_days"]),
            plan_cache=plan_cache,
        )
        search_trace: List[Dict[str, Any]] = [
            {
                "search_iter": 0,
                "candidate_reward": float(best_eval["reward"]),
                "best_reward_so_far": float(best_eval["reward"]),
                "accepted_as_best": True,
            }
        ]
        for step in range(int(search_mutation_steps)):
            target_task = rng.choice(sorted(case_info["task_snapshot"], key=task_sort_key))
            candidate_plan = self._propose_mutation(best_plan, case_info, target_task)
            if candidate_plan is None:
                continue
            candidate_eval = evaluate_plan(
                data_dir=case_info["data_dir"],
                task_snapshot=case_info["task_snapshot"],
                plan=candidate_plan,
                eval_window_days=int(case_info["eval_window_days"]),
                planning_horizon_days=int(case_info["planning_horizon_days"]),
                plan_cache=plan_cache,
            )
            accepted = compare_metric_rows(
                {
                    "total_reward": candidate_eval["reward"],
                    "task_completion_ratio": sum(
                        1 for item in candidate_plan.values()
                        if not item.get("is_skip", False) and int(item.get("start_slot", 0)) < int(case_info["eval_total_slots"])
                    ) / max(len(case_info["task_snapshot"]), 1),
                    "power_flow_success_rate": candidate_eval["reward_summary"].get("successful_slots", 0)
                    / max(candidate_eval["reward_summary"].get("total_slots", 1), 1),
                    "voltage_violations": candidate_eval["reward_summary"].get("total_voltage_violations", 0),
                    "line_overloads": candidate_eval["reward_summary"].get("total_line_overloads", 0),
                    "max_line_loading": candidate_eval["reward_summary"].get("max_line_loading", 0.0),
                },
                {
                    "total_reward": best_eval["reward"],
                    "task_completion_ratio": sum(
                        1 for item in best_plan.values()
                        if not item.get("is_skip", False) and int(item.get("start_slot", 0)) < int(case_info["eval_total_slots"])
                    ) / max(len(case_info["task_snapshot"]), 1),
                    "power_flow_success_rate": best_eval["reward_summary"].get("successful_slots", 0)
                    / max(best_eval["reward_summary"].get("total_slots", 1), 1),
                    "voltage_violations": best_eval["reward_summary"].get("total_voltage_violations", 0),
                    "line_overloads": best_eval["reward_summary"].get("total_line_overloads", 0),
                    "max_line_loading": best_eval["reward_summary"].get("max_line_loading", 0.0),
                },
            ) > 0
            if accepted:
                best_plan = candidate_plan
                best_eval = candidate_eval
            search_trace.append(
                {
                    "search_iter": int(step + 1),
                    "candidate_reward": float(candidate_eval["reward"]),
                    "best_reward_so_far": float(best_eval["reward"]),
                    "accepted_as_best": bool(accepted),
                }
            )
        return {
            "plan": best_plan,
            "eval_result": best_eval,
            "window_summary": window_summary,
            "planner_trace": list(self.last_trace),
            "search_trace": search_trace,
            "module_stats": {
                **dict(self.module_stats),
                **self.services.runtime_shield.summarize(),
            },
            "intervention_examples": self.intervention_examples[:10],
            "candidate_trace": self.candidate_trace,
        }
