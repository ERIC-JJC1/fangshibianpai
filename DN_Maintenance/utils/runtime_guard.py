from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Optional


class RuntimeActivationError(RuntimeError):
    """Raised when a configured module silently falls back or fails to activate."""


def _sha256_if_present(path: Optional[str]) -> str:
    if not path or not os.path.exists(path) or not os.path.isfile(path):
        return ""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable_metadata(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        if isinstance(value, dict):
            return {str(k): _jsonable_metadata(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_jsonable_metadata(v) for v in value]
        return str(value)


def _critic_provenance(service: Any) -> Dict[str, Any]:
    if service is None:
        return {
            "critic_checkpoint_path": "",
            "critic_adapter_sha256": "",
            "critic_heads_sha256": "",
            "critic_model_metadata": {},
        }
    lora_service = getattr(service, "lora_service", None)
    checkpoint_path = (
        getattr(lora_service, "model_path", None)
        or getattr(service, "lora_model_path", None)
        or ""
    )
    checkpoint_path = os.path.abspath(str(checkpoint_path)) if checkpoint_path else ""
    metadata = getattr(lora_service, "model_metadata", {}) if lora_service is not None else {}
    return {
        "critic_checkpoint_path": checkpoint_path,
        "critic_adapter_sha256": _sha256_if_present(os.path.join(checkpoint_path, "adapter_model.safetensors")),
        "critic_heads_sha256": _sha256_if_present(os.path.join(checkpoint_path, "heads.pth")),
        "critic_model_metadata": _jsonable_metadata(metadata if isinstance(metadata, dict) else {}),
    }


def build_active_module_manifest(
    *,
    method_name: str,
    expected_critic: str,
    expected_shield_profile: str,
    actor_version: str,
    critic: Any,
    shield: Any,
    metrics: Optional[Dict[str, Any]] = None,
    fallback_triggered: int = 0,
    full_physics_enabled: bool = True,
) -> Dict[str, Any]:
    metrics = metrics or {}
    llm_enabled = bool(getattr(critic, "llm_enabled", False)) if critic is not None else False
    critic_backend_available = bool(getattr(critic, "llm_backend_available", False)) if critic is not None else False
    critic_version = str(getattr(critic, "score_semantics", "disabled")) if critic is not None else "disabled"
    service = getattr(critic, "service", None) if critic is not None else None
    provenance = _critic_provenance(service)
    return {
        "method_name": method_name,
        "configured_critic": expected_critic,
        "configured_shield_profile": expected_shield_profile,
        "actor_version": str(actor_version),
        "critic_version": critic_version,
        "critic_backend_available": critic_backend_available,
        "critic_supports_physics_heads": bool(getattr(critic, "supports_physics_heads", False)) if critic is not None else False,
        "critic_backend_name": str(getattr(service, "backend_name", "unavailable")) if service is not None else "unavailable",
        "critic_backend_error": str(getattr(service, "backend_error", "")) if service is not None else "",
        **provenance,
        "shield_profile": str(getattr(shield, "profile", "")),
        "shield_enabled": bool(shield is not None),
        "shield_version": str(getattr(shield, "VERSION", "")),
        "llm_enabled": llm_enabled,
        "llm_call_count": int(metrics.get("llm_call_count", 0) or 0),
        "llm_fallback_count": int(metrics.get("llm_fallback_count", 0) or 0),
        "critic_decisions": int(metrics.get("critic_decisions", 0) or 0),
        "critic_intervention_rate": float(metrics.get("critic_intervention_rate", 0.0) or 0.0),
        "fallback_triggered": int(fallback_triggered),
        "full_physics_enabled": bool(full_physics_enabled),
    }


def assert_runtime_modules_active(
    manifest: Dict[str, Any],
    *,
    require_critic_backend: bool = False,
    require_critic_calls: bool = False,
    require_shield_profile: Optional[str] = None,
) -> None:
    failures = []
    if require_critic_backend and not bool(manifest.get("critic_backend_available", False)):
        failures.append("critic backend is not available")
    if require_critic_backend and str(manifest.get("critic_version", "disabled")) in {"", "disabled", "None"}:
        failures.append("critic_version is disabled")
    if require_critic_calls and int(manifest.get("llm_call_count", 0) or 0) <= 0:
        failures.append("critic backend made zero calls")
    if require_shield_profile and str(manifest.get("shield_profile", "")) != str(require_shield_profile):
        failures.append(
            f"shield profile mismatch: expected {require_shield_profile}, got {manifest.get('shield_profile')}"
        )
    if require_shield_profile and not bool(manifest.get("shield_enabled", False)):
        failures.append("shield is not enabled")
    if not bool(manifest.get("full_physics_enabled", False)):
        failures.append("full physics verification is not enabled")
    if failures:
        raise RuntimeActivationError("; ".join(failures))
