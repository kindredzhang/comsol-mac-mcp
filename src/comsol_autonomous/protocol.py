"""Formal protocol constants, error codes, response envelopes, and serialization helpers."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL_NAME = "comsol-simulation-mcp"
PROTOCOL_VERSION = "2.0.0"
SERVER_VERSION = "0.3.0"

# Standardized error taxonomy (20 codes)
E_BACKEND_UNAVAILABLE = "E_BACKEND_UNAVAILABLE"
E_SESSION_NOT_STARTED = "E_SESSION_NOT_STARTED"
E_MODEL_NOT_FOUND = "E_MODEL_NOT_FOUND"
E_MODEL_ALREADY_EXISTS = "E_MODEL_ALREADY_EXISTS"
E_NODE_NOT_FOUND = "E_NODE_NOT_FOUND"
E_INVALID_API_CHAIN = "E_INVALID_API_CHAIN"
E_API_BLOCKED = "E_API_BLOCKED"
E_SOLVE_FAILED = "E_SOLVE_FAILED"
E_CONVERGENCE_OR_MESH_GATE = "E_CONVERGENCE_OR_MESH_GATE"
E_EVAL_FAILED = "E_EVAL_FAILED"
E_EXPORT_FAILED = "E_EXPORT_FAILED"
E_JOB_NOT_FOUND = "E_JOB_NOT_FOUND"
E_COMPILE_FAILED = "E_COMPILE_FAILED"
E_PATH_SECURITY = "E_PATH_SECURITY"
E_INVALID_ARGUMENT = "E_INVALID_ARGUMENT"
E_MANUAL_INDEX_ERROR = "E_MANUAL_INDEX_ERROR"
E_BLUEPRINT_NOT_FOUND = "E_BLUEPRINT_NOT_FOUND"
E_CONVERGENCE_STUDY_FAILED = "E_CONVERGENCE_STUDY_FAILED"
E_SWEEP_FAILED = "E_SWEEP_FAILED"
E_DIFF_FAILED = "E_DIFF_FAILED"

ALL_ERROR_CODES = (
    E_BACKEND_UNAVAILABLE,
    E_SESSION_NOT_STARTED,
    E_MODEL_NOT_FOUND,
    E_MODEL_ALREADY_EXISTS,
    E_NODE_NOT_FOUND,
    E_INVALID_API_CHAIN,
    E_API_BLOCKED,
    E_SOLVE_FAILED,
    E_CONVERGENCE_OR_MESH_GATE,
    E_EVAL_FAILED,
    E_EXPORT_FAILED,
    E_JOB_NOT_FOUND,
    E_COMPILE_FAILED,
    E_PATH_SECURITY,
    E_INVALID_ARGUMENT,
    E_MANUAL_INDEX_ERROR,
    E_BLUEPRINT_NOT_FOUND,
    E_CONVERGENCE_STUDY_FAILED,
    E_SWEEP_FAILED,
    E_DIFF_FAILED,
)

# Forbidden reflection/OS/execution method names for comsol_api_invoke
BLOCKED_API_METHODS = frozenset(
    {
        "getClass",
        "forName",
        "getClassLoader",
        "getRuntime",
        "exec",
        "exit",
        "halt",
        "load",
        "loadLibrary",
        "ProcessBuilder",
        "setSecurityManager",
        "newInstance",
        "getDeclaredMethod",
        "getDeclaredMethods",
        "getDeclaredField",
        "getDeclaredFields",
        "getDeclaredConstructor",
        "getDeclaredConstructors",
        "getMethod",
        "getMethods",
        "getField",
        "getFields",
        "invoke",
        "setAccessible",
        "defineClass",
        "getSystemClassLoader",
        "getenv",
        "getProperties",
        "setProperty",
    }
)


@dataclass
class ComsolMCPError(Exception):
    """Structured error carrying protocol error code, message, remediation hint, and details."""

    code: str
    message: str
    hint: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"

    def to_envelope(self) -> dict[str, Any]:
        return err_result(
            code=self.code,
            message=self.message,
            hint=self.hint,
            details=self.details or None,
        )


def ok_result(
    data: Any,
    warnings: list[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized successful protocol envelope."""
    envelope: dict[str, Any] = {
        "ok": True,
        "protocol": PROTOCOL_NAME,
        "protocol_version": PROTOCOL_VERSION,
        "data": to_jsonable(data),
    }
    if warnings:
        envelope["warnings"] = list(warnings)
    if meta:
        envelope["meta"] = to_jsonable(meta)
    return envelope


def err_result(
    code: str,
    message: str,
    hint: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized error protocol envelope."""
    err_obj: dict[str, Any] = {
        "code": code,
        "message": str(message),
    }
    if hint:
        err_obj["hint"] = hint
    if details is not None:
        err_obj["details"] = to_jsonable(details)
    return {
        "ok": False,
        "protocol": PROTOCOL_NAME,
        "protocol_version": PROTOCOL_VERSION,
        "error": err_obj,
    }


def _safe_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _ndarray_to_jsonable(arr: np.ndarray, max_array_items: int) -> dict[str, Any]:
    flat = np.asarray(arr).ravel()
    size = int(flat.size)
    result: dict[str, Any] = {
        "_type": "ndarray",
        "shape": [int(d) for d in arr.shape],
        "dtype": str(arr.dtype),
        "size": size,
    }

    if size > 0 and (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
        numeric = flat.astype(np.float64)
        finite_mask = np.isfinite(numeric)
        n_nonfinite = int(size - int(np.count_nonzero(finite_mask)))
        if n_nonfinite:
            result["nonfinite_count"] = n_nonfinite
        if np.any(finite_mask):
            finite_vals = numeric[finite_mask]
            result["min"] = float(np.min(finite_vals))
            result["max"] = float(np.max(finite_vals))
            result["mean"] = float(np.mean(finite_vals))
            result["std"] = float(np.std(finite_vals))
        else:
            result["min"] = None
            result["max"] = None
            result["mean"] = None
            result["std"] = None

    truncated = size > max_array_items
    result["truncated"] = truncated
    sample_source = flat[:max_array_items] if truncated else flat
    if np.issubdtype(arr.dtype, np.floating):
        result["values"] = [_safe_float(v) for v in sample_source.tolist()]
    elif np.issubdtype(arr.dtype, np.complexfloating):
        result["values"] = [
            {"real": _safe_float(v.real), "imag": _safe_float(v.imag)}
            for v in sample_source.tolist()
        ]
    else:
        result["values"] = [to_jsonable(v, max_array_items=max_array_items) for v in sample_source.tolist()]
    return result


def to_jsonable(obj: Any, max_array_items: int = 64, _depth: int = 0) -> Any:
    """Convert Python, NumPy, Path, mph.Node, and JPype Java objects into JSON-safe structures."""
    if _depth > 16:
        return repr(obj)

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)

    if isinstance(obj, complex):
        return {"real": _safe_float(obj.real), "imag": _safe_float(obj.imag)}

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, np.ndarray):
        return _ndarray_to_jsonable(obj, max_array_items=max_array_items)

    if isinstance(obj, np.generic):
        return to_jsonable(obj.item(), max_array_items=max_array_items, _depth=_depth + 1)

    if isinstance(obj, dict):
        return {
            str(k): to_jsonable(v, max_array_items=max_array_items, _depth=_depth + 1)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple, set)):
        items = list(obj)
        if len(items) > max_array_items and _depth > 0:
            return {
                "_type": "list_truncated",
                "total_length": len(items),
                "truncated": True,
                "values": [
                    to_jsonable(v, max_array_items=max_array_items, _depth=_depth + 1)
                    for v in items[:max_array_items]
                ],
            }
        return [
            to_jsonable(v, max_array_items=max_array_items, _depth=_depth + 1)
            for v in items
        ]

    if isinstance(obj, bytes):
        return {"_type": "bytes", "length": len(obj)}

    cls_module = type(obj).__module__
    if cls_module.startswith("mph.") and hasattr(obj, "tag") and hasattr(obj, "name"):
        try:
            return {
                "_type": "mph_node",
                "name": str(obj.name()),
                "tag": str(obj.tag()),
                "node_type": str(obj.type()) if hasattr(obj, "type") else None,
            }
        except Exception:
            return str(obj)

    if "jpype" in cls_module or cls_module.startswith("java.") or cls_module.startswith("com.comsol."):
        return _java_to_jsonable(obj, max_array_items=max_array_items, _depth=_depth + 1)

    return str(obj)


def _java_to_jsonable(obj: Any, max_array_items: int, _depth: int) -> Any:
    """Best-effort conversion for JPype Java scalars, arrays, collections, and COMSOL handles."""
    try:
        import jpype

        if isinstance(obj, jpype.JString):
            return str(obj)
        if isinstance(obj, jpype.JBoolean):
            return bool(obj)
        if isinstance(obj, (jpype.JByte, jpype.JShort, jpype.JInt, jpype.JLong)):
            return int(obj)
        if isinstance(obj, (jpype.JFloat, jpype.JDouble)):
            val = float(obj)
            return val if math.isfinite(val) else str(val)
        if isinstance(obj, jpype.JArray):
            py_items = list(obj)
            if len(py_items) > max_array_items:
                return {
                    "_type": "java_array",
                    "length": len(py_items),
                    "truncated": True,
                    "values": [
                        to_jsonable(v, max_array_items=max_array_items, _depth=_depth + 1)
                        for v in py_items[:max_array_items]
                    ],
                }
            return [
                to_jsonable(v, max_array_items=max_array_items, _depth=_depth + 1)
                for v in py_items
            ]
        jcls = str(obj.getClass().getName()) if hasattr(obj, "getClass") else type(obj).__name__
        if jcls.startswith("java.lang.String"):
            return str(obj)
        if jcls in ("java.lang.Integer", "java.lang.Long", "java.lang.Short", "java.lang.Byte"):
            return int(obj)
        if jcls in ("java.lang.Double", "java.lang.Float"):
            val = float(obj)
            return val if math.isfinite(val) else str(val)
        if jcls == "java.lang.Boolean":
            return bool(obj)
        if jcls.startswith("java.util.") and hasattr(obj, "iterator"):
            items = list(obj)
            return to_jsonable(items, max_array_items=max_array_items, _depth=_depth + 1)
        return {"_type": "java_object", "class": jcls, "repr": str(obj)[:300]}
    except Exception:
        return repr(obj)[:300]


def resolve_safe_path(path_str: str, must_exist: bool = False) -> Path:
    """Validate and resolve a local filesystem path with optional allowlist enforcement."""
    if not isinstance(path_str, str) or not path_str.strip():
        raise ComsolMCPError(
            E_INVALID_ARGUMENT,
            "Path must be a non-empty string.",
            hint="Provide an absolute path or a path relative to the server working directory.",
        )
    if "\x00" in path_str:
        raise ComsolMCPError(E_PATH_SECURITY, "Path contains forbidden NUL byte.")

    resolved = Path(path_str).expanduser().resolve()

    allowed_env = os.environ.get("COMSOL_MCP_ALLOWED_DIRS", "").strip()
    if allowed_env:
        allowed_roots = [
            Path(entry).expanduser().resolve()
            for entry in allowed_env.split(os.pathsep)
            if entry.strip()
        ]
        if allowed_roots and not any(
            resolved == root or root in resolved.parents for root in allowed_roots
        ):
            raise ComsolMCPError(
                E_PATH_SECURITY,
                f"Path '{resolved}' is outside COMSOL_MCP_ALLOWED_DIRS.",
                hint="Use a path inside an allowed directory or update COMSOL_MCP_ALLOWED_DIRS.",
                details={"allowed_dirs": [str(r) for r in allowed_roots]},
            )

    if must_exist and not resolved.exists():
        raise ComsolMCPError(
            E_INVALID_ARGUMENT,
            f"Path does not exist: {resolved}",
            hint="Verify the file path and ensure the file has been created first.",
        )
    return resolved


def summarize_protocol_spec() -> dict[str, Any]:
    """Return a concise machine-readable specification of the COMSOL Agent MCP v2.0 protocol."""
    tool_groups = {
        "session_and_discovery": [
            "comsol_discover",
            "comsol_session_start",
            "comsol_session_attach",
            "comsol_session_status",
            "comsol_session_stop",
        ],
        "model_lifecycle": [
            "comsol_model_create",
            "comsol_model_load",
            "comsol_model_list",
            "comsol_model_save",
            "comsol_model_remove",
            "comsol_model_tree",
            "comsol_model_inspect",
        ],
        "introspection_and_manuals": [
            "comsol_node_schema",
            "comsol_reference_lookup",
            "comsol_manual_list",
            "comsol_manual_index",
            "comsol_manual_search",
        ],
        "parameters_and_definitions": [
            "comsol_param_set",
            "comsol_param_list",
            "comsol_selection_create",
            "comsol_variable_set",
            "comsol_function_create",
            "comsol_coupling_create",
        ],
        "geometry_materials_physics": [
            "comsol_component_create",
            "comsol_geometry_add",
            "comsol_geometry_boolean",
            "comsol_geometry_build",
            "comsol_material_library",
            "comsol_material_create",
            "comsol_physics_add",
            "comsol_physics_feature_add",
            "comsol_multiphysics_add",
        ],
        "mesh": [
            "comsol_mesh_build",
            "comsol_mesh_feature_add",
        ],
        "study_solver_diagnostics": [
            "comsol_study_create",
            "comsol_solver_configure",
            "comsol_study_solve",
            "comsol_model_validate",
            "comsol_study_diagnose",
            "comsol_model_submit_batch",
        ],
        "postprocessing_and_visual_qa": [
            "comsol_dataset_create",
            "comsol_results_evaluate",
            "comsol_results_derived_value",
            "comsol_results_plot_export",
            "comsol_results_export",
            "comsol_visual_inspect",
        ],
        "scientific_verification": [
            "comsol_mesh_convergence_study",
            "comsol_parametric_sweep_batch",
            "comsol_model_diff",
        ],
        "blueprints": [
            "comsol_blueprint_list",
            "comsol_blueprint_build",
        ],
        "universal_safe_api": [
            "comsol_api_invoke",
        ],
        "async_batch_and_gates": [
            "comsol_batch_compile",
            "comsol_batch_start",
            "comsol_batch_status",
            "comsol_batch_log",
            "comsol_batch_cancel",
            "comsol_batch_list",
            "comsol_check_csv_gate",
        ],
    }
    return {
        "protocol_name": PROTOCOL_NAME,
        "protocol_version": PROTOCOL_VERSION,
        "server_version": SERVER_VERSION,
        "transports": ["stdio", "streamable-http"],
        "backends": ["live", "mock"],
        "tool_count": sum(len(v) for v in tool_groups.values()),
        "concurrency_model": {
            "jvm_thread_affinity": "single_dedicated_worker_thread",
            "executor": "ThreadPoolExecutor(max_workers=1, thread_name_prefix='comsol-jvm')",
            "batch_execution": "async_subprocess_non_blocking",
            "gui_attach": "client_server_multi_on",
        },
        "response_envelope": {
            "success": {"ok": True, "protocol": PROTOCOL_NAME, "protocol_version": PROTOCOL_VERSION, "data": "..."},
            "error": {"ok": False, "protocol": PROTOCOL_NAME, "protocol_version": PROTOCOL_VERSION, "error": {"code": "E_*", "message": "...", "hint": "..."}},
        },
        "error_codes": list(ALL_ERROR_CODES),
        "tool_groups": tool_groups,
        "resources": [
            "comsol://status",
            "comsol://models",
            "comsol://model/{name}/tree",
            "comsol://model/{name}/parameters",
            "comsol://model/{name}/problems",
            "comsol://jobs",
            "comsol://materials",
            "comsol://blueprints",
            "comsol://protocol/spec",
        ],
        "prompts": [
            "comsol_simulate_workflow",
            "comsol_diagnose_convergence",
            "comsol_batch_java_workflow",
            "comsol_autonomous_research_loop",
            "comsol_mesh_independence_workflow",
        ],
        "security_boundaries": {
            "api_invoke_root": "model.java",
            "api_invoke_allowed_intermediate_prefixes": ["com.comsol."],
            "api_invoke_blocked_methods": sorted(BLOCKED_API_METHODS),
            "path_allowlist_env": "COMSOL_MCP_ALLOWED_DIRS",
            "never_modifies_license_or_drm": True,
        },
        "context_window_protection": {
            "default_max_array_items": 64,
            "ndarray_summary_fields": ["shape", "dtype", "size", "min", "max", "mean", "std", "truncated", "values"],
            "large_results_strategy": "Write full arrays to CSV via save_csv or results_export; return summary + bounded preview.",
        },
    }
