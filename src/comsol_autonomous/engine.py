"""Dual simulation backends: LiveComsolBackend (MPh 1.4 + COMSOL 6.4) and MockComsolBackend."""

from __future__ import annotations

import csv
import math
import platform
import struct
import time
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .discovery import discover_environment
from .jvm_worker import SingleThreadJVMWorker
from .protocol import (
    BLOCKED_API_METHODS,
    ComsolMCPError,
    E_API_BLOCKED,
    E_BACKEND_UNAVAILABLE,
    E_EVAL_FAILED,
    E_EXPORT_FAILED,
    E_INVALID_API_CHAIN,
    E_INVALID_ARGUMENT,
    E_MODEL_ALREADY_EXISTS,
    E_MODEL_NOT_FOUND,
    E_NODE_NOT_FOUND,
    E_SESSION_NOT_STARTED,
    E_SOLVE_FAILED,
    resolve_safe_path,
    to_jsonable,
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _make_minimal_png(width: int = 320, height: int = 200, rgb: tuple[int, int, int] = (34, 102, 170)) -> bytes:
    """Create a valid minimal PNG image (used by MockComsolBackend for plot export tests)."""
    w = max(8, min(int(width), 1024))
    h = max(8, min(int(height), 1024))
    r, g, b = rgb
    row = bytes([0]) + bytes([r, g, b]) * w
    raw = row * h
    compressed = zlib.compress(raw, level=6)

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return _PNG_SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")


def _write_array_csv(path: Path, arr: np.ndarray, header: str = "value") -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(arr)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if a.ndim == 0:
            writer.writerow([header])
            writer.writerow([a.item()])
            rows = 1
        elif a.ndim == 1:
            writer.writerow(["index", header])
            for idx, val in enumerate(a.tolist()):
                writer.writerow([idx, val])
            rows = int(a.shape[0])
        elif a.ndim == 2:
            writer.writerow(["row", *[f"{header}_{c}" for c in range(a.shape[1])]])
            for r_idx, row in enumerate(a.tolist()):
                writer.writerow([r_idx, *row])
            rows = int(a.shape[0])
        else:
            flat = a.ravel()
            writer.writerow(["flat_index", header])
            for idx, val in enumerate(flat.tolist()):
                writer.writerow([idx, val])
            rows = int(flat.size)
    return {"path": str(path), "rows": rows, "bytes": path.stat().st_size}


def _check_api_method_allowed(method_name: Any) -> str:
    if not isinstance(method_name, str) or not method_name:
        raise ComsolMCPError(
            E_INVALID_API_CHAIN,
            "Each step in api_invoke must specify a non-empty string 'method'.",
        )
    if method_name.startswith("_"):
        raise ComsolMCPError(
            E_API_BLOCKED,
            f"Method '{method_name}' is blocked (private/dunder methods disallowed).",
        )
    if method_name in BLOCKED_API_METHODS:
        raise ComsolMCPError(
            E_API_BLOCKED,
            f"Method '{method_name}' is blocked by the COMSOL MCP security policy.",
            hint="Only COMSOL model API methods on com.comsol.* objects are allowed.",
        )
    return method_name


def _coerce_list_to_jarray(values: list[Any], jpype_mod: Any, force_type: str | None = None) -> Any:
    if force_type == "string":
        return jpype_mod.JArray(jpype_mod.JString)([str(v) for v in values])
    if force_type == "int":
        return jpype_mod.JArray(jpype_mod.JInt)([int(v) for v in values])
    if force_type == "double":
        return jpype_mod.JArray(jpype_mod.JDouble)([float(v) for v in values])
    if force_type == "bool":
        return jpype_mod.JArray(jpype_mod.JBoolean)([bool(v) for v in values])

    if not values:
        return jpype_mod.JArray(jpype_mod.JString)([])
    if all(isinstance(v, bool) for v in values):
        return jpype_mod.JArray(jpype_mod.JBoolean)(values)
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return jpype_mod.JArray(jpype_mod.JInt)(values)
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return jpype_mod.JArray(jpype_mod.JDouble)([float(v) for v in values])
    return jpype_mod.JArray(jpype_mod.JString)([str(v) for v in values])


def _java_set_property(feat: Any, key: str, value: Any, jpype_mod: Any) -> None:
    """Apply a property onto a COMSOL Java feature node with safe overload coercion."""
    candidates: list[Any] = []
    if isinstance(value, bool):
        candidates.extend([jpype_mod.JBoolean(value), "on" if value else "off"])
    elif isinstance(value, list):
        if not value:
            candidates.append(_coerce_list_to_jarray(value, jpype_mod, "string"))
        elif all(isinstance(v, bool) for v in value):
            candidates.append(_coerce_list_to_jarray(value, jpype_mod, "bool"))
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in value):
            candidates.extend(
                [
                    _coerce_list_to_jarray(value, jpype_mod, "int"),
                    _coerce_list_to_jarray(value, jpype_mod, "double"),
                    _coerce_list_to_jarray(value, jpype_mod, "string"),
                ]
            )
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            candidates.extend(
                [
                    _coerce_list_to_jarray(value, jpype_mod, "double"),
                    _coerce_list_to_jarray(value, jpype_mod, "string"),
                ]
            )
        else:
            candidates.append(_coerce_list_to_jarray(value, jpype_mod, "string"))
    elif isinstance(value, int):
        candidates.extend([jpype_mod.JInt(value), str(value)])
    elif isinstance(value, float):
        candidates.extend([jpype_mod.JDouble(value), str(value)])
    else:
        candidates.append(value)

    last_exc: Exception | None = None
    for cand in candidates:
        try:
            feat.set(key, cand)
            return
        except Exception as exc:
            last_exc = exc
    raise ComsolMCPError(
        E_INVALID_ARGUMENT,
        f"Failed to set property '{key}' = {value!r}: {last_exc}",
        hint="Check property names and expected value types via comsol_reference_lookup or comsol_model_inspect.",
    )


def _java_call_with_coercion(obj: Any, method_name: str, args: list[Any], jpype_mod: Any) -> Any:
    """Invoke a COMSOL Java method, retrying with typed JArray / scalar coercions on overload mismatch."""
    if not hasattr(obj, method_name):
        raise ComsolMCPError(
            E_INVALID_API_CHAIN,
            f"Method '{method_name}' does not exist on Java object '{obj.getClass().getName()}'.",
        )
    method = getattr(obj, method_name)

    attempts: list[list[Any]] = [list(args)]
    if any(isinstance(a, list) for a in args):
        attempts.append([_coerce_list_to_jarray(a, jpype_mod) if isinstance(a, list) else a for a in args])
        attempts.append([_coerce_list_to_jarray(a, jpype_mod, "string") if isinstance(a, list) else a for a in args])
        if any(isinstance(a, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a) for a in args):
            attempts.append([_coerce_list_to_jarray(a, jpype_mod, "double") if isinstance(a, list) else a for a in args])
    if any(isinstance(a, (int, float)) and not isinstance(a, bool) for a in args):
        attempts.append([str(a) if isinstance(a, (int, float)) and not isinstance(a, bool) else a for a in args])

    last_err: Exception | None = None
    for cand_args in attempts:
        try:
            return method(*cand_args)
        except TypeError as exc:
            last_err = exc
    raise ComsolMCPError(
        E_INVALID_API_CHAIN,
        f"Failed calling '{method_name}' with args {args!r}: {last_err}",
        hint="Verify argument count and Java overload types.",
    )


def _safe_float_attr(obj: Any, method_name: str) -> float | None:
    if not hasattr(obj, method_name):
        return None
    try:
        val = float(getattr(obj, method_name)())
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _safe_int_attr(obj: Any, method_name: str) -> int | None:
    if not hasattr(obj, method_name):
        return None
    try:
        return int(getattr(obj, method_name)())
    except Exception:
        return None


class SimulationBackend(ABC):
    """Abstract async simulation backend implemented by Live and Mock backends."""

    mode: str = "abstract"

    @abstractmethod
    async def session_start(
        self,
        cores: int | None = None,
        port: int = 0,
        multi: bool = True,
        renderer: str = "sw",
        version: str | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def session_attach(self, host: str = "localhost", port: int = 2036, cores: int | None = None) -> dict[str, Any]: ...

    @abstractmethod
    async def session_status(self) -> dict[str, Any]: ...

    @abstractmethod
    async def session_stop(self) -> dict[str, Any]: ...

    @abstractmethod
    async def model_create(self, name: str, label: str | None = None) -> dict[str, Any]: ...

    @abstractmethod
    async def model_load(self, path: str, name: str | None = None) -> dict[str, Any]: ...

    @abstractmethod
    async def model_list(self) -> dict[str, Any]: ...

    @abstractmethod
    async def model_save(self, name: str, path: str | None = None, format: str | None = None) -> dict[str, Any]: ...

    @abstractmethod
    async def model_remove(self, name: str) -> dict[str, Any]: ...

    @abstractmethod
    async def model_tree(self, name: str, max_depth: int = 4) -> dict[str, Any]: ...

    @abstractmethod
    async def model_inspect(self, name: str, node_path: str = "") -> dict[str, Any]: ...

    @abstractmethod
    async def param_set(
        self, name: str, params: dict[str, str], descriptions: dict[str, str] | None = None
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def param_list(self, name: str, evaluate: bool = True) -> dict[str, Any]: ...

    @abstractmethod
    async def component_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        sdim: int = 3,
        geom_tag: str = "geom1",
        mesh_tag: str = "mesh1",
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def geometry_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        feature_tag: str = "blk1",
        feature_type: str = "Block",
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def geometry_boolean(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        feature_tag: str = "dif1",
        op: str = "Difference",
        input_tags: list[str] | None = None,
        input2_tags: list[str] | None = None,
        keep: bool = False,
        keep_interior_boundaries: bool = False,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def geometry_build(self, name: str, comp_tag: str = "comp1", geom_tag: str = "geom1") -> dict[str, Any]: ...

    @abstractmethod
    async def material_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        mat_tag: str = "mat1",
        label: str | None = None,
        properties: dict[str, Any] | None = None,
        domains: list[int] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def physics_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        phys_tag: str = "ht",
        interface: str = "HeatTransfer",
        domains: list[int] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def physics_feature_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        phys_tag: str = "ht",
        feature_tag: str = "temp1",
        feature_type: str = "TemperatureBoundary",
        dim: int = 2,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def mesh_build(
        self,
        name: str,
        comp_tag: str = "comp1",
        mesh_tag: str = "mesh1",
        hauto: int = 5,
        hmax: str | float | None = None,
        hmin: str | float | None = None,
        hgrad: float | None = None,
        method: str = "auto",
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def study_create(
        self,
        name: str,
        study_tag: str = "std1",
        study_type: str = "Stationary",
        step_tag: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def study_solve(self, name: str, study_tag: str | None = None) -> dict[str, Any]: ...

    @abstractmethod
    async def model_validate(
        self,
        name: str,
        min_mesh_quality: float = 0.05,
        require_mesh: bool = True,
        require_study: bool = True,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def results_evaluate(
        self,
        name: str,
        expression: str | list[str],
        unit: str | list[str] | None = None,
        dataset: str | None = None,
        inner: str | list[int] | None = None,
        outer: int | None = None,
        save_csv: str | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def results_plot_export(
        self,
        name: str,
        output_path: str,
        expr: str | None = None,
        plot_group: str | None = None,
        dim: int = 3,
        dataset: str | None = None,
        width: int = 1024,
        height: int = 768,
        return_image: bool = False,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def results_export(
        self,
        name: str,
        export_tag: str | None = None,
        output_path: str | None = None,
        expr: str | None = None,
        dataset: str | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def api_invoke(
        self, name: str, steps: list[dict[str, Any]], return_result: bool = True
    ) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Mock backend for zero-license CI / protocol verification
# ---------------------------------------------------------------------------


@dataclass
class _MockModel:
    name: str
    label: str
    file_path: str | None = None
    parameters: dict[str, str] = field(default_factory=dict)
    descriptions: dict[str, str] = field(default_factory=dict)
    components: dict[str, dict[str, Any]] = field(default_factory=dict)
    studies: dict[str, dict[str, Any]] = field(default_factory=dict)
    solutions: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    plots: list[str] = field(default_factory=list)
    exports: list[str] = field(default_factory=list)
    problems: list[dict[str, Any]] = field(default_factory=list)


class MockComsolBackend(SimulationBackend):
    """Deterministic in-memory mock backend matching LiveComsolBackend schemas."""

    mode = "mock"

    def __init__(self, default_cores: int | None = 2, default_multi: bool = True) -> None:
        self._default_cores = default_cores or 2
        self._default_multi = default_multi
        self._started = False
        self._port: int | None = None
        self._host: str = "localhost"
        self._cores: int | None = None
        self._multi: bool = default_multi
        self._models: dict[str, _MockModel] = {}
        self._active_model: str | None = None

    def _ensure_started(self) -> None:
        if not self._started:
            self._started = True
            self._port = 2036
            self._cores = self._default_cores
            self._multi = self._default_multi

    def _get_model(self, name: str) -> _MockModel:
        self._ensure_started()
        if name not in self._models:
            raise ComsolMCPError(
                E_MODEL_NOT_FOUND,
                f"Model '{name}' is not loaded.",
                hint="Call comsol_model_list to inspect loaded models or comsol_model_create first.",
            )
        return self._models[name]

    async def session_start(
        self,
        cores: int | None = None,
        port: int = 0,
        multi: bool = True,
        renderer: str = "sw",
        version: str | None = None,
    ) -> dict[str, Any]:
        self._started = True
        self._cores = cores or self._default_cores
        self._port = port if port and port > 0 else 2036
        self._multi = bool(multi)
        self._host = "localhost"
        return await self.session_status()

    async def session_attach(self, host: str = "localhost", port: int = 2036, cores: int | None = None) -> dict[str, Any]:
        self._started = True
        self._host = host
        self._port = port
        self._cores = cores or self._default_cores
        self._multi = True
        return await self.session_status()

    async def session_status(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "connected": self._started,
            "version": "6.4-mock",
            "host": self._host if self._started else None,
            "port": self._port if self._started else None,
            "cores": self._cores if self._started else None,
            "multi": self._multi if self._started else None,
            "gui_attach_command": (
                f"/Applications/COMSOL64/Multiphysics/bin/comsol mphclient -port {self._port}"
                if self._started and self._port and self._multi
                else None
            ),
            "licensed_modules_count": 0,
            "loaded_models": list(self._models.keys()),
            "active_model": self._active_model,
        }

    async def session_stop(self) -> dict[str, Any]:
        was_connected = self._started
        self._started = False
        self._port = None
        self._models.clear()
        self._active_model = None
        return {"stopped": True, "was_connected": was_connected, "mode": self.mode}

    async def model_create(self, name: str, label: str | None = None) -> dict[str, Any]:
        self._ensure_started()
        if name in self._models:
            raise ComsolMCPError(
                E_MODEL_ALREADY_EXISTS,
                f"Model '{name}' already exists.",
                hint="Choose a new name or remove the existing model first.",
            )
        m = _MockModel(name=name, label=label or name)
        self._models[name] = m
        self._active_model = name
        return {"name": name, "label": m.label, "loaded_models": list(self._models.keys())}

    async def model_load(self, path: str, name: str | None = None) -> dict[str, Any]:
        self._ensure_started()
        p = resolve_safe_path(path, must_exist=True)
        model_name = name or p.stem
        m = _MockModel(name=model_name, label=p.name, file_path=str(p))
        self._models[model_name] = m
        self._active_model = model_name
        return {"name": model_name, "path": str(p), "mode": self.mode}

    async def model_list(self) -> dict[str, Any]:
        return {
            "active_model": self._active_model,
            "models": [
                {
                    "name": m.name,
                    "label": m.label,
                    "file": m.file_path,
                    "components": list(m.components.keys()),
                    "studies": list(m.studies.keys()),
                    "solutions": m.solutions,
                }
                for m in self._models.values()
            ],
        }

    async def model_save(self, name: str, path: str | None = None, format: str | None = None) -> dict[str, Any]:
        m = self._get_model(name)
        target_str = path or m.file_path or f"{name}.mph"
        target = resolve_safe_path(target_str, must_exist=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        fmt = (format or target.suffix.lstrip(".") or "mph").lower()
        if fmt == "java":
            content = f"public class {target.stem} {{\n  // mock COMSOL java export for {name}\n}}\n"
            target.write_text(content, encoding="utf-8")
        else:
            target.write_bytes(f"MOCK_COMSOL_{fmt.upper()}:{name}\n".encode("utf-8"))
        m.file_path = str(target)
        return {"name": name, "path": str(target), "format": fmt, "bytes": target.stat().st_size}

    async def model_remove(self, name: str) -> dict[str, Any]:
        self._get_model(name)
        del self._models[name]
        if self._active_model == name:
            self._active_model = next(iter(self._models.keys()), None)
        return {"removed": name, "remaining": list(self._models.keys())}

    async def model_tree(self, name: str, max_depth: int = 4) -> dict[str, Any]:
        m = self._get_model(name)
        return {
            "name": m.name,
            "label": m.label,
            "max_depth": max_depth,
            "parameters": dict(m.parameters),
            "components": m.components,
            "studies": m.studies,
            "solutions": m.solutions,
            "datasets": m.datasets,
            "plots": m.plots,
            "exports": m.exports,
        }

    async def model_inspect(self, name: str, node_path: str = "") -> dict[str, Any]:
        m = self._get_model(name)
        if not node_path:
            return {
                "path": "/",
                "type": "Model",
                "tag": m.name,
                "children": list(m.components.keys()) + list(m.studies.keys()),
                "problems": m.problems,
            }
        parts = [p for p in node_path.strip("/").split("/") if p]
        cur: Any = {"components": m.components, "studies": m.studies, "parameters": m.parameters}
        for part in parts:
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                raise ComsolMCPError(E_NODE_NOT_FOUND, f"Node path '{node_path}' not found in model '{name}'.")
        return {"path": node_path, "node": cur}

    async def param_set(
        self, name: str, params: dict[str, str], descriptions: dict[str, str] | None = None
    ) -> dict[str, Any]:
        m = self._get_model(name)
        for k, v in params.items():
            m.parameters[k] = str(v)
            if descriptions and k in descriptions:
                m.descriptions[k] = str(descriptions[k])
        return {"name": name, "updated": list(params.keys()), "count": len(m.parameters)}

    async def param_list(self, name: str, evaluate: bool = True) -> dict[str, Any]:
        m = self._get_model(name)
        items = []
        for k, expr in m.parameters.items():
            val: float | None = None
            if evaluate:
                try:
                    num = expr.split("[")[0].strip()
                    val = float(num)
                except Exception:
                    val = None
            items.append({"name": k, "expression": expr, "value_si": val, "description": m.descriptions.get(k, "")})
        return {"name": name, "parameters": items}

    async def component_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        sdim: int = 3,
        geom_tag: str = "geom1",
        mesh_tag: str = "mesh1",
    ) -> dict[str, Any]:
        m = self._get_model(name)
        m.components[comp_tag] = {
            "sdim": sdim,
            "geometries": {geom_tag: {"features": {}, "built": False, "selections": {}}},
            "materials": {},
            "physics": {},
            "meshes": {mesh_tag: {"hauto": 5, "built": False, "stats": {}}},
        }
        return {"name": name, "comp_tag": comp_tag, "sdim": sdim, "geom_tag": geom_tag, "mesh_tag": mesh_tag}

    async def geometry_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        feature_tag: str = "blk1",
        feature_type: str = "Block",
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        geom = m.components.setdefault(comp_tag, {"sdim": 3, "geometries": {}, "materials": {}, "physics": {}, "meshes": {}})["geometries"].setdefault(geom_tag, {"features": {}, "built": False, "selections": {}})
        geom["features"][feature_tag] = {"type": feature_type, "properties": dict(properties or {})}
        geom["built"] = False
        return {"name": name, "comp_tag": comp_tag, "geom_tag": geom_tag, "feature_tag": feature_tag, "feature_type": feature_type}

    async def geometry_boolean(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        feature_tag: str = "dif1",
        op: str = "Difference",
        input_tags: list[str] | None = None,
        input2_tags: list[str] | None = None,
        keep: bool = False,
        keep_interior_boundaries: bool = False,
    ) -> dict[str, Any]:
        props = {
            "input": list(input_tags or []),
            "input2": list(input2_tags or []),
            "keep": keep,
            "intbnd": keep_interior_boundaries,
        }
        return await self.geometry_add(name, comp_tag, geom_tag, feature_tag, op, props)

    async def geometry_build(self, name: str, comp_tag: str = "comp1", geom_tag: str = "geom1") -> dict[str, Any]:
        m = self._get_model(name)
        geom = m.components[comp_tag]["geometries"][geom_tag]
        geom["built"] = True
        n_feat = max(1, len(geom["features"]))
        return {
            "name": name,
            "comp_tag": comp_tag,
            "geom_tag": geom_tag,
            "built": True,
            "n_domains": n_feat,
            "n_boundaries": 6 * n_feat,
            "n_edges": 12 * n_feat,
            "n_vertices": 8 * n_feat,
        }

    async def material_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        mat_tag: str = "mat1",
        label: str | None = None,
        properties: dict[str, Any] | None = None,
        domains: list[int] | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        m.components[comp_tag]["materials"][mat_tag] = {
            "label": label or mat_tag,
            "properties": dict(properties or {}),
            "domains": domains if domains is not None else "all",
        }
        return {"name": name, "comp_tag": comp_tag, "mat_tag": mat_tag, "label": label or mat_tag}

    async def physics_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        phys_tag: str = "ht",
        interface: str = "HeatTransfer",
        domains: list[int] | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        m.components[comp_tag]["physics"][phys_tag] = {
            "interface": interface,
            "geom_tag": geom_tag,
            "domains": domains if domains is not None else "all",
            "features": {},
        }
        return {"name": name, "comp_tag": comp_tag, "phys_tag": phys_tag, "interface": interface}

    async def physics_feature_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        phys_tag: str = "ht",
        feature_tag: str = "temp1",
        feature_type: str = "TemperatureBoundary",
        dim: int = 2,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        phys = m.components[comp_tag]["physics"][phys_tag]
        sel_tag = None
        if box_selection:
            geom_tag = phys.get("geom_tag", "geom1")
            sel_tag = f"{geom_tag}_box_{feature_tag}"
            m.components[comp_tag]["geometries"][geom_tag]["selections"][sel_tag] = dict(box_selection)
        phys["features"][feature_tag] = {
            "type": feature_type,
            "dim": dim,
            "selection": sel_tag or selection,
            "properties": dict(properties or {}),
        }
        return {
            "name": name,
            "comp_tag": comp_tag,
            "phys_tag": phys_tag,
            "feature_tag": feature_tag,
            "feature_type": feature_type,
            "selection_tag": sel_tag,
            "selected_entities": [1],
        }

    async def mesh_build(
        self,
        name: str,
        comp_tag: str = "comp1",
        mesh_tag: str = "mesh1",
        hauto: int = 5,
        hmax: str | float | None = None,
        hmin: str | float | None = None,
        hgrad: float | None = None,
        method: str = "auto",
    ) -> dict[str, Any]:
        m = self._get_model(name)
        stats = {
            "num_elements": max(120, (10 - max(1, min(9, int(hauto)))) * 250),
            "num_vertices": max(45, (10 - max(1, min(9, int(hauto)))) * 70),
            "min_quality": 0.42,
            "mean_quality": 0.78,
            "volume": 1.6e-4,
        }
        m.components[comp_tag]["meshes"][mesh_tag] = {
            "hauto": hauto,
            "hmax": hmax,
            "hmin": hmin,
            "hgrad": hgrad,
            "method": method,
            "built": True,
            "stats": stats,
        }
        return {"name": name, "comp_tag": comp_tag, "mesh_tag": mesh_tag, "built": True, **stats}

    async def study_create(
        self,
        name: str,
        study_tag: str = "std1",
        study_type: str = "Stationary",
        step_tag: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        st_tag = step_tag or study_type[:4].lower()
        m.studies[study_tag] = {"type": study_type, "step_tag": st_tag, "properties": dict(properties or {}), "solved": False}
        return {"name": name, "study_tag": study_tag, "step_tag": st_tag, "study_type": study_type}

    async def study_solve(self, name: str, study_tag: str | None = None) -> dict[str, Any]:
        m = self._get_model(name)
        target = study_tag or next(iter(m.studies.keys()), None)
        if not target or target not in m.studies:
            raise ComsolMCPError(E_NODE_NOT_FOUND, f"Study '{target}' not found in model '{name}'.")
        m.studies[target]["solved"] = True
        sol_tag = f"sol_{target}"
        ds_tag = f"dset_{target}"
        if sol_tag not in m.solutions:
            m.solutions.append(sol_tag)
        if ds_tag not in m.datasets:
            m.datasets.append(ds_tag)
        return {
            "name": name,
            "study_tag": target,
            "solved": True,
            "wall_seconds": 0.05,
            "solutions": list(m.solutions),
            "datasets": list(m.datasets),
            "problems": list(m.problems),
        }

    async def model_validate(
        self,
        name: str,
        min_mesh_quality: float = 0.05,
        require_mesh: bool = True,
        require_study: bool = True,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        has_mesh = any(
            mesh.get("built")
            for comp in m.components.values()
            for mesh in comp.get("meshes", {}).values()
        )
        has_physics = any(bool(comp.get("physics")) for comp in m.components.values())
        has_study = bool(m.studies)
        min_q = 0.42 if has_mesh else None
        checks = {
            "no_model_problems": len(m.problems) == 0,
            "has_component": bool(m.components),
            "has_physics": has_physics,
            "has_built_mesh": (has_mesh if require_mesh else True),
            "mesh_quality_ok": (True if not require_mesh else (min_q is not None and min_q >= min_mesh_quality)),
            "has_study": (has_study if require_study else True),
        }
        passed = all(checks.values())
        recs: list[str] = []
        if not has_physics:
            recs.append("Add at least one physics interface with comsol_physics_add.")
        if require_mesh and not has_mesh:
            recs.append("Build a mesh with comsol_mesh_build.")
        if require_study and not has_study:
            recs.append("Create a study with comsol_study_create.")
        return {
            "name": name,
            "passed": passed,
            "min_mesh_quality_threshold": min_mesh_quality,
            "observed_min_mesh_quality": min_q,
            "checks": checks,
            "problems": list(m.problems),
            "recommendations": recs,
        }

    async def results_evaluate(
        self,
        name: str,
        expression: str | list[str],
        unit: str | list[str] | None = None,
        dataset: str | None = None,
        inner: str | list[int] | None = None,
        outer: int | None = None,
        save_csv: str | None = None,
    ) -> dict[str, Any]:
        self._get_model(name)
        arr = np.linspace(300.0, 400.0, 101, dtype=np.float64)
        csv_info = None
        if save_csv:
            csv_info = _write_array_csv(resolve_safe_path(save_csv), arr, header="value")
        return {
            "name": name,
            "expression": expression,
            "unit": unit,
            "dataset": dataset,
            "result": to_jsonable(arr),
            "csv_saved": csv_info,
        }

    async def results_plot_export(
        self,
        name: str,
        output_path: str,
        expr: str | None = None,
        plot_group: str | None = None,
        dim: int = 3,
        dataset: str | None = None,
        width: int = 1024,
        height: int = 768,
        return_image: bool = False,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        out = resolve_safe_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pg_tag = plot_group or "pg1"
        if pg_tag not in m.plots:
            m.plots.append(pg_tag)
        png = _make_minimal_png(width=min(width, 320), height=min(height, 200))
        out.write_bytes(png)
        res: dict[str, Any] = {
            "name": name,
            "plot_group": pg_tag,
            "output_path": str(out),
            "bytes": len(png),
            "valid_png": png.startswith(_PNG_SIGNATURE),
        }
        if return_image:
            res["_image_bytes"] = png
        return res

    async def results_export(
        self,
        name: str,
        export_tag: str | None = None,
        output_path: str | None = None,
        expr: str | None = None,
        dataset: str | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        out = resolve_safe_path(output_path or f"{name}_export.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("x,value\n0.0,300.0\n0.05,350.0\n0.1,400.0\n", encoding="utf-8")
        tag = export_tag or "data1"
        if tag not in m.exports:
            m.exports.append(tag)
        return {"name": name, "export_tag": tag, "output_path": str(out), "bytes": out.stat().st_size}

    async def api_invoke(
        self, name: str, steps: list[dict[str, Any]], return_result: bool = True
    ) -> dict[str, Any]:
        m = self._get_model(name)
        if not isinstance(steps, list) or not steps:
            raise ComsolMCPError(E_INVALID_API_CHAIN, "steps must be a non-empty list of {'method', 'args'} dicts.")
        executed: list[str] = []
        for step in steps:
            if not isinstance(step, dict):
                raise ComsolMCPError(E_INVALID_API_CHAIN, "Each step must be a dict.")
            method_name = _check_api_method_allowed(step.get("method"))
            args = step.get("args", [])
            if not isinstance(args, list):
                raise ComsolMCPError(E_INVALID_API_CHAIN, "step['args'] must be a list.")
            executed.append(f"{method_name}({len(args)} args)")
        result: Any = None
        if return_result:
            last_method = steps[-1]["method"]
            if last_method == "varnames":
                result = list(m.parameters.keys())
            else:
                result = f"mock_ok:{' -> '.join(executed)}"
        return {"name": name, "mode": self.mode, "chain": executed, "result": to_jsonable(result)}


# ---------------------------------------------------------------------------
# Live COMSOL 6.4 backend (MPh 1.4.0 + single-thread JPype worker)
# ---------------------------------------------------------------------------


class LiveComsolBackend(SimulationBackend):
    """Real COMSOL Multiphysics 6.4 backend via MPh 1.4.0 on a dedicated JVM thread."""

    mode = "live"

    def __init__(self, default_cores: int | None = None, default_multi: bool = True) -> None:
        self._default_cores = default_cores
        self._default_multi = default_multi
        self._worker = SingleThreadJVMWorker(thread_name_prefix="comsol-jvm")
        self._server: Any = None
        self._client: Any = None
        self._jpype: Any = None
        self._mph: Any = None
        self._models: dict[str, Any] = {}
        self._active_model: str | None = None
        self._host: str | None = None
        self._port: int | None = None
        self._cores: int | None = None
        self._multi: bool = default_multi
        self._renderer: str = "sw"
        self._owns_server: bool = False

    def _import_deps(self) -> tuple[Any, Any]:
        if self._mph is None or self._jpype is None:
            try:
                import jpype
                import mph
            except ImportError as exc:
                raise ComsolMCPError(
                    E_BACKEND_UNAVAILABLE,
                    f"Missing required Python package for live COMSOL backend: {exc}",
                    hint="Use comsol-autonomous/.venv or run with --backend mock.",
                ) from exc
            self._mph = mph
            self._jpype = jpype
        return self._mph, self._jpype

    def _sync_start(
        self,
        cores: int | None,
        port: int,
        multi: bool,
        renderer: str,
        version: str | None,
    ) -> dict[str, Any]:
        if self._client is not None:
            return self._sync_status()
        mph, _ = self._import_deps()
        backends = mph.discovery.find_backends()
        if not backends:
            raise ComsolMCPError(
                E_BACKEND_UNAVAILABLE,
                "No local COMSOL installation discovered by MPh.",
                hint="Check COMSOL installation or run with --backend mock.",
            )
        use_cores = cores if cores is not None else self._default_cores
        server_args = ["-3drend", renderer] if renderer else None
        self._server = mph.Server(
            cores=use_cores,
            version=version,
            port=port if port and port > 0 else None,
            multi="on" if multi else "off",
            arguments=server_args,
        )
        self._client = mph.Client(cores=use_cores, version=version, port=self._server.port)
        self._host = "localhost"
        self._port = int(self._server.port)
        self._cores = use_cores
        self._multi = bool(multi)
        self._renderer = renderer
        self._owns_server = True
        return self._sync_status()

    def _sync_ensure_client(self) -> Any:
        if self._client is None:
            self._sync_start(
                cores=self._default_cores,
                port=0,
                multi=self._default_multi,
                renderer=self._renderer,
                version=None,
            )
        return self._client

    def _sync_attach(self, host: str, port: int, cores: int | None) -> dict[str, Any]:
        if self._client is not None:
            self._sync_stop()
        mph, _ = self._import_deps()
        self._client = mph.Client(cores=cores, port=port, host=host)
        self._host = host
        self._port = int(port)
        self._cores = cores
        self._multi = True
        self._owns_server = False
        # Discover any models already loaded on the external server
        try:
            for m in self._client.models():
                self._models[m.name()] = m
                if self._active_model is None:
                    self._active_model = m.name()
        except Exception:
            pass
        return self._sync_status()

    def _sync_status(self) -> dict[str, Any]:
        env = discover_environment()
        comsol_bin = env.get("comsol_bin") or "comsol"
        connected = self._client is not None
        version = None
        mod_count = 0
        if connected:
            try:
                version = str(self._client.version)
            except Exception:
                version = None
            try:
                mod_count = len(self._client.modules())
            except Exception:
                mod_count = 0
        return {
            "mode": self.mode,
            "connected": connected,
            "version": version,
            "host": self._host if connected else None,
            "port": self._port if connected else None,
            "cores": self._cores if connected else self._default_cores,
            "multi": self._multi if connected else self._default_multi,
            "owns_server": self._owns_server if connected else False,
            "renderer": self._renderer,
            "jvm_thread_id": self._worker.thread_id,
            "gui_attach_command": (
                f"{comsol_bin} mphclient -port {self._port}"
                if connected and self._port and self._multi
                else None
            ),
            "licensed_modules_count": mod_count,
            "loaded_models": list(self._models.keys()),
            "active_model": self._active_model,
        }

    def _sync_stop(self) -> dict[str, Any]:
        was_connected = self._client is not None or self._server is not None
        errors: list[str] = []
        if self._client is not None:
            try:
                self._client.disconnect()
            except Exception as exc:
                errors.append(f"disconnect: {exc}")
            self._client = None
        if self._server is not None and self._owns_server:
            try:
                self._server.stop(timeout=15)
            except Exception as exc:
                errors.append(f"server.stop: {exc}")
            self._server = None
        self._models.clear()
        self._active_model = None
        self._host = None
        self._port = None
        self._owns_server = False
        result: dict[str, Any] = {"stopped": True, "was_connected": was_connected, "mode": self.mode}
        if errors:
            result["warnings"] = errors
        return result

    def _get_model(self, name: str) -> Any:
        self._sync_ensure_client()
        if name not in self._models:
            # Check client models list in case loaded externally
            for m in self._client.models():
                if m.name() == name:
                    self._models[name] = m
                    break
        if name not in self._models:
            raise ComsolMCPError(
                E_MODEL_NOT_FOUND,
                f"Model '{name}' is not loaded.",
                hint="Call comsol_model_list to inspect loaded models or comsol_model_create/comsol_model_load first.",
            )
        return self._models[name]

    def _serialize_problems(self, model: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        try:
            for prob in model.problems():
                out.append(to_jsonable(prob))
        except Exception as exc:
            out.append({"warning": f"Could not inspect model.problems(): {exc}"})
        return out

    async def session_start(
        self,
        cores: int | None = None,
        port: int = 0,
        multi: bool = True,
        renderer: str = "sw",
        version: str | None = None,
    ) -> dict[str, Any]:
        return await self._worker.run(self._sync_start, cores, port, multi, renderer, version)

    async def session_attach(self, host: str = "localhost", port: int = 2036, cores: int | None = None) -> dict[str, Any]:
        return await self._worker.run(self._sync_attach, host, port, cores)

    async def session_status(self) -> dict[str, Any]:
        return await self._worker.run(self._sync_status)

    async def session_stop(self) -> dict[str, Any]:
        return await self._worker.run(self._sync_stop)

    async def model_create(self, name: str, label: str | None = None) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            client = self._sync_ensure_client()
            if name in self._models:
                raise ComsolMCPError(
                    E_MODEL_ALREADY_EXISTS,
                    f"Model '{name}' already exists.",
                    hint="Use a different name or remove the existing model first.",
                )
            model = client.create(name)
            if label:
                try:
                    model.java.label(label)
                except Exception:
                    pass
            self._models[name] = model
            self._active_model = name
            return {"name": name, "label": label or name, "loaded_models": list(self._models.keys())}

        return await self._worker.run(_op)

    async def model_load(self, path: str, name: str | None = None) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            client = self._sync_ensure_client()
            p = resolve_safe_path(path, must_exist=True)
            model = client.load(str(p))
            actual_name = model.name()
            if name and name != actual_name:
                try:
                    model.rename(name)
                    actual_name = name
                except Exception:
                    pass
            self._models[actual_name] = model
            self._active_model = actual_name
            return {"name": actual_name, "path": str(p), "loaded_models": list(self._models.keys())}

        return await self._worker.run(_op)

    async def model_list(self) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            if self._client is None:
                return {"connected": False, "active_model": None, "models": []}
            models_info = []
            for key, model in self._models.items():
                try:
                    models_info.append(
                        {
                            "name": key,
                            "file": str(model.file()) if model.file() else None,
                            "components": model.components(),
                            "geometries": model.geometries(),
                            "physics": model.physics(),
                            "meshes": model.meshes(),
                            "studies": model.studies(),
                            "solutions": model.solutions(),
                        }
                    )
                except Exception as exc:
                    models_info.append({"name": key, "error": str(exc)})
            return {"connected": True, "active_model": self._active_model, "models": models_info}

        return await self._worker.run(_op)

    async def model_save(self, name: str, path: str | None = None, format: str | None = None) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            target = resolve_safe_path(path) if path else (Path(str(model.file())) if model.file() else resolve_safe_path(f"{name}.mph"))
            target.parent.mkdir(parents=True, exist_ok=True)
            ext = (format or target.suffix.lstrip(".") or "mph").lower()
            if ext == "java":
                model.java.save(str(target), "java")
            elif ext == "m":
                model.java.save(str(target), "m")
            else:
                model.save(path=str(target), format=format)
            if not target.exists():
                raise ComsolMCPError(E_EXPORT_FAILED, f"Save completed without creating file: {target}")
            return {
                "name": name,
                "path": str(target),
                "format": ext,
                "bytes": target.stat().st_size,
            }

        return await self._worker.run(_op)

    async def model_remove(self, name: str) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            self._client.remove(model)
            del self._models[name]
            if self._active_model == name:
                self._active_model = next(iter(self._models.keys()), None)
            return {"removed": name, "remaining": list(self._models.keys())}

        return await self._worker.run(_op)

    async def model_tree(self, name: str, max_depth: int = 4) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            return {
                "name": name,
                "max_depth": max_depth,
                "parameters": model.parameters(),
                "components": model.components(),
                "geometries": model.geometries(),
                "materials": model.materials(),
                "physics": model.physics(),
                "multiphysics": model.multiphysics(),
                "meshes": model.meshes(),
                "studies": model.studies(),
                "solutions": model.solutions(),
                "datasets": model.datasets(),
                "plots": model.plots(),
                "exports": model.exports(),
                "selections": model.selections(),
                "functions": model.functions(),
            }

        return await self._worker.run(_op)

    async def model_inspect(self, name: str, node_path: str = "") -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            if not node_path or node_path == "/":
                return {
                    "path": "/",
                    "type": "Model",
                    "name": model.name(),
                    "version": model.version(),
                    "components": model.components(),
                    "physics": model.physics(),
                    "studies": model.studies(),
                    "problems": self._serialize_problems(model),
                }
            node = model / node_path.strip("/")
            if not node.exists():
                raise ComsolMCPError(
                    E_NODE_NOT_FOUND,
                    f"Node '{node_path}' does not exist in model '{name}'.",
                    hint="Inspect comsol_model_tree first to see exact node names.",
                )
            return {
                "path": node_path,
                "name": node.name(),
                "tag": node.tag(),
                "type": node.type(),
                "properties": to_jsonable(node.properties()),
                "children": [c.name() for c in node.children()],
                "problems": to_jsonable(node.problems()),
            }

        return await self._worker.run(_op)

    async def param_set(
        self, name: str, params: dict[str, str], descriptions: dict[str, str] | None = None
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            for k, v in params.items():
                model.parameter(k, str(v))
                if descriptions and k in descriptions:
                    model.description(k, str(descriptions[k]))
            return {"name": name, "updated": list(params.keys()), "count": len(model.parameters())}

        return await self._worker.run(_op)

    async def param_list(self, name: str, evaluate: bool = True) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            raw_params = model.parameters(evaluate=False)
            descs = model.descriptions()
            eval_map: dict[str, Any] = {}
            if evaluate:
                try:
                    eval_map = model.parameters(evaluate=True)
                except Exception:
                    for k in raw_params:
                        try:
                            eval_map[k] = model.parameter(k, evaluate=True)
                        except Exception:
                            eval_map[k] = None
            items = [
                {
                    "name": k,
                    "expression": v,
                    "value_si": to_jsonable(eval_map.get(k)) if evaluate else None,
                    "description": descs.get(k, ""),
                }
                for k, v in raw_params.items()
            ]
            return {"name": name, "parameters": items}

        return await self._worker.run(_op)

    async def component_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        sdim: int = 3,
        geom_tag: str = "geom1",
        mesh_tag: str = "mesh1",
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            jm = model.java
            comp = jm.component().create(comp_tag, True)
            if geom_tag:
                comp.geom().create(geom_tag, int(sdim))
            if mesh_tag:
                comp.mesh().create(mesh_tag)
            return {
                "name": name,
                "comp_tag": comp_tag,
                "sdim": int(sdim),
                "geom_tag": geom_tag,
                "mesh_tag": mesh_tag,
            }

        return await self._worker.run(_op)

    async def geometry_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        feature_tag: str = "blk1",
        feature_type: str = "Block",
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            geom = model.java.component(comp_tag).geom(geom_tag)
            feat = geom.create(feature_tag, feature_type)
            for k, v in (properties or {}).items():
                _java_set_property(feat, k, v, jpype_mod)
            return {
                "name": name,
                "comp_tag": comp_tag,
                "geom_tag": geom_tag,
                "feature_tag": feature_tag,
                "feature_type": feature_type,
                "properties_applied": list((properties or {}).keys()),
            }

        return await self._worker.run(_op)

    async def geometry_boolean(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        feature_tag: str = "dif1",
        op: str = "Difference",
        input_tags: list[str] | None = None,
        input2_tags: list[str] | None = None,
        keep: bool = False,
        keep_interior_boundaries: bool = False,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            geom = model.java.component(comp_tag).geom(geom_tag)
            feat = geom.create(feature_tag, op)
            if input_tags:
                feat.selection("input").set(_coerce_list_to_jarray(list(input_tags), jpype_mod, "string"))
            if input2_tags and op in ("Difference", "Compose"):
                feat.selection("input2").set(_coerce_list_to_jarray(list(input2_tags), jpype_mod, "string"))
            _java_set_property(feat, "keep", bool(keep), jpype_mod)
            try:
                _java_set_property(feat, "intbnd", bool(keep_interior_boundaries), jpype_mod)
            except Exception:
                pass
            return {
                "name": name,
                "comp_tag": comp_tag,
                "geom_tag": geom_tag,
                "feature_tag": feature_tag,
                "op": op,
            }

        return await self._worker.run(_op)

    async def geometry_build(self, name: str, comp_tag: str = "comp1", geom_tag: str = "geom1") -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            geom = model.java.component(comp_tag).geom(geom_tag)
            geom.run()
            return {
                "name": name,
                "comp_tag": comp_tag,
                "geom_tag": geom_tag,
                "built": True,
                "n_domains": _safe_int_attr(geom, "getNDomains"),
                "n_boundaries": _safe_int_attr(geom, "getNBoundaries"),
                "n_edges": _safe_int_attr(geom, "getNEdges"),
                "n_vertices": _safe_int_attr(geom, "getNVertices"),
            }

        return await self._worker.run(_op)

    async def material_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        mat_tag: str = "mat1",
        label: str | None = None,
        properties: dict[str, Any] | None = None,
        domains: list[int] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            comp = model.java.component(comp_tag)
            mat = comp.material().create(mat_tag, "Common")
            if label:
                mat.label(label)
            if domains is None:
                mat.selection().all()
            else:
                mat.selection().set(_coerce_list_to_jarray(list(domains), jpype_mod, "int"))
            pg = mat.propertyGroup("def")
            for k, v in (properties or {}).items():
                _java_set_property(pg, k, v, jpype_mod)
            return {
                "name": name,
                "comp_tag": comp_tag,
                "mat_tag": mat_tag,
                "label": label or mat_tag,
                "properties_applied": list((properties or {}).keys()),
                "domains": domains if domains is not None else "all",
            }

        return await self._worker.run(_op)

    async def physics_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        phys_tag: str = "ht",
        interface: str = "HeatTransfer",
        domains: list[int] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            comp = model.java.component(comp_tag)
            phys = comp.physics().create(phys_tag, interface, geom_tag)
            if domains is not None:
                phys.selection().set(_coerce_list_to_jarray(list(domains), jpype_mod, "int"))
            return {
                "name": name,
                "comp_tag": comp_tag,
                "geom_tag": geom_tag,
                "phys_tag": phys_tag,
                "interface": interface,
                "domains": domains if domains is not None else "default",
            }

        return await self._worker.run(_op)

    async def physics_feature_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        phys_tag: str = "ht",
        feature_tag: str = "temp1",
        feature_type: str = "TemperatureBoundary",
        dim: int = 2,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            comp = model.java.component(comp_tag)
            phys = comp.physics(phys_tag)

            # Determine geometry tag attached to this physics interface
            geom_tags = list(comp.geom().tags())
            geom_tag = str(geom_tags[0]) if geom_tags else "geom1"

            created_sel_name: str | None = None
            selected_entities: list[int] = []

            if box_selection:
                geom = comp.geom(geom_tag)
                raw_sel_tag = f"box_{feature_tag}"
                # Ensure unique tag if reused
                existing_sels = set(str(t) for t in geom.selection().tags())
                if raw_sel_tag in existing_sels:
                    idx = 1
                    while f"{raw_sel_tag}_{idx}" in existing_sels:
                        idx += 1
                    raw_sel_tag = f"{raw_sel_tag}_{idx}"
                sel_feat = geom.create(raw_sel_tag, "BoxSelection")
                sel_dim = int(box_selection.get("entitydim", dim))
                _java_set_property(sel_feat, "entitydim", sel_dim, jpype_mod)
                _java_set_property(sel_feat, "condition", str(box_selection.get("condition", "inside")), jpype_mod)
                for bound in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
                    if bound in box_selection and box_selection[bound] is not None:
                        _java_set_property(sel_feat, bound, str(box_selection[bound]), jpype_mod)
                geom.run(raw_sel_tag)
                created_sel_name = f"{geom_tag}_{raw_sel_tag}"

            feat = phys.create(feature_tag, feature_type, int(dim))
            if created_sel_name is not None:
                feat.selection().named(created_sel_name)
                try:
                    selected_entities = [int(x) for x in list(feat.selection().entities(int(dim)))]
                except Exception:
                    selected_entities = []
            elif selection == "all":
                feat.selection().all()
            elif isinstance(selection, str) and selection:
                feat.selection().named(selection)
            elif isinstance(selection, list) and selection:
                feat.selection().set(_coerce_list_to_jarray(selection, jpype_mod, "int"))
                selected_entities = [int(x) for x in selection]

            for k, v in (properties or {}).items():
                _java_set_property(feat, k, v, jpype_mod)

            return {
                "name": name,
                "comp_tag": comp_tag,
                "phys_tag": phys_tag,
                "feature_tag": feature_tag,
                "feature_type": feature_type,
                "dim": int(dim),
                "selection_tag": created_sel_name,
                "selected_entities": selected_entities,
                "properties_applied": list((properties or {}).keys()),
            }

        return await self._worker.run(_op)

    async def mesh_build(
        self,
        name: str,
        comp_tag: str = "comp1",
        mesh_tag: str = "mesh1",
        hauto: int = 5,
        hmax: str | float | None = None,
        hmin: str | float | None = None,
        hgrad: float | None = None,
        method: str = "auto",
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            comp = model.java.component(comp_tag)
            mesh = comp.mesh(mesh_tag)

            existing_feats = [str(t) for t in mesh.feature().tags()]
            size_node = mesh.feature("size") if "size" in existing_feats else mesh.create("size", "Size")
            has_custom = any(x is not None for x in (hmax, hmin, hgrad))
            if has_custom:
                _java_set_property(size_node, "custom", True, jpype_mod)
                if hmax is not None:
                    _java_set_property(size_node, "hmaxactive", True, jpype_mod)
                    _java_set_property(size_node, "hmax", str(hmax), jpype_mod)
                if hmin is not None:
                    _java_set_property(size_node, "hminactive", True, jpype_mod)
                    _java_set_property(size_node, "hmin", str(hmin), jpype_mod)
                if hgrad is not None:
                    _java_set_property(size_node, "hgradactive", True, jpype_mod)
                    _java_set_property(size_node, "hgrad", float(hgrad), jpype_mod)
            else:
                _java_set_property(size_node, "hauto", max(1, min(9, int(hauto))), jpype_mod)

            if method != "existing":
                has_generator = any(
                    mesh.feature(t).getType() in ("FreeTet", "FreeTri", "Edge", "Mapped", "Swept", "FreeQuad")
                    for t in existing_feats
                    if t != "size"
                )
                if not has_generator:
                    geom_tags = list(comp.geom().tags())
                    sdim = 3
                    if geom_tags:
                        sdim = int(comp.geom(str(geom_tags[0])).getSDim())
                    gen_type = {3: "FreeTet", 2: "FreeTri", 1: "Edge"}.get(sdim, "FreeTet")
                    gen_tag = {3: "ftet1", 2: "ftri1", 1: "edg1"}.get(sdim, "ftet1")
                    mesh.create(gen_tag, gen_type)

            mesh.run()
            stat = mesh.stat()
            num_elements = _safe_int_attr(stat, "getNumElem") or _safe_int_attr(mesh, "getNumElem")
            num_vertices = _safe_int_attr(stat, "getNumVertex") or _safe_int_attr(mesh, "getNumVertex")
            min_quality = _safe_float_attr(stat, "getMinQuality")
            mean_quality = _safe_float_attr(stat, "getMeanQuality")
            volume = _safe_float_attr(stat, "getVolume")

            return {
                "name": name,
                "comp_tag": comp_tag,
                "mesh_tag": mesh_tag,
                "built": True,
                "num_elements": num_elements,
                "num_vertices": num_vertices,
                "min_quality": min_quality,
                "mean_quality": mean_quality,
                "volume": volume,
            }

        return await self._worker.run(_op)

    async def study_create(
        self,
        name: str,
        study_tag: str = "std1",
        study_type: str = "Stationary",
        step_tag: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            jm = model.java
            existing_studies = [str(t) for t in jm.study().tags()]
            study = jm.study(study_tag) if study_tag in existing_studies else jm.study().create(study_tag)
            st_tag = step_tag or {
                "Stationary": "stat",
                "Transient": "time",
                "Eigenfrequency": "eig",
                "Frequency": "freq",
                "Parametric": "param",
            }.get(study_type, study_type[:4].lower())
            step = study.create(st_tag, study_type)
            for k, v in (properties or {}).items():
                _java_set_property(step, k, v, jpype_mod)
            return {
                "name": name,
                "study_tag": study_tag,
                "step_tag": st_tag,
                "study_type": study_type,
                "properties_applied": list((properties or {}).keys()),
            }

        return await self._worker.run(_op)

    def _normalize_arm64_solvers(self, model: Any, study_tag: str | None) -> list[str]:
        """Switch unsupported PARDISO direct solver nodes to MUMPS on macOS Apple Silicon."""
        if not (platform.system() == "Darwin" and platform.machine() == "arm64"):
            return []
        jm = model.java
        switched: list[str] = []
        try:
            target_studies = [study_tag] if study_tag else [str(t) for t in jm.study().tags()]
            if len(list(jm.sol().tags())) == 0:
                for st in target_studies:
                    try:
                        jm.study(st).createAutoSequences("all")
                    except Exception:
                        pass

            def _walk_features(feature_list: Any, path_prefix: str) -> None:
                for tag in [str(t) for t in feature_list.tags()]:
                    feat = feature_list.get(tag)
                    cur_path = f"{path_prefix}/{tag}"
                    try:
                        if str(feat.getType()) == "Direct":
                            if str(feat.getString("linsolver")).lower() == "pardiso":
                                feat.set("linsolver", "mumps")
                                switched.append(cur_path)
                    except Exception:
                        pass
                    try:
                        sub = feat.feature()
                        if sub is not None and len(list(sub.tags())) > 0:
                            _walk_features(sub, cur_path)
                    except Exception:
                        pass

            for sol_tag in [str(t) for t in jm.sol().tags()]:
                _walk_features(jm.sol(sol_tag).feature(), sol_tag)
        except Exception:
            pass
        return switched

    async def study_solve(self, name: str, study_tag: str | None = None) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            switched = self._normalize_arm64_solvers(model, study_tag)
            t0 = time.monotonic()
            try:
                if study_tag:
                    model.java.study(study_tag).run()
                else:
                    model.solve()
            except Exception as exc:
                raise ComsolMCPError(
                    E_SOLVE_FAILED,
                    f"Solve failed for model '{name}' (study={study_tag}): {exc}",
                    hint="Call comsol_model_validate and inspect boundary conditions, materials, and mesh quality.",
                ) from exc
            wall = time.monotonic() - t0
            problems = self._serialize_problems(model)
            res: dict[str, Any] = {
                "name": name,
                "study_tag": study_tag or (model.studies()[0] if model.studies() else None),
                "solved": True,
                "wall_seconds": round(wall, 3),
                "solutions": model.solutions(),
                "datasets": model.datasets(),
                "problems": problems,
            }
            if switched:
                res["arm64_solver_auto_switched_to_mumps"] = switched
            return res

        return await self._worker.run(_op)

    async def model_validate(
        self,
        name: str,
        min_mesh_quality: float = 0.05,
        require_mesh: bool = True,
        require_study: bool = True,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            jm = model.java
            problems = self._serialize_problems(model)
            comps = [str(t) for t in jm.component().tags()]
            has_physics = False
            has_mesh = False
            min_q: float | None = None
            for ct in comps:
                comp = jm.component(ct)
                if list(comp.physics().tags()):
                    has_physics = True
                for mt in [str(t) for t in comp.mesh().tags()]:
                    mesh = comp.mesh(mt)
                    ne = _safe_int_attr(mesh, "getNumElem")
                    if ne and ne > 0:
                        has_mesh = True
                        try:
                            mq = _safe_float_attr(mesh.stat(), "getMinQuality")
                            if mq is not None:
                                min_q = mq if min_q is None else min(min_q, mq)
                        except Exception:
                            pass
            has_study = len(list(jm.study().tags())) > 0
            params_ok = True
            bad_params: list[str] = []
            for k in model.parameters(evaluate=False):
                try:
                    model.parameter(k, evaluate=True)
                except Exception:
                    params_ok = False
                    bad_params.append(k)

            checks = {
                "no_model_problems": len(problems) == 0,
                "parameters_evaluate": params_ok,
                "has_component": bool(comps),
                "has_physics": has_physics,
                "has_built_mesh": (has_mesh if require_mesh else True),
                "mesh_quality_ok": (
                    True
                    if not require_mesh
                    else (min_q is not None and min_q >= min_mesh_quality)
                ),
                "has_study": (has_study if require_study else True),
            }
            recs: list[str] = []
            if not params_ok:
                recs.append(f"Fix unevaluated parameters: {bad_params}")
            if not has_physics:
                recs.append("Add a physics interface via comsol_physics_add.")
            if require_mesh and not has_mesh:
                recs.append("Build mesh via comsol_mesh_build.")
            if require_mesh and min_q is not None and min_q < min_mesh_quality:
                recs.append(f"Refine mesh: min_quality={min_q:.4f} < threshold={min_mesh_quality}.")
            if require_study and not has_study:
                recs.append("Create a study via comsol_study_create.")
            return {
                "name": name,
                "passed": all(checks.values()),
                "min_mesh_quality_threshold": min_mesh_quality,
                "observed_min_mesh_quality": min_q,
                "checks": checks,
                "problems": problems,
                "recommendations": recs,
            }

        return await self._worker.run(_op)

    async def results_evaluate(
        self,
        name: str,
        expression: str | list[str],
        unit: str | list[str] | None = None,
        dataset: str | None = None,
        inner: str | list[int] | None = None,
        outer: int | None = None,
        save_csv: str | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            try:
                res = model.evaluate(
                    expression,
                    unit=unit,
                    dataset=dataset,
                    inner=inner,
                    outer=outer,
                )
            except Exception as exc:
                raise ComsolMCPError(
                    E_EVAL_FAILED,
                    f"Evaluation failed for expression {expression!r}: {exc}",
                    hint="Verify the model has been solved and the expression variable exists (e.g. 'T', 'solid.mises').",
                ) from exc
            csv_info = None
            if save_csv:
                out_path = resolve_safe_path(save_csv)
                if isinstance(res, list):
                    csv_info = _write_array_csv(out_path, np.column_stack([np.asarray(x).ravel() for x in res]), header="expr")
                else:
                    csv_info = _write_array_csv(out_path, np.asarray(res), header=str(expression))
            return {
                "name": name,
                "expression": expression,
                "unit": unit,
                "dataset": dataset,
                "result": to_jsonable(res),
                "csv_saved": csv_info,
            }

        return await self._worker.run(_op)

    async def results_plot_export(
        self,
        name: str,
        output_path: str,
        expr: str | None = None,
        plot_group: str | None = None,
        dim: int = 3,
        dataset: str | None = None,
        width: int = 1024,
        height: int = 768,
        return_image: bool = False,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            jm = model.java
            out = resolve_safe_path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            pg_tag = plot_group or "pg_mcp"
            existing_pgs = [str(t) for t in jm.result().tags()]

            try:
                if pg_tag not in existing_pgs:
                    pg_type = {3: "PlotGroup3D", 2: "PlotGroup2D", 1: "PlotGroup1D"}.get(int(dim), "PlotGroup3D")
                    pg = jm.result().create(pg_tag, pg_type)
                    if dataset:
                        pg.set("data", dataset)
                    if expr:
                        sub_type = "LineGraph" if int(dim) == 1 else "Surface"
                        sub = pg.create("surf1", sub_type)
                        sub.set("expr", str(expr))
                else:
                    pg = jm.result(pg_tag)
                pg.run()

                exp_tag = "img_mcp"
                existing_exps = [str(t) for t in jm.result().export().tags()]
                if exp_tag in existing_exps:
                    jm.result().export().remove(exp_tag)

                exp = None
                last_err: Exception | None = None
                for exp_type in ("Image", f"Image{int(dim)}D", "Image3D", "Image2D"):
                    try:
                        exp = jm.result().export().create(exp_tag, exp_type)
                        break
                    except Exception as exc:
                        last_err = exc
                if exp is None:
                    raise RuntimeError(f"Could not create Image export node: {last_err}")

                _, jpype_mod = self._import_deps()
                exp.set("sourceobject", pg_tag)
                exp.set("imagetype", "png")
                exp.set("pngfilename", str(out))
                try:
                    exp.set("size", "manual")
                except Exception:
                    pass
                try:
                    exp.set("unit", "px")
                except Exception:
                    pass
                _java_set_property(exp, "width", int(width), jpype_mod)
                _java_set_property(exp, "height", int(height), jpype_mod)
                try:
                    exp.set("resolution", "96")
                except Exception:
                    pass
                exp.run()
            except Exception as exc:
                raise ComsolMCPError(
                    E_EXPORT_FAILED,
                    f"Plot image export failed: {exc}",
                    hint="Ensure the model is solved and plot expression/dataset is valid.",
                ) from exc

            if not out.exists() or out.stat().st_size == 0:
                raise ComsolMCPError(E_EXPORT_FAILED, f"Image export did not produce a non-empty file: {out}")
            raw_bytes = out.read_bytes()
            if not raw_bytes.startswith(_PNG_SIGNATURE):
                raise ComsolMCPError(E_EXPORT_FAILED, f"Exported file does not have a valid PNG signature: {out}")

            res: dict[str, Any] = {
                "name": name,
                "plot_group": pg_tag,
                "output_path": str(out),
                "bytes": len(raw_bytes),
                "valid_png": True,
            }
            if return_image:
                res["_image_bytes"] = raw_bytes
            return res

        return await self._worker.run(_op)

    async def results_export(
        self,
        name: str,
        export_tag: str | None = None,
        output_path: str | None = None,
        expr: str | None = None,
        dataset: str | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            jm = model.java
            out = resolve_safe_path(output_path) if output_path else None
            if out:
                out.parent.mkdir(parents=True, exist_ok=True)
            try:
                if export_tag and export_tag in [str(t) for t in jm.result().export().tags()] and not expr:
                    exp = jm.result().export(export_tag)
                    if out:
                        exp.set("filename", str(out))
                    exp.run()
                    actual_out = out or Path(str(exp.getString("filename")))
                    return {
                        "name": name,
                        "export_tag": export_tag,
                        "output_path": str(actual_out),
                        "bytes": actual_out.stat().st_size if actual_out.exists() else 0,
                    }

                if not expr or not out:
                    raise ComsolMCPError(
                        E_INVALID_ARGUMENT,
                        "Provide either an existing export_tag or both expr and output_path.",
                    )
                tag = export_tag or "data_mcp"
                if tag in [str(t) for t in jm.result().export().tags()]:
                    jm.result().export().remove(tag)
                exp = jm.result().export().create(tag, "Data")
                if dataset:
                    exp.set("data", dataset)
                exp.set("expr", _coerce_list_to_jarray([expr], jpype_mod, "string"))
                exp.set("filename", str(out))
                exp.run()
                return {
                    "name": name,
                    "export_tag": tag,
                    "output_path": str(out),
                    "bytes": out.stat().st_size if out.exists() else 0,
                }
            except ComsolMCPError:
                raise
            except Exception as exc:
                raise ComsolMCPError(E_EXPORT_FAILED, f"Data export failed: {exc}") from exc

        return await self._worker.run(_op)

    async def api_invoke(
        self, name: str, steps: list[dict[str, Any]], return_result: bool = True
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            if not isinstance(steps, list) or not steps:
                raise ComsolMCPError(
                    E_INVALID_API_CHAIN,
                    "steps must be a non-empty list of {'method': str, 'args': list} objects.",
                )
            current: Any = model.java
            executed: list[str] = []
            for idx, step in enumerate(steps):
                if not isinstance(step, dict):
                    raise ComsolMCPError(E_INVALID_API_CHAIN, f"Step {idx} must be a dict.")
                method_name = _check_api_method_allowed(step.get("method"))
                args = step.get("args", [])
                if not isinstance(args, list):
                    raise ComsolMCPError(E_INVALID_API_CHAIN, f"Step {idx} 'args' must be a list.")

                # Enforce class-prefix boundary on every receiver object
                cls_name = str(current.getClass().getName()) if hasattr(current, "getClass") else type(current).__name__
                if not cls_name.startswith("com.comsol."):
                    raise ComsolMCPError(
                        E_API_BLOCKED,
                        f"Cannot invoke '{method_name}' on non-COMSOL class '{cls_name}' at step {idx}.",
                        hint="Traversal is restricted strictly to com.comsol.* model API objects.",
                    )

                current = _java_call_with_coercion(current, method_name, args, jpype_mod)
                executed.append(f"{method_name}({len(args)} args)")
                if current is None and idx < len(steps) - 1:
                    raise ComsolMCPError(
                        E_INVALID_API_CHAIN,
                        f"Step {idx} ('{method_name}') returned null before chain completed.",
                    )
            return {
                "name": name,
                "mode": self.mode,
                "chain": executed,
                "result": to_jsonable(current) if return_result else None,
            }

        return await self._worker.run(_op)

    def shutdown_sync(self) -> None:
        try:
            self._worker.run_sync(self._sync_stop)
        finally:
            self._worker.shutdown(wait=True)
