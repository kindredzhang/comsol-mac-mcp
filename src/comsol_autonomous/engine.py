"""Dual simulation backends: LiveComsolBackend (MPh 1.4 + COMSOL 6.x) and MockComsolBackend (v2.0)."""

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
from .materials import get_material_preset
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
    E_SOLVE_FAILED,
    resolve_safe_path,
    to_jsonable,
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_CAMERA_VIEW_PRESETS: dict[str, dict[str, list[float]]] = {
    "iso": {"position": [1.0, -1.2, 0.9], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]},
    "xy": {"position": [0.0, 0.0, 1.5], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]},
    "xz": {"position": [0.0, -1.5, 0.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]},
    "yz": {"position": [1.5, 0.0, 0.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]},
}


def _make_minimal_png(width: int = 320, height: int = 200, rgb: tuple[int, int, int] = (34, 102, 170)) -> bytes:
    """Create a valid minimal PNG image (used by MockComsolBackend for plot/visual export tests)."""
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
    """Apply a property onto a COMSOL Java feature node with explicit JPype scalar/array boxing."""
    candidates: list[Any] = []
    if isinstance(value, bool):
        candidates.extend([jpype_mod.JBoolean(value), "on" if value else "off"])
    elif isinstance(value, list):
        if not value:
            candidates.append(_coerce_list_to_jarray(value, jpype_mod, "string"))
        elif all(isinstance(v, list) for v in value):
            # 2D matrix support (e.g. CutLine3D genpoints, Interpolation tables)
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for row in value for x in row):
                candidates.extend(
                    [
                        jpype_mod.JArray(jpype_mod.JDouble, 2)([[float(x) for x in row] for row in value]),
                        jpype_mod.JArray(jpype_mod.JString, 2)([[str(x) for x in row] for row in value]),
                    ]
                )
            else:
                candidates.append(jpype_mod.JArray(jpype_mod.JString, 2)([[str(x) for x in row] for row in value]))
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
        hint="Use comsol_node_schema to inspect exact property names, value types, and allowed values.",
    )


def _java_get_property_value(java_node: Any, key: str) -> Any:
    try:
        vtype = str(java_node.getValueType(key)) if hasattr(java_node, "getValueType") else ""
    except Exception:
        vtype = ""
    getters = {
        "String": "getString",
        "StringArray": "getStringArray",
        "Int": "getInt",
        "IntArray": "getIntArray",
        "Double": "getDouble",
        "DoubleArray": "getDoubleArray",
        "Boolean": "getBoolean",
        "BooleanArray": "getBooleanArray",
    }
    preferred = getters.get(vtype)
    order = ([preferred] if preferred else []) + [
        "getString",
        "getStringArray",
        "getBoolean",
        "getInt",
        "getDouble",
        "getDoubleArray",
        "getIntArray",
    ]
    seen: set[str] = set()
    for getter in order:
        if not getter or getter in seen or not hasattr(java_node, getter):
            continue
        seen.add(getter)
        try:
            return to_jsonable(getattr(java_node, getter)(key))
        except Exception:
            continue
    return None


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


def _merge_material_properties(preset: str | None, properties: dict[str, Any] | None) -> tuple[str | None, dict[str, Any]]:
    merged: dict[str, Any] = {}
    label: str | None = None
    if preset:
        p = get_material_preset(preset)
        label = p["label"]
        merged.update(p["properties"])
    if properties:
        merged.update(properties)
    return label, merged


class SimulationBackend(ABC):
    """Abstract async simulation backend implemented by Live and Mock backends."""

    mode: str = "abstract"

    @abstractmethod
    async def session_start(
        self, cores: int | None = None, port: int = 0, multi: bool = True, renderer: str = "sw", version: str | None = None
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
    async def node_schema(self, name: str, node_path: str = "", include_methods: bool = True) -> dict[str, Any]: ...

    @abstractmethod
    async def param_set(
        self, name: str, params: dict[str, str], descriptions: dict[str, str] | None = None
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def param_list(self, name: str, evaluate: bool = True) -> dict[str, Any]: ...

    @abstractmethod
    async def selection_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        sel_tag: str = "sel1",
        sel_type: str = "Box",
        dim: int = 2,
        properties: dict[str, Any] | None = None,
        entities: list[int] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def variable_set(
        self,
        name: str,
        comp_tag: str = "comp1",
        var_tag: str = "var1",
        variables: dict[str, str] | None = None,
        descriptions: dict[str, str] | None = None,
        dim: int | None = None,
        selection: list[int] | str | None = None,
        global_scope: bool = False,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def function_create(
        self,
        name: str,
        func_tag: str = "an1",
        func_type: str = "Analytic",
        properties: dict[str, Any] | None = None,
        comp_tag: str | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def coupling_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        op_tag: str = "intop1",
        op_type: str = "Integration",
        op_name: str | None = None,
        dim: int = 3,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def component_create(
        self, name: str, comp_tag: str = "comp1", sdim: int = 3, geom_tag: str = "geom1", mesh_tag: str = "mesh1"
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
        preset: str | None = None,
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
    async def multiphysics_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        mp_tag: str = "te1",
        coupling_type: str = "ThermalExpansion",
        sdim: int = 3,
        properties: dict[str, Any] | None = None,
        selection: list[int] | str | None = None,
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
    async def mesh_feature_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        mesh_tag: str = "mesh1",
        feature_tag: str = "bl1",
        feature_type: str = "BndLayer",
        parent_tag: str | None = None,
        dim: int | None = None,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
        bndlayer_props: dict[str, Any] | None = None,
        build: bool = False,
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
    async def solver_configure(
        self,
        name: str,
        study_tag: str = "std1",
        linear_solver: str | None = None,
        coupling_mode: str | None = None,
        dtech: str | None = None,
        maxiter: int | None = None,
        ntolfact: float | None = None,
        rtol: str | float | None = None,
        atolglobal: str | float | None = None,
        tstepsbdf: str | None = None,
        maxorder: int | None = None,
        initial_step: str | float | None = None,
        max_step: str | float | None = None,
        extra_properties: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def study_solve(self, name: str, study_tag: str | None = None) -> dict[str, Any]: ...

    @abstractmethod
    async def model_validate(
        self, name: str, min_mesh_quality: float = 0.05, require_mesh: bool = True, require_study: bool = True
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def study_diagnose(self, name: str, study_tag: str | None = None) -> dict[str, Any]: ...

    @abstractmethod
    async def dataset_create(
        self,
        name: str,
        dataset_tag: str = "cpl1",
        dataset_type: str = "CutPlane",
        source_dataset: str | None = None,
        properties: dict[str, Any] | None = None,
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
    async def results_derived_value(
        self,
        name: str,
        num_type: str = "IntSurface",
        expression: str = "1",
        unit: str | None = None,
        dataset: str | None = None,
        dim: int = 2,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        comp_tag: str = "comp1",
        num_tag: str | None = None,
        properties: dict[str, Any] | None = None,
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
    async def visual_inspect(
        self,
        name: str,
        output_dir: str,
        targets: list[str] | None = None,
        expr: str | None = None,
        views: list[str] | None = None,
        dim: int = 3,
        comp_tag: str = "comp1",
        mesh_tag: str = "mesh1",
        dataset: str | None = None,
        width: int = 800,
        height: int = 600,
        return_images: bool = False,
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
    global_variables: dict[str, dict[str, Any]] = field(default_factory=dict)
    functions: dict[str, dict[str, Any]] = field(default_factory=dict)
    components: dict[str, dict[str, Any]] = field(default_factory=dict)
    studies: dict[str, dict[str, Any]] = field(default_factory=dict)
    solver_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    solutions: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    dataset_defs: dict[str, dict[str, Any]] = field(default_factory=dict)
    numerical: dict[str, dict[str, Any]] = field(default_factory=dict)
    plots: list[str] = field(default_factory=list)
    exports: list[str] = field(default_factory=list)
    problems: list[dict[str, Any]] = field(default_factory=list)


class MockComsolBackend(SimulationBackend):
    """Deterministic in-memory mock backend matching LiveComsolBackend v2.0 schemas."""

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

    def _ensure_comp(self, m: _MockModel, comp_tag: str) -> dict[str, Any]:
        return m.components.setdefault(
            comp_tag,
            {
                "sdim": 3,
                "geometries": {},
                "selections": {},
                "variables": {},
                "functions": {},
                "couplings": {},
                "materials": {},
                "physics": {},
                "multiphysics": {},
                "meshes": {},
            },
        )

    async def session_start(
        self, cores: int | None = None, port: int = 0, multi: bool = True, renderer: str = "sw", version: str | None = None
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
                f"comsol mphclient -port {self._port}" if self._started and self._port and self._multi else None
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
            raise ComsolMCPError(E_MODEL_ALREADY_EXISTS, f"Model '{name}' already exists.")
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
        target = resolve_safe_path(path or m.file_path or f"{name}.mph")
        target.parent.mkdir(parents=True, exist_ok=True)
        fmt = (format or target.suffix.lstrip(".") or "mph").lower()
        if fmt == "java":
            lines = [
                "import com.comsol.model.*;",
                f"public class {target.stem} {{",
                f"  // label: {m.label}",
            ]
            for k in sorted(m.parameters):
                lines.append(f'  model.param().set("{k}", "{m.parameters[k]}");')
            for ct in sorted(m.components):
                comp = m.components[ct]
                for pt in sorted(comp.get("physics", {})):
                    lines.append(f'  model.component("{ct}").physics("{pt}");')
                for mt in sorted(comp.get("multiphysics", {})):
                    lines.append(f'  model.component("{ct}").multiphysics("{mt}");')
            for st in sorted(m.studies):
                lines.append(f'  model.study("{st}");')
            lines.append("}")
            target.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
            "global_variables": m.global_variables,
            "functions": m.functions,
            "components": m.components,
            "studies": m.studies,
            "solver_configs": m.solver_configs,
            "solutions": m.solutions,
            "datasets": m.datasets,
            "dataset_defs": m.dataset_defs,
            "numerical": m.numerical,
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

    async def node_schema(self, name: str, node_path: str = "", include_methods: bool = True) -> dict[str, Any]:
        m = self._get_model(name)
        return {
            "name": name,
            "node_path": node_path or "/",
            "tag": node_path.split("/")[-1] if node_path else m.name,
            "label": m.label if not node_path else node_path.split("/")[-1],
            "type": "Model" if not node_path else "MockFeature",
            "display_string": node_path or m.name,
            "doc_marker": "mock_doc",
            "is_active": True,
            "comments": "",
            "properties": {
                "T0": {"value": "300[K]", "value_type": "String", "allowed_values": None, "entry_keys": None},
                "dtech": {"value": "auto", "value_type": "String", "allowed_values": ["auto", "const", "bcktrack"], "entry_keys": None},
            },
            "children": list(m.components.keys()) + list(m.studies.keys()),
            "methods": ["set", "getString", "getDouble", "properties", "selection"] if include_methods else [],
            "problems": list(m.problems),
        }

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
                    val = float(expr.split("[")[0].strip())
                except Exception:
                    val = None
            items.append({"name": k, "expression": expr, "value_si": val, "description": m.descriptions.get(k, "")})
        return {"name": name, "parameters": items}

    async def selection_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        sel_tag: str = "sel1",
        sel_type: str = "Box",
        dim: int = 2,
        properties: dict[str, Any] | None = None,
        entities: list[int] | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        comp = self._ensure_comp(m, comp_tag)
        ents = list(entities) if entities else [1]
        comp["selections"][sel_tag] = {"type": sel_type, "dim": dim, "properties": dict(properties or {}), "entities": ents}
        return {"name": name, "comp_tag": comp_tag, "sel_tag": sel_tag, "sel_type": sel_type, "dim": dim, "entities": ents, "count": len(ents)}

    async def variable_set(
        self,
        name: str,
        comp_tag: str = "comp1",
        var_tag: str = "var1",
        variables: dict[str, str] | None = None,
        descriptions: dict[str, str] | None = None,
        dim: int | None = None,
        selection: list[int] | str | None = None,
        global_scope: bool = False,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        vars_dict = dict(variables or {})
        entry = {"variables": vars_dict, "descriptions": dict(descriptions or {}), "dim": dim, "selection": selection}
        if global_scope:
            m.global_variables[var_tag] = entry
        else:
            self._ensure_comp(m, comp_tag)["variables"][var_tag] = entry
        return {"name": name, "var_tag": var_tag, "global_scope": global_scope, "updated": list(vars_dict.keys())}

    async def function_create(
        self,
        name: str,
        func_tag: str = "an1",
        func_type: str = "Analytic",
        properties: dict[str, Any] | None = None,
        comp_tag: str | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        entry = {"type": func_type, "properties": dict(properties or {})}
        if comp_tag:
            self._ensure_comp(m, comp_tag)["functions"][func_tag] = entry
        else:
            m.functions[func_tag] = entry
        return {"name": name, "func_tag": func_tag, "func_type": func_type, "comp_tag": comp_tag}

    async def coupling_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        op_tag: str = "intop1",
        op_type: str = "Integration",
        op_name: str | None = None,
        dim: int = 3,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        comp = self._ensure_comp(m, comp_tag)
        comp["couplings"][op_tag] = {
            "type": op_type,
            "op_name": op_name or op_tag,
            "geom_tag": geom_tag,
            "dim": dim,
            "selection": selection or ("box" if box_selection else "all"),
            "properties": dict(properties or {}),
        }
        return {"name": name, "comp_tag": comp_tag, "op_tag": op_tag, "op_type": op_type, "op_name": op_name or op_tag, "selected_entities": [1]}

    async def component_create(
        self, name: str, comp_tag: str = "comp1", sdim: int = 3, geom_tag: str = "geom1", mesh_tag: str = "mesh1"
    ) -> dict[str, Any]:
        m = self._get_model(name)
        comp = self._ensure_comp(m, comp_tag)
        comp["sdim"] = sdim
        comp["geometries"][geom_tag] = {"features": {}, "built": False, "selections": {}}
        comp["meshes"][mesh_tag] = {"hauto": 5, "built": False, "features": {}, "stats": {}}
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
        geom = self._ensure_comp(m, comp_tag)["geometries"].setdefault(geom_tag, {"features": {}, "built": False, "selections": {}})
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
        props = {"input": list(input_tags or []), "input2": list(input2_tags or []), "keep": keep, "intbnd": keep_interior_boundaries}
        return await self.geometry_add(name, comp_tag, geom_tag, feature_tag, op, props)

    async def geometry_build(self, name: str, comp_tag: str = "comp1", geom_tag: str = "geom1") -> dict[str, Any]:
        m = self._get_model(name)
        geom = self._ensure_comp(m, comp_tag)["geometries"][geom_tag]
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
        preset: str | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        preset_label, merged = _merge_material_properties(preset, properties)
        final_label = label or preset_label or mat_tag
        self._ensure_comp(m, comp_tag)["materials"][mat_tag] = {
            "label": final_label,
            "preset": preset,
            "properties": merged,
            "domains": domains if domains is not None else "all",
        }
        return {
            "name": name,
            "comp_tag": comp_tag,
            "mat_tag": mat_tag,
            "label": final_label,
            "preset": preset,
            "properties_applied": list(merged.keys()),
        }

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
        self._ensure_comp(m, comp_tag)["physics"][phys_tag] = {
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
        comp = self._ensure_comp(m, comp_tag)
        phys = comp["physics"][phys_tag]
        sel_tag = None
        if box_selection:
            geom_tag = phys.get("geom_tag", "geom1")
            sel_tag = f"{geom_tag}_box_{feature_tag}"
            comp["geometries"][geom_tag]["selections"][sel_tag] = dict(box_selection)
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

    async def multiphysics_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        mp_tag: str = "te1",
        coupling_type: str = "ThermalExpansion",
        sdim: int = 3,
        properties: dict[str, Any] | None = None,
        selection: list[int] | str | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        self._ensure_comp(m, comp_tag)["multiphysics"][mp_tag] = {
            "coupling_type": coupling_type,
            "geom_tag": geom_tag,
            "sdim": sdim,
            "selection": selection or "all",
            "properties": dict(properties or {}),
        }
        return {"name": name, "comp_tag": comp_tag, "mp_tag": mp_tag, "coupling_type": coupling_type, "sdim": sdim}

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
        comp = self._ensure_comp(m, comp_tag)
        level = max(1, min(9, int(hauto)))
        n_elem = max(80, (10 - level) ** 3 * 20)
        stats = {
            "num_elements": n_elem,
            "num_vertices": max(45, n_elem // 4),
            "min_quality": 0.42,
            "mean_quality": 0.78,
            "volume": 1.6e-4,
        }
        existing_feats = comp["meshes"].get(mesh_tag, {}).get("features", {})
        comp["meshes"][mesh_tag] = {
            "hauto": level,
            "hmax": hmax,
            "hmin": hmin,
            "hgrad": hgrad,
            "method": method,
            "built": True,
            "features": existing_feats,
            "stats": stats,
        }
        return {"name": name, "comp_tag": comp_tag, "mesh_tag": mesh_tag, "built": True, **stats}

    async def mesh_feature_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        mesh_tag: str = "mesh1",
        feature_tag: str = "bl1",
        feature_type: str = "BndLayer",
        parent_tag: str | None = None,
        dim: int | None = None,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
        bndlayer_props: dict[str, Any] | None = None,
        build: bool = False,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        mesh = self._ensure_comp(m, comp_tag)["meshes"].setdefault(mesh_tag, {"hauto": 5, "built": False, "features": {}, "stats": {}})
        mesh.setdefault("features", {})[feature_tag] = {
            "type": feature_type,
            "parent_tag": parent_tag,
            "dim": dim,
            "selection": selection or ("box" if box_selection else None),
            "properties": dict(properties or {}),
            "bndlayer_props": dict(bndlayer_props or {}) if bndlayer_props else None,
        }
        res: dict[str, Any] = {
            "name": name,
            "comp_tag": comp_tag,
            "mesh_tag": mesh_tag,
            "feature_tag": feature_tag,
            "feature_type": feature_type,
            "built": bool(build),
        }
        if build:
            res["mesh_stats"] = await self.mesh_build(name, comp_tag, mesh_tag, hauto=int(mesh.get("hauto", 5)))
        return res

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

    async def solver_configure(
        self,
        name: str,
        study_tag: str = "std1",
        linear_solver: str | None = None,
        coupling_mode: str | None = None,
        dtech: str | None = None,
        maxiter: int | None = None,
        ntolfact: float | None = None,
        rtol: str | float | None = None,
        atolglobal: str | float | None = None,
        tstepsbdf: str | None = None,
        maxorder: int | None = None,
        initial_step: str | float | None = None,
        max_step: str | float | None = None,
        extra_properties: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        warnings: list[str] = []
        ls = linear_solver
        if ls and ls.lower() == "pardiso" and platform.system() == "Darwin" and platform.machine() == "arm64":
            ls = "mumps"
            warnings.append("Auto-mapped 'pardiso' to 'mumps' on macOS ARM64.")
        cfg = {
            "linear_solver": ls,
            "coupling_mode": coupling_mode,
            "dtech": dtech,
            "maxiter": maxiter,
            "ntolfact": ntolfact,
            "rtol": rtol,
            "atolglobal": atolglobal,
            "tstepsbdf": tstepsbdf,
            "maxorder": maxorder,
            "initial_step": initial_step,
            "max_step": max_step,
            "extra_properties": extra_properties,
        }
        m.solver_configs[study_tag] = {k: v for k, v in cfg.items() if v is not None}
        return {"name": name, "study_tag": study_tag, "modified_nodes": [f"sol_{study_tag}/s1"], "config": m.solver_configs[study_tag], "warnings": warnings}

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
        self, name: str, min_mesh_quality: float = 0.05, require_mesh: bool = True, require_study: bool = True
    ) -> dict[str, Any]:
        m = self._get_model(name)
        has_mesh = any(mesh.get("built") for comp in m.components.values() for mesh in comp.get("meshes", {}).values())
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
        recs: list[str] = []
        if not has_physics:
            recs.append("Add at least one physics interface with comsol_physics_add.")
        if require_mesh and not has_mesh:
            recs.append("Build a mesh with comsol_mesh_build.")
        if require_study and not has_study:
            recs.append("Create a study with comsol_study_create.")
        return {
            "name": name,
            "passed": all(checks.values()),
            "min_mesh_quality_threshold": min_mesh_quality,
            "observed_min_mesh_quality": min_q,
            "checks": checks,
            "problems": list(m.problems),
            "recommendations": recs,
        }

    async def study_diagnose(self, name: str, study_tag: str | None = None) -> dict[str, Any]:
        val = await self.model_validate(name)
        m = self._get_model(name)
        issues: list[dict[str, Any]] = []
        actions: list[dict[str, Any]] = []
        if not val["checks"]["has_physics"]:
            issues.append({"severity": "critical", "code": "MISSING_PHYSICS", "message": "No physics interface defined."})
            actions.append({"tool": "comsol_physics_add", "args": {"name": name}})
        if not val["checks"]["has_built_mesh"]:
            issues.append({"severity": "critical", "code": "MISSING_MESH", "message": "Mesh not built."})
            actions.append({"tool": "comsol_mesh_build", "args": {"name": name, "hauto": 6}})
        if not val["checks"]["has_study"]:
            issues.append({"severity": "critical", "code": "MISSING_STUDY", "message": "No study defined."})
            actions.append({"tool": "comsol_study_create", "args": {"name": name, "study_type": "Stationary"}})
        return {
            "name": name,
            "study_tag": study_tag or next(iter(m.studies.keys()), None),
            "healthy": len(issues) == 0,
            "validation": val,
            "solver_configs": m.solver_configs,
            "issues": issues,
            "recommended_actions": actions,
        }

    async def dataset_create(
        self,
        name: str,
        dataset_tag: str = "cpl1",
        dataset_type: str = "CutPlane",
        source_dataset: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        m.dataset_defs[dataset_tag] = {"type": dataset_type, "data": source_dataset, "properties": dict(properties or {})}
        if dataset_tag not in m.datasets:
            m.datasets.append(dataset_tag)
        return {"name": name, "dataset_tag": dataset_tag, "dataset_type": dataset_type, "source_dataset": source_dataset}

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
        m = self._get_model(name)
        # Mild mesh-dependent offset so mock convergence study computes real Richardson order p & GCI
        n_elem = 1000
        for comp in m.components.values():
            for mesh in comp.get("meshes", {}).values():
                if mesh.get("stats", {}).get("num_elements"):
                    n_elem = int(mesh["stats"]["num_elements"])
        offset = 100.0 / max(1, n_elem)
        arr = np.linspace(300.0 + offset, 400.0 + offset, 101, dtype=np.float64)
        csv_info = _write_array_csv(resolve_safe_path(save_csv), arr, header="value") if save_csv else None
        return {"name": name, "expression": expression, "unit": unit, "dataset": dataset, "result": to_jsonable(arr), "csv_saved": csv_info}

    async def results_derived_value(
        self,
        name: str,
        num_type: str = "IntSurface",
        expression: str = "1",
        unit: str | None = None,
        dataset: str | None = None,
        dim: int = 2,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        comp_tag: str = "comp1",
        num_tag: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        m = self._get_model(name)
        tag = num_tag or f"{num_type.lower()}_1"
        val = 640.0 if "ntflux" in str(expression).lower() else 350.0
        m.numerical[tag] = {"type": num_type, "expr": expression, "unit": unit, "value": val}
        return {
            "name": name,
            "num_tag": tag,
            "num_type": num_type,
            "expression": expression,
            "unit": unit,
            "scalar_value": val,
            "values": [[val]],
            "shape": [1, 1],
            "selected_entities": [1],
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
        res: dict[str, Any] = {"name": name, "plot_group": pg_tag, "output_path": str(out), "bytes": len(png), "valid_png": True}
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

    async def visual_inspect(
        self,
        name: str,
        output_dir: str,
        targets: list[str] | None = None,
        expr: str | None = None,
        views: list[str] | None = None,
        dim: int = 3,
        comp_tag: str = "comp1",
        mesh_tag: str = "mesh1",
        dataset: str | None = None,
        width: int = 800,
        height: int = 600,
        return_images: bool = False,
    ) -> dict[str, Any]:
        self._get_model(name)
        out_root = resolve_safe_path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        use_targets = targets or (["mesh", "field"] if expr else ["mesh"])
        use_views = views or ["iso"]
        artifacts: list[dict[str, Any]] = []
        raw_images: list[tuple[str, bytes]] = []
        for t in use_targets:
            for v in use_views:
                p = out_root / f"{name}_{t}_{v}.png"
                rgb = (40, 140, 110) if t == "mesh" else (190, 70, 50)
                png = _make_minimal_png(width=min(width, 320), height=min(height, 240), rgb=rgb)
                p.write_bytes(png)
                artifacts.append({"target": t, "view": v, "path": str(p), "bytes": len(png), "valid_png": True})
                if return_images:
                    raw_images.append((f"{t}_{v}", png))
        res: dict[str, Any] = {"name": name, "output_dir": str(out_root), "count": len(artifacts), "images": artifacts}
        if return_images:
            res["_raw_images"] = raw_images
        return res

    async def api_invoke(self, name: str, steps: list[dict[str, Any]], return_result: bool = True) -> dict[str, Any]:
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
            result = list(m.parameters.keys()) if steps[-1]["method"] == "varnames" else f"mock_ok:{' -> '.join(executed)}"
        return {"name": name, "mode": self.mode, "chain": executed, "result": to_jsonable(result)}


# ---------------------------------------------------------------------------
# Live COMSOL 6.x backend (MPh 1.4.0 + single-thread JPype worker)
# ---------------------------------------------------------------------------


class LiveComsolBackend(SimulationBackend):
    """Real COMSOL Multiphysics 6.x backend via MPh 1.4.0 on a dedicated JVM thread."""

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
                    hint="Use the project .venv or run with --backend mock.",
                ) from exc
            self._mph = mph
            self._jpype = jpype
        return self._mph, self._jpype

    def _sync_start(self, cores: int | None, port: int, multi: bool, renderer: str, version: str | None) -> dict[str, Any]:
        if self._client is not None:
            return self._sync_status()
        mph, _ = self._import_deps()
        if not mph.discovery.find_backends():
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
            self._sync_start(self._default_cores, 0, self._default_multi, self._renderer, None)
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
                f"{comsol_bin} mphclient -port {self._port}" if connected and self._port and self._multi else None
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

    def _resolve_java_node(self, model: Any, node_path: str) -> Any:
        """Resolve a model node by locale-independent Java tag path first, falling back to mph label path."""
        jm = model.java
        clean = (node_path or "").strip().strip("/")
        if not clean:
            return jm
        parts = [p for p in clean.split("/") if p]

        def _try_tag_path() -> Any | None:
            head = parts[0]
            if head in [str(t) for t in jm.component().tags()]:
                comp = jm.component(head)
                if len(parts) == 1:
                    return comp
                sec = parts[1]
                if sec == "physics" and len(parts) >= 3:
                    obj = comp.physics(parts[2])
                    return obj.feature(parts[3]) if len(parts) >= 4 else obj
                if sec == "geom" and len(parts) >= 3:
                    obj = comp.geom(parts[2])
                    return obj.feature(parts[3]) if len(parts) >= 4 else obj
                if sec == "mesh" and len(parts) >= 3:
                    obj = comp.mesh(parts[2])
                    if len(parts) == 3:
                        return obj
                    feat = obj.feature(parts[3])
                    return feat.feature(parts[4]) if len(parts) >= 5 else feat
                if sec == "material" and len(parts) >= 3:
                    return comp.material(parts[2])
                if sec == "selection" and len(parts) >= 3:
                    return comp.selection(parts[2])
                if sec == "variable" and len(parts) >= 3:
                    return comp.variable(parts[2])
                if sec == "cpl" and len(parts) >= 3:
                    return comp.cpl(parts[2])
                if sec == "multiphysics" and len(parts) >= 3:
                    return comp.multiphysics(parts[2])
                if sec == "func" and len(parts) >= 3:
                    return comp.func(parts[2])
            if head == "study" and len(parts) >= 2:
                obj = jm.study(parts[1])
                return obj.feature(parts[2]) if len(parts) >= 3 else obj
            if head == "sol" and len(parts) >= 2:
                obj = jm.sol(parts[1])
                cur = obj
                for seg in parts[2:]:
                    cur = cur.feature(seg)
                return cur
            if head == "result" and len(parts) >= 2:
                if parts[1] == "numerical" and len(parts) >= 3:
                    return jm.result().numerical(parts[2])
                if parts[1] == "dataset" and len(parts) >= 3:
                    return jm.result().dataset(parts[2])
                if parts[1] == "export" and len(parts) >= 3:
                    return jm.result().export(parts[2])
                obj = jm.result(parts[1])
                return obj.feature(parts[2]) if len(parts) >= 3 else obj
            if head == "func" and len(parts) >= 2:
                return jm.func(parts[1])
            if head == "param":
                return jm.param()
            return None

        try:
            tag_hit = _try_tag_path()
            if tag_hit is not None:
                return tag_hit
        except Exception:
            pass

        node = model / clean
        if node.exists():
            return node.java
        raise ComsolMCPError(
            E_NODE_NOT_FOUND,
            f"Node '{node_path}' not found in model '{model.name()}'.",
            hint="Use a tag path (e.g. 'comp1/physics/ht/temp_cold', 'comp1/geom/geom1/blk1', 'study/std1') or label path from comsol_model_tree.",
        )

    def _create_box_selection(
        self, comp: Any, geom_tag: str, tag_hint: str, dim: int, box_selection: dict[str, Any], jpype_mod: Any
    ) -> tuple[str, list[int]]:
        geom = comp.geom(geom_tag)
        raw_sel_tag = f"box_{tag_hint}"
        existing_sels = {str(t) for t in geom.selection().tags()}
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
        named = f"{geom_tag}_{raw_sel_tag}"
        ents: list[int] = []
        try:
            ents = [int(x) for x in list(sel_feat.selection().entities(sel_dim))]
        except Exception:
            try:
                ents = [int(x) for x in list(geom.selection(named).entities(sel_dim))]
            except Exception:
                ents = []
        return named, ents

    def _bind_selection(
        self,
        comp: Any,
        geom_tag: str,
        target_sel: Any,
        tag_hint: str,
        dim: int,
        selection: list[int] | str | None,
        box_selection: dict[str, Any] | None,
        jpype_mod: Any,
        set_geom_first: bool = False,
    ) -> tuple[str | None, list[int]]:
        if box_selection:
            named, ents = self._create_box_selection(comp, geom_tag, tag_hint, dim, box_selection, jpype_mod)
            target_sel.named(named)
            try:
                ents = [int(x) for x in list(target_sel.entities(int(dim)))]
            except Exception:
                pass
            return named, ents
        if selection == "all":
            if set_geom_first:
                try:
                    target_sel.geom(geom_tag, int(dim))
                except Exception:
                    pass
            target_sel.all()
            return "all", []
        if isinstance(selection, str) and selection:
            target_sel.named(selection)
            try:
                ents = [int(x) for x in list(target_sel.entities(int(dim)))]
            except Exception:
                ents = []
            return selection, ents
        if isinstance(selection, list) and selection:
            if set_geom_first:
                try:
                    target_sel.geom(geom_tag, int(dim))
                except Exception:
                    pass
            target_sel.set(_coerce_list_to_jarray(selection, jpype_mod, "int"))
            return None, [int(x) for x in selection]
        return None, []

    def _normalize_arm64_solvers(self, model: Any, study_tag: str | None) -> list[str]:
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

            def _walk(feature_list: Any, prefix: str) -> None:
                for tag in [str(t) for t in feature_list.tags()]:
                    feat = feature_list.get(tag)
                    cur_path = f"{prefix}/{tag}"
                    try:
                        if str(feat.getType()) == "Direct" and str(feat.getString("linsolver")).lower() == "pardiso":
                            feat.set("linsolver", "mumps")
                            switched.append(cur_path)
                    except Exception:
                        pass
                    try:
                        sub = feat.feature()
                        if sub is not None and len(list(sub.tags())) > 0:
                            _walk(sub, cur_path)
                    except Exception:
                        pass

            for sol_tag in [str(t) for t in jm.sol().tags()]:
                _walk(jm.sol(sol_tag).feature(), sol_tag)
        except Exception:
            pass
        return switched

    def _export_plot_group_png(self, jm: Any, pg_tag: str, exp_tag: str, out: Path, width: int, height: int, jpype_mod: Any) -> bytes:
        existing_exps = [str(t) for t in jm.result().export().tags()]
        if exp_tag in existing_exps:
            jm.result().export().remove(exp_tag)
        exp = None
        last_err: Exception | None = None
        for exp_type in ("Image", "Image3D", "Image2D"):
            try:
                exp = jm.result().export().create(exp_tag, exp_type)
                break
            except Exception as exc:
                last_err = exc
        if exp is None:
            raise RuntimeError(f"Could not create Image export node: {last_err}")
        exp.set("sourceobject", pg_tag)
        exp.set("imagetype", "png")
        exp.set("pngfilename", str(out))
        for k, v in (("size", "manual"), ("unit", "px"), ("resolution", "96")):
            try:
                exp.set(k, v)
            except Exception:
                pass
        _java_set_property(exp, "width", int(width), jpype_mod)
        _java_set_property(exp, "height", int(height), jpype_mod)
        exp.run()
        if not out.exists() or out.stat().st_size == 0:
            raise RuntimeError(f"Image export did not produce a non-empty file: {out}")
        raw = out.read_bytes()
        if not raw.startswith(_PNG_SIGNATURE):
            raise RuntimeError(f"Exported file lacks PNG signature: {out}")
        return raw

    # --- Public async methods ---

    async def session_start(
        self, cores: int | None = None, port: int = 0, multi: bool = True, renderer: str = "sw", version: str | None = None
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
                raise ComsolMCPError(E_MODEL_ALREADY_EXISTS, f"Model '{name}' already exists.")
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
            return {"name": name, "path": str(target), "format": ext, "bytes": target.stat().st_size}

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
                raise ComsolMCPError(E_NODE_NOT_FOUND, f"Node '{node_path}' does not exist in model '{name}'.")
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

    async def node_schema(self, name: str, node_path: str = "", include_methods: bool = True) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            jnode = self._resolve_java_node(model, node_path)
            props: dict[str, dict[str, Any]] = {}
            if hasattr(jnode, "properties"):
                try:
                    for raw_key in list(jnode.properties()):
                        key = str(raw_key)
                        val = _java_get_property_value(jnode, key)
                        vtype = None
                        allowed = None
                        entry_keys = None
                        try:
                            if hasattr(jnode, "getValueType"):
                                vtype = str(jnode.getValueType(key))
                        except Exception:
                            pass
                        try:
                            if hasattr(jnode, "getAllowedPropertyValues"):
                                raw_av = jnode.getAllowedPropertyValues(key)
                                if raw_av is not None:
                                    allowed = [str(x) for x in list(raw_av)][:64]
                        except Exception:
                            pass
                        try:
                            if hasattr(jnode, "getEntryKeys"):
                                raw_ek = jnode.getEntryKeys(key)
                                if raw_ek is not None:
                                    entry_keys = [str(x) for x in list(raw_ek)][:32]
                        except Exception:
                            pass
                        props[key] = {
                            "value": val,
                            "value_type": vtype,
                            "allowed_values": allowed,
                            "entry_keys": entry_keys,
                        }
                except Exception:
                    pass

            children: list[str] = []
            try:
                if hasattr(jnode, "feature"):
                    children = [str(t) for t in jnode.feature().tags()]
            except Exception:
                pass

            methods: list[str] = []
            if include_methods:
                methods = sorted(
                    m for m in dir(jnode) if not m.startswith("_") and m not in BLOCKED_API_METHODS
                )[:120]

            return {
                "name": name,
                "node_path": node_path or "/",
                "java_class": str(jnode.getClass().getName()) if hasattr(jnode, "getClass") else type(jnode).__name__,
                "tag": str(jnode.tag()) if hasattr(jnode, "tag") else None,
                "label": str(jnode.label()) if hasattr(jnode, "label") else None,
                "type": str(jnode.getType()) if hasattr(jnode, "getType") else None,
                "display_string": str(jnode.getDisplayString()) if hasattr(jnode, "getDisplayString") else None,
                "doc_marker": str(jnode.docMarker()) if hasattr(jnode, "docMarker") else None,
                "is_active": bool(jnode.isActive()) if hasattr(jnode, "isActive") else True,
                "comments": str(jnode.comments()) if hasattr(jnode, "comments") else "",
                "properties_count": len(props),
                "properties": props,
                "children_tags": children,
                "methods": methods,
            }

        return await self._worker.run(_op)

    async def param_set(self, name: str, params: dict[str, str], descriptions: dict[str, str] | None = None) -> dict[str, Any]:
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
            return {
                "name": name,
                "parameters": [
                    {
                        "name": k,
                        "expression": v,
                        "value_si": to_jsonable(eval_map.get(k)) if evaluate else None,
                        "description": descs.get(k, ""),
                    }
                    for k, v in raw_params.items()
                ],
            }

        return await self._worker.run(_op)

    async def selection_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        sel_tag: str = "sel1",
        sel_type: str = "Box",
        dim: int = 2,
        properties: dict[str, Any] | None = None,
        entities: list[int] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            comp = model.java.component(comp_tag)
            geom_tags = [str(t) for t in comp.geom().tags()]
            geom_tag = geom_tags[0] if geom_tags else "geom1"
            existing = {str(t) for t in comp.selection().tags()}
            sel = comp.selection(sel_tag) if sel_tag in existing else comp.selection().create(sel_tag, sel_type)
            props = dict(properties or {})
            if sel_type == "Explicit":
                sel.geom(geom_tag, int(dim))
                if entities:
                    sel.set(_coerce_list_to_jarray(entities, jpype_mod, "int"))
            else:
                if sel_type in ("Box", "Ball", "Cylinder", "Disk") and "entitydim" not in props:
                    props["entitydim"] = int(dim)
                for k, v in props.items():
                    _java_set_property(sel, k, v, jpype_mod)
            ents: list[int] = []
            try:
                ents = [int(x) for x in list(sel.entities(int(dim)))]
            except Exception:
                try:
                    ents = [int(x) for x in list(sel.entities())]
                except Exception:
                    ents = []
            return {
                "name": name,
                "comp_tag": comp_tag,
                "sel_tag": sel_tag,
                "sel_type": sel_type,
                "dim": int(dim),
                "entities": ents,
                "count": len(ents),
            }

        return await self._worker.run(_op)

    async def variable_set(
        self,
        name: str,
        comp_tag: str = "comp1",
        var_tag: str = "var1",
        variables: dict[str, str] | None = None,
        descriptions: dict[str, str] | None = None,
        dim: int | None = None,
        selection: list[int] | str | None = None,
        global_scope: bool = False,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            container = model.java.variable() if global_scope else model.java.component(comp_tag).variable()
            existing = {str(t) for t in container.tags()}
            vnode = container.get(var_tag) if var_tag in existing else container.create(var_tag)
            if not global_scope and selection is not None:
                comp = model.java.component(comp_tag)
                geom_tags = [str(t) for t in comp.geom().tags()]
                geom_tag = geom_tags[0] if geom_tags else "geom1"
                self._bind_selection(
                    comp, geom_tag, vnode.selection(), var_tag, int(dim or 3), selection, None, jpype_mod, set_geom_first=True
                )
            updated: list[str] = []
            for k, expr in (variables or {}).items():
                vnode.set(str(k), str(expr))
                if descriptions and k in descriptions:
                    vnode.descr(str(k), str(descriptions[k]))
                updated.append(str(k))
            return {"name": name, "var_tag": var_tag, "global_scope": global_scope, "updated": updated}

        return await self._worker.run(_op)

    async def function_create(
        self,
        name: str,
        func_tag: str = "an1",
        func_type: str = "Analytic",
        properties: dict[str, Any] | None = None,
        comp_tag: str | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            container = model.java.component(comp_tag).func() if comp_tag else model.java.func()
            existing = {str(t) for t in container.tags()}
            fn = container.get(func_tag) if func_tag in existing else container.create(func_tag, func_type)
            for k, v in (properties or {}).items():
                _java_set_property(fn, k, v, jpype_mod)
            return {
                "name": name,
                "func_tag": func_tag,
                "func_type": func_type,
                "comp_tag": comp_tag,
                "properties_applied": list((properties or {}).keys()),
            }

        return await self._worker.run(_op)

    async def coupling_create(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        op_tag: str = "intop1",
        op_type: str = "Integration",
        op_name: str | None = None,
        dim: int = 3,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            comp = model.java.component(comp_tag)
            existing = {str(t) for t in comp.cpl().tags()}
            cpl = comp.cpl(op_tag) if op_tag in existing else comp.cpl().create(op_tag, op_type, geom_tag)
            if op_name:
                _java_set_property(cpl, "opname", op_name, jpype_mod)
            for k, v in (properties or {}).items():
                _java_set_property(cpl, k, v, jpype_mod)
            sel_name, ents = self._bind_selection(
                comp, geom_tag, cpl.selection(), op_tag, int(dim), selection, box_selection, jpype_mod, set_geom_first=True
            )
            actual_op = str(cpl.getString("opname")) if hasattr(cpl, "getString") else (op_name or op_tag)
            return {
                "name": name,
                "comp_tag": comp_tag,
                "op_tag": op_tag,
                "op_type": op_type,
                "op_name": actual_op,
                "selection_tag": sel_name,
                "selected_entities": ents,
            }

        return await self._worker.run(_op)

    async def component_create(
        self, name: str, comp_tag: str = "comp1", sdim: int = 3, geom_tag: str = "geom1", mesh_tag: str = "mesh1"
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            model = self._get_model(name)
            comp = model.java.component().create(comp_tag, True)
            if geom_tag:
                comp.geom().create(geom_tag, int(sdim))
            if mesh_tag:
                comp.mesh().create(mesh_tag)
            return {"name": name, "comp_tag": comp_tag, "sdim": int(sdim), "geom_tag": geom_tag, "mesh_tag": mesh_tag}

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
            feat = model.java.component(comp_tag).geom(geom_tag).create(feature_tag, feature_type)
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
            feat = model.java.component(comp_tag).geom(geom_tag).create(feature_tag, op)
            if input_tags:
                feat.selection("input").set(_coerce_list_to_jarray(list(input_tags), jpype_mod, "string"))
            if input2_tags and op in ("Difference", "Compose"):
                feat.selection("input2").set(_coerce_list_to_jarray(list(input2_tags), jpype_mod, "string"))
            _java_set_property(feat, "keep", bool(keep), jpype_mod)
            try:
                _java_set_property(feat, "intbnd", bool(keep_interior_boundaries), jpype_mod)
            except Exception:
                pass
            return {"name": name, "comp_tag": comp_tag, "geom_tag": geom_tag, "feature_tag": feature_tag, "op": op}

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
        preset: str | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            preset_label, merged = _merge_material_properties(preset, properties)
            final_label = label or preset_label or mat_tag
            model = self._get_model(name)
            comp = model.java.component(comp_tag)
            mat = comp.material().create(mat_tag, "Common")
            mat.label(final_label)
            if domains is None:
                mat.selection().all()
            else:
                mat.selection().set(_coerce_list_to_jarray(list(domains), jpype_mod, "int"))
            pg = mat.propertyGroup("def")
            for k, v in merged.items():
                _java_set_property(pg, k, v, jpype_mod)
            return {
                "name": name,
                "comp_tag": comp_tag,
                "mat_tag": mat_tag,
                "label": final_label,
                "preset": preset,
                "properties_applied": list(merged.keys()),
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
            phys = model.java.component(comp_tag).physics().create(phys_tag, interface, geom_tag)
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
            geom_tags = [str(t) for t in comp.geom().tags()]
            geom_tag = geom_tags[0] if geom_tags else "geom1"
            feat = phys.create(feature_tag, feature_type, int(dim))
            sel_name, ents = self._bind_selection(
                comp, geom_tag, feat.selection(), feature_tag, int(dim), selection, box_selection, jpype_mod
            )
            for k, v in (properties or {}).items():
                _java_set_property(feat, k, v, jpype_mod)
            return {
                "name": name,
                "comp_tag": comp_tag,
                "phys_tag": phys_tag,
                "feature_tag": feature_tag,
                "feature_type": feature_type,
                "dim": int(dim),
                "selection_tag": sel_name,
                "selected_entities": ents,
                "properties_applied": list((properties or {}).keys()),
            }

        return await self._worker.run(_op)

    async def multiphysics_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        geom_tag: str = "geom1",
        mp_tag: str = "te1",
        coupling_type: str = "ThermalExpansion",
        sdim: int = 3,
        properties: dict[str, Any] | None = None,
        selection: list[int] | str | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            comp = model.java.component(comp_tag)
            mp = comp.multiphysics().create(mp_tag, coupling_type, geom_tag, int(sdim))
            if selection == "all":
                mp.selection().all()
            elif isinstance(selection, str) and selection:
                mp.selection().named(selection)
            elif isinstance(selection, list) and selection:
                mp.selection().set(_coerce_list_to_jarray(selection, jpype_mod, "int"))
            for k, v in (properties or {}).items():
                _java_set_property(mp, k, v, jpype_mod)
            return {
                "name": name,
                "comp_tag": comp_tag,
                "geom_tag": geom_tag,
                "mp_tag": mp_tag,
                "coupling_type": coupling_type,
                "sdim": int(sdim),
                "properties_applied": list((properties or {}).keys()),
            }

        return await self._worker.run(_op)

    def _collect_mesh_stats(self, mesh: Any, comp_tag: str, mesh_tag: str, name: str) -> dict[str, Any]:
        stat = mesh.stat()
        return {
            "name": name,
            "comp_tag": comp_tag,
            "mesh_tag": mesh_tag,
            "built": True,
            "num_elements": _safe_int_attr(stat, "getNumElem") or _safe_int_attr(mesh, "getNumElem"),
            "num_vertices": _safe_int_attr(stat, "getNumVertex") or _safe_int_attr(mesh, "getNumVertex"),
            "min_quality": _safe_float_attr(stat, "getMinQuality"),
            "mean_quality": _safe_float_attr(stat, "getMeanQuality"),
            "volume": _safe_float_attr(stat, "getVolume"),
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
                _java_set_property(size_node, "custom", False, jpype_mod)
                _java_set_property(size_node, "hauto", max(1, min(9, int(hauto))), jpype_mod)

            if method != "existing":
                has_generator = any(
                    mesh.feature(t).getType() in ("FreeTet", "FreeTri", "Edge", "Mapped", "Swept", "FreeQuad")
                    for t in existing_feats
                    if t != "size"
                )
                if not has_generator:
                    geom_tags = list(comp.geom().tags())
                    sdim = int(comp.geom(str(geom_tags[0])).getSDim()) if geom_tags else 3
                    gen_type = {3: "FreeTet", 2: "FreeTri", 1: "Edge"}.get(sdim, "FreeTet")
                    gen_tag = {3: "ftet1", 2: "ftri1", 1: "edg1"}.get(sdim, "ftet1")
                    mesh.create(gen_tag, gen_type)

            mesh.run()
            return self._collect_mesh_stats(mesh, comp_tag, mesh_tag, name)

        return await self._worker.run(_op)

    async def mesh_feature_add(
        self,
        name: str,
        comp_tag: str = "comp1",
        mesh_tag: str = "mesh1",
        feature_tag: str = "bl1",
        feature_type: str = "BndLayer",
        parent_tag: str | None = None,
        dim: int | None = None,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
        bndlayer_props: dict[str, Any] | None = None,
        build: bool = False,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            comp = model.java.component(comp_tag)
            mesh = comp.mesh(mesh_tag)
            geom_tags = [str(t) for t in comp.geom().tags()]
            geom_tag = geom_tags[0] if geom_tags else "geom1"
            sdim = int(comp.geom(geom_tag).getSDim()) if geom_tags else 3
            eff_dim = int(dim) if dim is not None else max(1, sdim - 1)
            owner = mesh.feature(parent_tag) if parent_tag else mesh
            feat = owner.create(feature_tag, feature_type)
            if selection is not None or box_selection is not None:
                self._bind_selection(
                    comp, geom_tag, feat.selection(), feature_tag, eff_dim, selection, box_selection, jpype_mod, set_geom_first=True
                )
            for k, v in (properties or {}).items():
                _java_set_property(feat, k, v, jpype_mod)
            if feature_type == "BndLayer" and bndlayer_props:
                bp = dict(bndlayer_props)
                bp_sel = bp.pop("selection", None)
                bp_box = bp.pop("box_selection", None)
                blp = feat.create("blp1", "BndLayerProp")
                if bp_sel is not None or bp_box is not None:
                    self._bind_selection(
                        comp, geom_tag, blp.selection(), f"{feature_tag}_blp1", max(1, sdim - 1), bp_sel, bp_box, jpype_mod, set_geom_first=True
                    )
                for k, v in bp.items():
                    _java_set_property(blp, k, v, jpype_mod)
            res: dict[str, Any] = {
                "name": name,
                "comp_tag": comp_tag,
                "mesh_tag": mesh_tag,
                "feature_tag": feature_tag,
                "feature_type": feature_type,
                "built": bool(build),
            }
            if build:
                mesh.run()
                res["mesh_stats"] = self._collect_mesh_stats(mesh, comp_tag, mesh_tag, name)
            return res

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

    async def solver_configure(
        self,
        name: str,
        study_tag: str = "std1",
        linear_solver: str | None = None,
        coupling_mode: str | None = None,
        dtech: str | None = None,
        maxiter: int | None = None,
        ntolfact: float | None = None,
        rtol: str | float | None = None,
        atolglobal: str | float | None = None,
        tstepsbdf: str | None = None,
        maxorder: int | None = None,
        initial_step: str | float | None = None,
        max_step: str | float | None = None,
        extra_properties: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            jm = model.java
            warnings: list[str] = []
            ls = linear_solver
            if ls and ls.lower() == "pardiso" and platform.system() == "Darwin" and platform.machine() == "arm64":
                ls = "mumps"
                warnings.append("Auto-mapped 'pardiso' to 'mumps' on macOS ARM64.")

            if len(list(jm.sol().tags())) == 0:
                jm.study(study_tag).createAutoSequences("all")

            modified: list[str] = []

            def _walk(feature_list: Any, prefix: str) -> None:
                for tag in [str(t) for t in feature_list.tags()]:
                    feat = feature_list.get(tag)
                    ftype = str(feat.getType()) if hasattr(feat, "getType") else ""
                    cur_path = f"{prefix}/{tag}"
                    changed = False
                    if ftype == "Direct" and ls:
                        _java_set_property(feat, "linsolver", ls, jpype_mod)
                        changed = True
                    if ftype in ("FullyCoupled", "Segregated"):
                        for k, v in (
                            ("dtech", dtech),
                            ("maxiter", int(maxiter) if maxiter is not None else None),
                            ("ntolfact", float(ntolfact) if ntolfact is not None else None),
                            ("rtol", str(rtol) if rtol is not None else None),
                        ):
                            if v is not None and (not hasattr(feat, "hasProperty") or feat.hasProperty(k)):
                                _java_set_property(feat, k, v, jpype_mod)
                                changed = True
                    if ftype in ("Stationary", "Time"):
                        if rtol is not None:
                            for rkey in ("rtol", "stol"):
                                if hasattr(feat, "hasProperty") and feat.hasProperty(rkey):
                                    _java_set_property(feat, rkey, str(rtol), jpype_mod)
                                    changed = True
                                    break
                    if ftype == "Time":
                        for k, v in (
                            ("atolglobal", atolglobal),
                            ("tstepsbdf", tstepsbdf),
                            ("maxorder", maxorder),
                            ("initialstepbdf", initial_step),
                            ("maxstepbdf", max_step),
                        ):
                            if v is not None and (not hasattr(feat, "hasProperty") or feat.hasProperty(k)):
                                _java_set_property(feat, k, v, jpype_mod)
                                changed = True
                    if extra_properties:
                        for match_key in (ftype, tag):
                            if match_key in extra_properties:
                                for pk, pv in extra_properties[match_key].items():
                                    _java_set_property(feat, pk, pv, jpype_mod)
                                    changed = True
                    if changed:
                        modified.append(f"{cur_path} ({ftype})")
                    try:
                        sub = feat.feature()
                        if sub is not None and len(list(sub.tags())) > 0:
                            _walk(sub, cur_path)
                    except Exception:
                        pass

            for sol_tag in [str(t) for t in jm.sol().tags()]:
                _walk(jm.sol(sol_tag).feature(), sol_tag)
            if coupling_mode:
                warnings.append(f"coupling_mode='{coupling_mode}' noted; use comsol_api_invoke to replace solver subfeature type when switching FullyCoupled<->Segregated.")
            return {"name": name, "study_tag": study_tag, "modified_nodes": modified, "warnings": warnings}

        return await self._worker.run(_op)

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
                    hint="Call comsol_study_diagnose and inspect boundary conditions, materials, and mesh quality.",
                ) from exc
            wall = time.monotonic() - t0
            res: dict[str, Any] = {
                "name": name,
                "study_tag": study_tag or (model.studies()[0] if model.studies() else None),
                "solved": True,
                "wall_seconds": round(wall, 3),
                "solutions": model.solutions(),
                "datasets": model.datasets(),
                "problems": self._serialize_problems(model),
            }
            if switched:
                res["arm64_solver_auto_switched_to_mumps"] = switched
            return res

        return await self._worker.run(_op)

    async def model_validate(
        self, name: str, min_mesh_quality: float = 0.05, require_mesh: bool = True, require_study: bool = True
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
                "mesh_quality_ok": (True if not require_mesh else (min_q is not None and min_q >= min_mesh_quality)),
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

    async def study_diagnose(self, name: str, study_tag: str | None = None) -> dict[str, Any]:
        val = await self.model_validate(name)
        issues: list[dict[str, Any]] = []
        actions: list[dict[str, Any]] = []
        for prob in val.get("problems", []):
            msg = str(prob.get("message", prob))
            issues.append({"severity": "warning", "code": "MODEL_PROBLEM", "message": msg})
            if "pardiso" in msg.lower():
                actions.append({"tool": "comsol_solver_configure", "args": {"name": name, "study_tag": study_tag or "std1", "linear_solver": "mumps"}})
        if not val["checks"]["mesh_quality_ok"]:
            issues.append({"severity": "high", "code": "LOW_MESH_QUALITY", "message": f"min_quality={val['observed_min_mesh_quality']}"})
            actions.append({"tool": "comsol_mesh_build", "args": {"name": name, "hauto": 4}})
        if not val["checks"]["has_physics"]:
            issues.append({"severity": "critical", "code": "MISSING_PHYSICS", "message": "No physics interface defined."})
            actions.append({"tool": "comsol_physics_add", "args": {"name": name}})
        if not val["checks"]["has_study"]:
            issues.append({"severity": "critical", "code": "MISSING_STUDY", "message": "No study defined."})
            actions.append({"tool": "comsol_study_create", "args": {"name": name}})
        return {
            "name": name,
            "study_tag": study_tag,
            "healthy": len(issues) == 0,
            "validation": val,
            "issues": issues,
            "recommended_actions": actions,
        }

    async def dataset_create(
        self,
        name: str,
        dataset_tag: str = "cpl1",
        dataset_type: str = "CutPlane",
        source_dataset: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            ds_cont = model.java.result().dataset()
            existing = {str(t) for t in ds_cont.tags()}
            ds = ds_cont.get(dataset_tag) if dataset_tag in existing else ds_cont.create(dataset_tag, dataset_type)
            if source_dataset:
                ds.set("data", source_dataset)
            elif not existing:
                pass
            for k, v in (properties or {}).items():
                _java_set_property(ds, k, v, jpype_mod)
            return {
                "name": name,
                "dataset_tag": dataset_tag,
                "dataset_type": dataset_type,
                "source_dataset": source_dataset,
                "properties_applied": list((properties or {}).keys()),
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
                res = model.evaluate(expression, unit=unit, dataset=dataset, inner=inner, outer=outer)
            except Exception as exc:
                raise ComsolMCPError(
                    E_EVAL_FAILED,
                    f"Evaluation failed for expression {expression!r}: {exc}",
                    hint="Verify the model has been solved and the expression variable exists.",
                ) from exc
            csv_info = None
            if save_csv:
                out_path = resolve_safe_path(save_csv)
                if isinstance(res, list):
                    csv_info = _write_array_csv(out_path, np.column_stack([np.asarray(x).ravel() for x in res]), header="expr")
                else:
                    csv_info = _write_array_csv(out_path, np.asarray(res), header=str(expression))
            return {"name": name, "expression": expression, "unit": unit, "dataset": dataset, "result": to_jsonable(res), "csv_saved": csv_info}

        return await self._worker.run(_op)

    async def results_derived_value(
        self,
        name: str,
        num_type: str = "IntSurface",
        expression: str = "1",
        unit: str | None = None,
        dataset: str | None = None,
        dim: int = 2,
        selection: list[int] | str | None = None,
        box_selection: dict[str, Any] | None = None,
        comp_tag: str = "comp1",
        num_tag: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            jm = model.java
            tag = num_tag or f"{num_type.lower()}_mcp"
            num_cont = jm.result().numerical()
            if tag in {str(t) for t in num_cont.tags()}:
                num_cont.remove(tag)
            num = num_cont.create(tag, num_type)
            if dataset:
                num.set("data", dataset)
            else:
                ds_tags = [str(t) for t in jm.result().dataset().tags()]
                if ds_tags:
                    num.set("data", ds_tags[0])
            try:
                num.set("expr", _coerce_list_to_jarray([str(expression)], jpype_mod, "string"))
            except Exception:
                num.set("expr", str(expression))
            if unit:
                try:
                    num.set("unit", _coerce_list_to_jarray([str(unit)], jpype_mod, "string"))
                except Exception:
                    num.set("unit", str(unit))
            for k, v in (properties or {}).items():
                _java_set_property(num, k, v, jpype_mod)
            ents: list[int] = []
            if num_type not in ("EvalGlobal",):
                comp = jm.component(comp_tag)
                geom_tags = [str(t) for t in comp.geom().tags()]
                geom_tag = geom_tags[0] if geom_tags else "geom1"
                _, ents = self._bind_selection(
                    comp, geom_tag, num.selection(), tag, int(dim), selection, box_selection, jpype_mod, set_geom_first=True
                )
            try:
                raw = num.getReal()
            except Exception:
                raw = num.computeResult()
            arr = np.asarray(raw, dtype=np.float64)
            scalar = float(arr.ravel()[0]) if arr.size == 1 and math.isfinite(float(arr.ravel()[0])) else (float(arr.ravel()[-1]) if arr.size > 0 and math.isfinite(float(arr.ravel()[-1])) else None)
            return {
                "name": name,
                "num_tag": tag,
                "num_type": num_type,
                "expression": expression,
                "unit": unit,
                "scalar_value": scalar,
                "values": to_jsonable(arr),
                "shape": [int(d) for d in arr.shape],
                "selected_entities": ents,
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
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            jm = model.java
            out = resolve_safe_path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            pg_tag = plot_group or "pg_mcp"
            try:
                if pg_tag not in [str(t) for t in jm.result().tags()]:
                    pg_type = {3: "PlotGroup3D", 2: "PlotGroup2D", 1: "PlotGroup1D"}.get(int(dim), "PlotGroup3D")
                    pg = jm.result().create(pg_tag, pg_type)
                    if dataset:
                        pg.set("data", dataset)
                    if expr:
                        sub = pg.create("surf1", "LineGraph" if int(dim) == 1 else "Surface")
                        sub.set("expr", str(expr))
                else:
                    pg = jm.result(pg_tag)
                pg.run()
                raw_bytes = self._export_plot_group_png(jm, pg_tag, "img_mcp", out, width, height, jpype_mod)
            except Exception as exc:
                raise ComsolMCPError(E_EXPORT_FAILED, f"Plot image export failed: {exc}") from exc
            res: dict[str, Any] = {"name": name, "plot_group": pg_tag, "output_path": str(out), "bytes": len(raw_bytes), "valid_png": True}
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
                    return {"name": name, "export_tag": export_tag, "output_path": str(actual_out), "bytes": actual_out.stat().st_size if actual_out.exists() else 0}
                if not expr or not out:
                    raise ComsolMCPError(E_INVALID_ARGUMENT, "Provide either an existing export_tag or both expr and output_path.")
                tag = export_tag or "data_mcp"
                if tag in [str(t) for t in jm.result().export().tags()]:
                    jm.result().export().remove(tag)
                exp = jm.result().export().create(tag, "Data")
                if dataset:
                    exp.set("data", dataset)
                exp.set("expr", _coerce_list_to_jarray([expr], jpype_mod, "string"))
                exp.set("filename", str(out))
                exp.run()
                return {"name": name, "export_tag": tag, "output_path": str(out), "bytes": out.stat().st_size if out.exists() else 0}
            except ComsolMCPError:
                raise
            except Exception as exc:
                raise ComsolMCPError(E_EXPORT_FAILED, f"Data export failed: {exc}") from exc

        return await self._worker.run(_op)

    async def visual_inspect(
        self,
        name: str,
        output_dir: str,
        targets: list[str] | None = None,
        expr: str | None = None,
        views: list[str] | None = None,
        dim: int = 3,
        comp_tag: str = "comp1",
        mesh_tag: str = "mesh1",
        dataset: str | None = None,
        width: int = 800,
        height: int = 600,
        return_images: bool = False,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            jm = model.java
            out_root = resolve_safe_path(output_dir)
            out_root.mkdir(parents=True, exist_ok=True)
            use_targets = targets or (["mesh", "field"] if expr else ["mesh"])
            use_views = views or ["iso"]
            pg_type = {3: "PlotGroup3D", 2: "PlotGroup2D", 1: "PlotGroup1D"}.get(int(dim), "PlotGroup3D")
            artifacts: list[dict[str, Any]] = []
            raw_images: list[tuple[str, bytes]] = []
            warnings: list[str] = []

            for target in use_targets:
                pg_tag = f"pg_vis_{target}"
                if pg_tag in [str(t) for t in jm.result().tags()]:
                    jm.result().remove(pg_tag)
                pg = jm.result().create(pg_tag, pg_type)
                if dataset:
                    try:
                        pg.set("data", dataset)
                    except Exception:
                        pass
                if target == "mesh":
                    mp = pg.create("msh1", "Mesh")
                    try:
                        mp.set("elemcolor", "quality")
                    except Exception:
                        pass
                elif target == "field":
                    if not expr:
                        raise ComsolMCPError(E_INVALID_ARGUMENT, "visual_inspect target 'field' requires 'expr'.")
                    sf = pg.create("surf1", "LineGraph" if int(dim) == 1 else "Surface")
                    sf.set("expr", str(expr))
                pg.run()

                for vname in use_views:
                    if int(dim) == 3 and vname in _CAMERA_VIEW_PRESETS:
                        preset = _CAMERA_VIEW_PRESETS[vname]
                        try:
                            cam = jm.component(comp_tag).view("view1").camera()
                            for ck, cv in preset.items():
                                _java_set_property(cam, ck, cv, jpype_mod)
                            if hasattr(cam, "zoomextents"):
                                cam.zoomextents()
                        except Exception as exc:
                            warnings.append(f"camera preset '{vname}' skipped: {exc}")
                    out_p = out_root / f"{name}_{target}_{vname}.png"
                    try:
                        raw = self._export_plot_group_png(jm, pg_tag, f"img_vis_{target}_{vname}", out_p, width, height, jpype_mod)
                    except Exception as exc:
                        raise ComsolMCPError(E_EXPORT_FAILED, f"visual_inspect export failed for {target}/{vname}: {exc}") from exc
                    artifacts.append({"target": target, "view": vname, "path": str(out_p), "bytes": len(raw), "valid_png": True})
                    if return_images:
                        raw_images.append((f"{target}_{vname}", raw))

            res: dict[str, Any] = {"name": name, "output_dir": str(out_root), "count": len(artifacts), "images": artifacts}
            if warnings:
                res["warnings"] = warnings
            if return_images:
                res["_raw_images"] = raw_images
            return res

        return await self._worker.run(_op)

    async def api_invoke(self, name: str, steps: list[dict[str, Any]], return_result: bool = True) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            _, jpype_mod = self._import_deps()
            model = self._get_model(name)
            if not isinstance(steps, list) or not steps:
                raise ComsolMCPError(E_INVALID_API_CHAIN, "steps must be a non-empty list of {'method': str, 'args': list} objects.")
            current: Any = model.java
            executed: list[str] = []
            for idx, step in enumerate(steps):
                if not isinstance(step, dict):
                    raise ComsolMCPError(E_INVALID_API_CHAIN, f"Step {idx} must be a dict.")
                method_name = _check_api_method_allowed(step.get("method"))
                args = step.get("args", [])
                if not isinstance(args, list):
                    raise ComsolMCPError(E_INVALID_API_CHAIN, f"Step {idx} 'args' must be a list.")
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
                    raise ComsolMCPError(E_INVALID_API_CHAIN, f"Step {idx} ('{method_name}') returned null before chain completed.")
            return {"name": name, "mode": self.mode, "chain": executed, "result": to_jsonable(current) if return_result else None}

        return await self._worker.run(_op)

    def shutdown_sync(self) -> None:
        try:
            self._worker.run_sync(self._sync_stop)
        finally:
            self._worker.shutdown(wait=True)
