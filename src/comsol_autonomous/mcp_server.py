"""MCP 2.4 server exposing the COMSOL Multiphysics Agent Simulation Protocol."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.types import ToolAnnotations

from .batch_runner import BatchJobManager, check_csv_gate
from .discovery import discover_environment, find_comsol_bin, lookup_reference
from .engine import LiveComsolBackend, MockComsolBackend, SimulationBackend
from .protocol import (
    ComsolMCPError,
    E_INVALID_ARGUMENT,
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    SERVER_VERSION,
    err_result,
    ok_result,
    summarize_protocol_spec,
)

# Strictly route all logs to stderr so Stdio JSON-RPC frames on stdout are never corrupted.
logging.basicConfig(
    level=os.environ.get("COMSOL_MCP_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("comsol_autonomous.mcp")


@dataclass
class ServerConfig:
    backend: Literal["live", "mock"] = "live"
    cores: int | None = None
    multi: bool = True
    jobs_dir: Path | None = None


@dataclass
class AppContext:
    backend: SimulationBackend
    jobs: BatchJobManager
    config: ServerConfig


_CONFIG = ServerConfig(
    backend="mock" if os.environ.get("COMSOL_MCP_BACKEND", "live").lower() == "mock" else "live",
    cores=int(os.environ["COMSOL_MCP_CORES"]) if os.environ.get("COMSOL_MCP_CORES") else None,
    multi=os.environ.get("COMSOL_MCP_MULTI", "1").lower() not in ("0", "false", "no", "off"),
    jobs_dir=Path(os.environ["COMSOL_MCP_JOBS_DIR"]) if os.environ.get("COMSOL_MCP_JOBS_DIR") else None,
)


def _create_backend(cfg: ServerConfig) -> SimulationBackend:
    if cfg.backend == "mock":
        logger.info("Initializing MockComsolBackend (zero-license mode).")
        return MockComsolBackend(default_cores=cfg.cores or 2, default_multi=cfg.multi)
    logger.info("Initializing LiveComsolBackend (lazy COMSOL session, cores=%s, multi=%s).", cfg.cores, cfg.multi)
    return LiveComsolBackend(default_cores=cfg.cores, default_multi=cfg.multi)


_APP: AppContext | None = None


def _require_app() -> AppContext:
    if _APP is None:
        raise ComsolMCPError("E_SESSION_NOT_STARTED", "COMSOL MCP lifespan context is not initialized.")
    return _APP


@asynccontextmanager
async def _lifespan(server: MCPServer) -> AsyncIterator[AppContext]:
    global _APP
    backend = _create_backend(_CONFIG)
    jobs = BatchJobManager(comsol_bin=find_comsol_bin(), jobs_dir=_CONFIG.jobs_dir)
    ctx_obj = AppContext(backend=backend, jobs=jobs, config=_CONFIG)
    _APP = ctx_obj
    try:
        yield ctx_obj
    finally:
        logger.info("Shutting down COMSOL MCP server resources...")
        _APP = None
        try:
            await backend.session_stop()
        except Exception as exc:
            logger.warning("Error stopping COMSOL session: %s", exc)
        if isinstance(backend, LiveComsolBackend):
            backend._worker.shutdown(wait=True)
        jobs.close_all_handles()


mcp = MCPServer(
    name=PROTOCOL_NAME,
    title="COMSOL Multiphysics Agent Simulation MCP",
    description=(
        "Standards-based MCP 2.4 server wrapping local COMSOL Multiphysics 6.4 "
        "(Client-Server RMI via MPh 1.4 on a single dedicated JVM thread, safe Java API bridge, "
        "async comsol compile/batch jobs, and physical/mesh validity gates)."
    ),
    version=SERVER_VERSION,
    instructions=(
        "Use this server to build, validate, solve, visualize, and batch-execute COMSOL Multiphysics "
        "simulations. Prefer box_selection over guessing boundary indices. Run comsol_model_validate "
        "before solving and comsol_check_csv_gate on exported time-series/ALE tables. Large numerical "
        "arrays are summarized automatically; pass save_csv for full datasets."
    ),
    lifespan=_lifespan,
)


def _ctx(ctx: Context) -> AppContext:
    return ctx.request_context.lifespan_context  # type: ignore[return-value]


async def _run_tool(coro: Any) -> dict[str, Any]:
    try:
        data = await coro
        return ok_result(data)
    except ComsolMCPError as exc:
        logger.warning("Tool error: %s", exc)
        return exc.to_envelope()
    except Exception as exc:
        logger.exception("Unexpected tool failure")
        return err_result(
            code="E_INTERNAL",
            message=str(exc),
            hint="Check server stderr logs and session status via comsol_session_status.",
        )


def _run_sync_tool(fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        return ok_result(fn(*args, **kwargs))
    except ComsolMCPError as exc:
        logger.warning("Tool error: %s", exc)
        return exc.to_envelope()
    except Exception as exc:
        logger.exception("Unexpected sync tool failure")
        return err_result(code="E_INTERNAL", message=str(exc))


_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_MUTATE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
_DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)


# ---------------------------------------------------------------------------
# 1. Session & Discovery Tools
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_READ_ONLY)
async def comsol_discover() -> dict[str, Any]:
    """Discover local COMSOL installations, CLI path, Python packages, hardware, and PDF manuals."""
    return _run_sync_tool(discover_environment)


@mcp.tool(annotations=_MUTATE)
async def comsol_session_start(
    ctx: Context,
    cores: int | None = None,
    port: int = 0,
    multi: bool = True,
    renderer: str = "sw",
    version: str | None = None,
) -> dict[str, Any]:
    """Start a local COMSOL client-server session (multi=True enables parallel GUI attach)."""
    return await _run_tool(_ctx(ctx).backend.session_start(cores=cores, port=port, multi=multi, renderer=renderer, version=version))


@mcp.tool(annotations=_MUTATE)
async def comsol_session_attach(
    ctx: Context,
    host: str = "localhost",
    port: int = 2036,
    cores: int | None = None,
) -> dict[str, Any]:
    """Attach to an already running COMSOL Multiphysics Server (comsol mphserver)."""
    return await _run_tool(_ctx(ctx).backend.session_attach(host=host, port=port, cores=cores))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_session_status(ctx: Context) -> dict[str, Any]:
    """Return active session state, port, GUI attach command, loaded models, and backend mode."""
    return await _run_tool(_ctx(ctx).backend.session_status())


@mcp.tool(annotations=_DESTRUCTIVE)
async def comsol_session_stop(ctx: Context) -> dict[str, Any]:
    """Disconnect client and shut down the owned COMSOL server cleanly."""
    return await _run_tool(_ctx(ctx).backend.session_stop())


# ---------------------------------------------------------------------------
# 2. Model Lifecycle & Inspection Tools
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_model_create(ctx: Context, name: str, label: str | None = None) -> dict[str, Any]:
    """Create a new empty COMSOL model in the active session (auto-starts session lazily)."""
    return await _run_tool(_ctx(ctx).backend.model_create(name=name, label=label))


@mcp.tool(annotations=_MUTATE)
async def comsol_model_load(ctx: Context, path: str, name: str | None = None) -> dict[str, Any]:
    """Load an existing .mph model file into the active session."""
    return await _run_tool(_ctx(ctx).backend.model_load(path=path, name=name))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_model_list(ctx: Context) -> dict[str, Any]:
    """List all models currently loaded in the session."""
    return await _run_tool(_ctx(ctx).backend.model_list())


@mcp.tool(annotations=_MUTATE)
async def comsol_model_save(
    ctx: Context,
    name: str,
    path: str | None = None,
    format: str | None = None,
) -> dict[str, Any]:
    """Save a model as .mph, .java, or .m (format auto-detected from file extension when omitted)."""
    return await _run_tool(_ctx(ctx).backend.model_save(name=name, path=path, format=format))


@mcp.tool(annotations=_DESTRUCTIVE)
async def comsol_model_remove(ctx: Context, name: str) -> dict[str, Any]:
    """Remove a loaded model from the active session memory."""
    return await _run_tool(_ctx(ctx).backend.model_remove(name=name))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_model_tree(ctx: Context, name: str, max_depth: int = 4) -> dict[str, Any]:
    """Return structured overview of components, geometries, materials, physics, meshes, studies, and results."""
    return await _run_tool(_ctx(ctx).backend.model_tree(name=name, max_depth=max_depth))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_model_inspect(ctx: Context, name: str, node_path: str = "") -> dict[str, Any]:
    """Inspect properties, children, and problem messages of a specific model tree node."""
    return await _run_tool(_ctx(ctx).backend.model_inspect(name=name, node_path=node_path))


# ---------------------------------------------------------------------------
# 3. Parameter Tools
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_param_set(
    ctx: Context,
    name: str,
    params: dict[str, str],
    descriptions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Set global model parameters (e.g. {'L': '0.1[m]', 'T_hot': '400[K]'}) and optional descriptions."""
    return await _run_tool(_ctx(ctx).backend.param_set(name=name, params=params, descriptions=descriptions))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_param_list(ctx: Context, name: str, evaluate: bool = True) -> dict[str, Any]:
    """List global parameters with raw expressions, evaluated SI values, and descriptions."""
    return await _run_tool(_ctx(ctx).backend.param_list(name=name, evaluate=evaluate))


# ---------------------------------------------------------------------------
# 4. Modeling Tools (Component, Geometry, Material, Physics)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_component_create(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    sdim: int = 3,
    geom_tag: str = "geom1",
    mesh_tag: str = "mesh1",
) -> dict[str, Any]:
    """Create a model component with spatial dimension sdim (1, 2, or 3), geometry, and mesh container."""
    return await _run_tool(
        _ctx(ctx).backend.component_create(name=name, comp_tag=comp_tag, sdim=sdim, geom_tag=geom_tag, mesh_tag=mesh_tag)
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_geometry_add(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    geom_tag: str = "geom1",
    feature_tag: str = "blk1",
    feature_type: str = "Block",
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add a geometry primitive or import feature (Block, Cylinder, Sphere, Rectangle, Import, etc.)."""
    return await _run_tool(
        _ctx(ctx).backend.geometry_add(
            name=name,
            comp_tag=comp_tag,
            geom_tag=geom_tag,
            feature_tag=feature_tag,
            feature_type=feature_type,
            properties=properties,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_geometry_boolean(
    ctx: Context,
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
    """Add a boolean geometry operation (Union, Difference, Intersection, Compose)."""
    return await _run_tool(
        _ctx(ctx).backend.geometry_boolean(
            name=name,
            comp_tag=comp_tag,
            geom_tag=geom_tag,
            feature_tag=feature_tag,
            op=op,
            input_tags=input_tags,
            input2_tags=input2_tags,
            keep=keep,
            keep_interior_boundaries=keep_interior_boundaries,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_geometry_build(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    geom_tag: str = "geom1",
) -> dict[str, Any]:
    """Build the geometry sequence and return domain/boundary/edge/vertex counts."""
    return await _run_tool(_ctx(ctx).backend.geometry_build(name=name, comp_tag=comp_tag, geom_tag=geom_tag))


@mcp.tool(annotations=_MUTATE)
async def comsol_material_create(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    mat_tag: str = "mat1",
    label: str | None = None,
    properties: dict[str, Any] | None = None,
    domains: list[int] | None = None,
) -> dict[str, Any]:
    """Create a material and assign properties to the propertyGroup('def') on selected domains (or all)."""
    return await _run_tool(
        _ctx(ctx).backend.material_create(
            name=name,
            comp_tag=comp_tag,
            mat_tag=mat_tag,
            label=label,
            properties=properties,
            domains=domains,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_physics_add(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    geom_tag: str = "geom1",
    phys_tag: str = "ht",
    interface: str = "HeatTransfer",
    domains: list[int] | None = None,
) -> dict[str, Any]:
    """Add a physics interface (e.g. HeatTransfer, SolidMechanics, LaminarFlow, Electrostatics)."""
    return await _run_tool(
        _ctx(ctx).backend.physics_add(
            name=name,
            comp_tag=comp_tag,
            geom_tag=geom_tag,
            phys_tag=phys_tag,
            interface=interface,
            domains=domains,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_physics_feature_add(
    ctx: Context,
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
    """Add a physics boundary/domain feature using explicit IDs, 'all', named selection, or box_selection."""
    return await _run_tool(
        _ctx(ctx).backend.physics_feature_add(
            name=name,
            comp_tag=comp_tag,
            phys_tag=phys_tag,
            feature_tag=feature_tag,
            feature_type=feature_type,
            dim=dim,
            selection=selection,
            box_selection=box_selection,
            properties=properties,
        )
    )


# ---------------------------------------------------------------------------
# 5. Mesh, Study & Validation Tools
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_mesh_build(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    mesh_tag: str = "mesh1",
    hauto: int = 5,
    hmax: str | float | None = None,
    hmin: str | float | None = None,
    hgrad: float | None = None,
    method: str = "auto",
) -> dict[str, Any]:
    """Configure mesh size (hauto 1=extremely fine .. 9=extremely coarse or custom bounds), build, and return quality stats."""
    return await _run_tool(
        _ctx(ctx).backend.mesh_build(
            name=name,
            comp_tag=comp_tag,
            mesh_tag=mesh_tag,
            hauto=hauto,
            hmax=hmax,
            hmin=hmin,
            hgrad=hgrad,
            method=method,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_study_create(
    ctx: Context,
    name: str,
    study_tag: str = "std1",
    study_type: str = "Stationary",
    step_tag: str | None = None,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a study and solver step (Stationary, Transient, Eigenfrequency, Frequency, Parametric)."""
    return await _run_tool(
        _ctx(ctx).backend.study_create(
            name=name,
            study_tag=study_tag,
            study_type=study_type,
            step_tag=step_tag,
            properties=properties,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_study_solve(ctx: Context, name: str, study_tag: str | None = None) -> dict[str, Any]:
    """Run the specified study (or default study) and report wall time, solutions, and any model problems."""
    return await _run_tool(_ctx(ctx).backend.study_solve(name=name, study_tag=study_tag))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_model_validate(
    ctx: Context,
    name: str,
    min_mesh_quality: float = 0.05,
    require_mesh: bool = True,
    require_study: bool = True,
) -> dict[str, Any]:
    """Run pre-solve sanity checks (problems, parameters, physics, mesh quality, study presence)."""
    return await _run_tool(
        _ctx(ctx).backend.model_validate(
            name=name,
            min_mesh_quality=min_mesh_quality,
            require_mesh=require_mesh,
            require_study=require_study,
        )
    )


# ---------------------------------------------------------------------------
# 6. Postprocessing & Export Tools
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_READ_ONLY)
async def comsol_results_evaluate(
    ctx: Context,
    name: str,
    expression: str | list[str],
    unit: str | list[str] | None = None,
    dataset: str | None = None,
    inner: str | list[int] | None = None,
    outer: int | None = None,
    save_csv: str | None = None,
) -> dict[str, Any]:
    """Evaluate a field or global expression; returns summary statistics + bounded preview (optional full CSV)."""
    return await _run_tool(
        _ctx(ctx).backend.results_evaluate(
            name=name,
            expression=expression,
            unit=unit,
            dataset=dataset,
            inner=inner,
            outer=outer,
            save_csv=save_csv,
        )
    )


@mcp.tool(annotations=_MUTATE, structured_output=False)
async def comsol_results_plot_export(
    ctx: Context,
    name: str,
    output_path: str,
    expr: str | None = None,
    plot_group: str | None = None,
    dim: int = 3,
    dataset: str | None = None,
    width: int = 1024,
    height: int = 768,
    return_image: bool = False,
) -> Any:
    """Export a COMSOL plot group to PNG (creates a Surface/LineGraph plot when expr is supplied)."""
    try:
        data = await _ctx(ctx).backend.results_plot_export(
            name=name,
            output_path=output_path,
            expr=expr,
            plot_group=plot_group,
            dim=dim,
            dataset=dataset,
            width=width,
            height=height,
            return_image=return_image,
        )
        img_bytes = data.pop("_image_bytes", None)
        env = ok_result(data)
        if return_image and img_bytes:
            return [json.dumps(env, ensure_ascii=False), Image(data=img_bytes, format="png")]
        return json.dumps(env, ensure_ascii=False)
    except ComsolMCPError as exc:
        return json.dumps(exc.to_envelope(), ensure_ascii=False)
    except Exception as exc:
        logger.exception("Plot export failed")
        return json.dumps(err_result("E_EXPORT_FAILED", str(exc)), ensure_ascii=False)


@mcp.tool(annotations=_MUTATE)
async def comsol_results_export(
    ctx: Context,
    name: str,
    export_tag: str | None = None,
    output_path: str | None = None,
    expr: str | None = None,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Run an existing COMSOL export node or export numerical expression data to CSV/TXT."""
    return await _run_tool(
        _ctx(ctx).backend.results_export(
            name=name,
            export_tag=export_tag,
            output_path=output_path,
            expr=expr,
            dataset=dataset,
        )
    )


# ---------------------------------------------------------------------------
# 7. Universal Safe Java API Bridge & Reference Lookup
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_api_invoke(
    ctx: Context,
    name: str,
    steps: list[dict[str, Any]],
    return_result: bool = True,
) -> dict[str, Any]:
    """Safely invoke a chained call starting strictly from model.java on com.comsol.* objects."""
    return await _run_tool(_ctx(ctx).backend.api_invoke(name=name, steps=steps, return_result=return_result))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_reference_lookup(query: str = "", category: str = "") -> dict[str, Any]:
    """Search curated COMSOL 6.4 tags (geometry, physics, BCs, study steps, mesh levels) and local PDF manuals."""
    return _run_sync_tool(lookup_reference, query=query, category=category)


# ---------------------------------------------------------------------------
# 8. Async Batch Solver, Java Compiler & Validity Gates
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_batch_compile(
    ctx: Context,
    java_file: str,
    classpath_add: str | None = None,
    cwd: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Compile a COMSOL Model Java file into a .class file via 'comsol compile'."""
    return await _run_tool(_ctx(ctx).jobs.compile_java(java_file=java_file, classpath_add=classpath_add, cwd=cwd, timeout=timeout))


@mcp.tool(annotations=_MUTATE)
async def comsol_batch_start(
    ctx: Context,
    input_file: str,
    output_file: str | None = None,
    cores: int = 4,
    renderer: str = "sw",
    nosave: bool = False,
    study: str | None = None,
    pname: str | None = None,
    plist: str | None = None,
    extra_args: list[str] | None = None,
    cwd: str | None = None,
    job_name: str | None = None,
) -> dict[str, Any]:
    """Launch a non-blocking 'comsol batch' subprocess job and return its tracked job_id."""
    return await _run_tool(
        _ctx(ctx).jobs.start_batch(
            input_file=input_file,
            output_file=output_file,
            cores=cores,
            renderer=renderer,
            nosave=nosave,
            study=study,
            pname=pname,
            plist=plist,
            extra_args=extra_args,
            cwd=cwd,
            job_name=job_name,
        )
    )


@mcp.tool(annotations=_READ_ONLY)
async def comsol_batch_status(ctx: Context, job_id: str, tail_lines: int = 30) -> dict[str, Any]:
    """Check status, return code, wall time, and recent log tail for an async batch job."""
    return await _run_tool(_ctx(ctx).jobs.get_status(job_id=job_id, tail_lines=tail_lines))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_batch_log(ctx: Context, job_id: str, tail_lines: int = 100) -> dict[str, Any]:
    """Read tail lines of batch.log, stdout.log, and stderr.log for a tracked job."""
    return await _run_tool(_ctx(ctx).jobs.read_log(job_id=job_id, tail_lines=tail_lines))


@mcp.tool(annotations=_DESTRUCTIVE)
async def comsol_batch_cancel(ctx: Context, job_id: str) -> dict[str, Any]:
    """Terminate a running batch job (SIGTERM, then SIGKILL after 5s if still alive)."""
    return await _run_tool(_ctx(ctx).jobs.cancel_job(job_id=job_id))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_batch_list(ctx: Context) -> dict[str, Any]:
    """List all batch jobs tracked during this MCP server lifetime."""
    return await _run_tool(_ctx(ctx).jobs.list_jobs())


@mcp.tool(annotations=_READ_ONLY)
async def comsol_check_csv_gate(csv_path: str, rules: dict[str, Any]) -> dict[str, Any]:
    """Evaluate physical and numerical validity gates (min_rows, no_nan, min_ge, max_le, abs_max_le) on a CSV."""
    return _run_sync_tool(check_csv_gate, csv_path=csv_path, rules=rules)


# ---------------------------------------------------------------------------
# MCP Resources
# ---------------------------------------------------------------------------


@mcp.resource("comsol://status", mime_type="application/json")
async def res_status() -> str:
    """Live session status JSON."""
    data = await _require_app().backend.session_status()
    return json.dumps(ok_result(data), ensure_ascii=False, indent=2)


@mcp.resource("comsol://models", mime_type="application/json")
async def res_models() -> str:
    """Currently loaded models list JSON."""
    data = await _require_app().backend.model_list()
    return json.dumps(ok_result(data), ensure_ascii=False, indent=2)


@mcp.resource("comsol://model/{name}/tree", mime_type="application/json")
async def res_model_tree(name: str) -> str:
    """Model tree JSON for the given loaded model name."""
    try:
        data = await _require_app().backend.model_tree(name=name)
        return json.dumps(ok_result(data), ensure_ascii=False, indent=2)
    except ComsolMCPError as exc:
        return json.dumps(exc.to_envelope(), ensure_ascii=False, indent=2)


@mcp.resource("comsol://model/{name}/parameters", mime_type="application/json")
async def res_model_parameters(name: str) -> str:
    """Global parameters JSON for the given loaded model name."""
    try:
        data = await _require_app().backend.param_list(name=name, evaluate=True)
        return json.dumps(ok_result(data), ensure_ascii=False, indent=2)
    except ComsolMCPError as exc:
        return json.dumps(exc.to_envelope(), ensure_ascii=False, indent=2)


@mcp.resource("comsol://model/{name}/problems", mime_type="application/json")
async def res_model_problems(name: str) -> str:
    """Validation and model problems JSON for the given loaded model name."""
    try:
        data = await _require_app().backend.model_validate(name=name)
        return json.dumps(ok_result(data), ensure_ascii=False, indent=2)
    except ComsolMCPError as exc:
        return json.dumps(exc.to_envelope(), ensure_ascii=False, indent=2)


@mcp.resource("comsol://jobs", mime_type="application/json")
async def res_jobs() -> str:
    """Tracked async batch jobs JSON."""
    data = await _require_app().jobs.list_jobs()
    return json.dumps(ok_result(data), ensure_ascii=False, indent=2)


@mcp.resource("comsol://protocol/spec", mime_type="application/json")
async def res_protocol_spec() -> str:
    """Formal machine-readable COMSOL Agent MCP v1.0 protocol specification."""
    return json.dumps(ok_result(summarize_protocol_spec()), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# MCP Prompts
# ---------------------------------------------------------------------------


@mcp.prompt()
def comsol_simulate_workflow(goal: str, physics_domain: str = "general") -> str:
    """Standard end-to-end agentic COMSOL simulation workflow prompt."""
    return (
        f"You are driving COMSOL Multiphysics via {PROTOCOL_NAME} v{PROTOCOL_VERSION}.\n"
        f"Goal: {goal}\n"
        f"Physics domain: {physics_domain}\n\n"
        "Follow this verified workflow:\n"
        "1. Call comsol_discover and comsol_reference_lookup to verify tags and licensed modules.\n"
        "2. Create a model (comsol_model_create), set parameters with units (comsol_param_set), and create component (comsol_component_create).\n"
        "3. Add geometry primitives/booleans and call comsol_geometry_build; confirm domain/boundary counts.\n"
        "4. Assign material properties (comsol_material_create) and physics interface (comsol_physics_add).\n"
        "5. Add boundary/domain conditions via comsol_physics_feature_add using box_selection instead of guessing entity indices.\n"
        "6. Build mesh (comsol_mesh_build) and verify min_quality > 0.05.\n"
        "7. Create study (comsol_study_create), run comsol_model_validate, then call comsol_study_solve.\n"
        "8. Evaluate key outputs (comsol_results_evaluate; use save_csv for full arrays), export a PNG plot (comsol_results_plot_export), and save the .mph/.java model.\n"
        "9. For unsupported specialized features, use comsol_api_invoke strictly starting from model.java.\n"
        "10. Call comsol_session_stop when finished to release JVM resources."
    )


@mcp.prompt()
def comsol_diagnose_convergence(model_name: str, error_summary: str = "") -> str:
    """Prompt guiding systematic convergence and mesh failure diagnosis."""
    return (
        f"Diagnose convergence or solver failure for COMSOL model '{model_name}'.\n"
        f"Reported error: {error_summary or '(none provided)'}\n\n"
        "Diagnostic checklist:\n"
        "1. Call comsol_model_validate(name='" + model_name + "') and inspect problems & min_mesh_quality.\n"
        "2. Inspect physics tree (comsol_model_tree) and parameters (comsol_param_list) for missing units, zero material properties, or conflicting boundary conditions.\n"
        "3. Check mesh quality and refine near gradients/narrow gaps (comsol_mesh_build with lower hauto or hmax/hmin).\n"
        "4. For transient/ALE/contact problems, check time step/tolerance or smooth non-differentiable max(0, x) transitions.\n"
        "5. After re-solving, verify physical conservation and mesh metrics with comsol_check_csv_gate."
    )


@mcp.prompt()
def comsol_batch_java_workflow(java_path: str, cores: int = 4) -> str:
    """Prompt guiding compile + non-blocking batch run + CSV physical gate validation."""
    return (
        f"Execute a headless COMSOL Java batch run for '{java_path}' using {cores} cores:\n"
        f"1. Call comsol_batch_compile(java_file='{java_path}') and confirm compiled=True and .class path.\n"
        f"2. Launch comsol_batch_start(input_file='<compiled.class>', cores={cores}, renderer='sw', nosave=True).\n"
        "3. Poll comsol_batch_status(job_id=...) and inspect logs with comsol_batch_log until status != 'running'.\n"
        "4. Run comsol_check_csv_gate on generated CSV outputs (checking no_nan, min_rows, min_nz >= 0.20, min_quality > 0, etc.) before accepting results."
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="comsol-mcp",
        description=f"{PROTOCOL_NAME} v{PROTOCOL_VERSION} MCP 2.4 server",
    )
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for streamable-http transport")
    parser.add_argument("--port", type=int, default=8000, help="Bind port for streamable-http transport")
    parser.add_argument(
        "--backend",
        choices=["live", "mock"],
        default=os.environ.get("COMSOL_MCP_BACKEND", "live"),
        help="Simulation backend (live COMSOL 6.4 or deterministic mock)",
    )
    parser.add_argument("--cores", type=int, default=None, help="Default CPU cores for COMSOL sessions")
    parser.add_argument(
        "--multi",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start COMSOL Server with multi='on' so COMSOL Desktop can attach concurrently",
    )
    parser.add_argument("--jobs-dir", type=Path, default=None, help="Directory for tracked batch job metadata/logs")
    return parser


def run_server(args: argparse.Namespace) -> None:
    global _CONFIG
    _CONFIG = ServerConfig(
        backend=args.backend,
        cores=args.cores,
        multi=bool(args.multi),
        jobs_dir=args.jobs_dir,
    )
    logger.info(
        "Starting %s v%s (server %s) transport=%s backend=%s cores=%s multi=%s",
        PROTOCOL_NAME,
        PROTOCOL_VERSION,
        SERVER_VERSION,
        args.transport,
        args.backend,
        args.cores,
        args.multi,
    )
    if args.transport == "streamable-http":
        asyncio.run(mcp.run_streamable_http_async(host=args.host, port=args.port))
    else:
        mcp.run(transport="stdio")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_server(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
