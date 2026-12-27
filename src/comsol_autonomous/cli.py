"""Command-line management interface (comsol-ctl) for comsol-autonomous."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from .discovery import discover_environment
from .engine import LiveComsolBackend
from .mcp_server import build_parser as build_mcp_parser, run_server
from .protocol import PROTOCOL_NAME, PROTOCOL_VERSION, SERVER_VERSION


def _default_wrapper_path() -> str:
    candidate = Path(__file__).resolve().parents[2] / "bin" / "comsol-mcp"
    if candidate.exists():
        return str(candidate)
    return shutil.which("comsol-mcp") or "/path/to/comsol-mac-mcp/bin/comsol-mcp"


def _client_configs(wrapper_path: str | None = None, backend: str = "live", cores: int = 4) -> dict[str, str]:
    resolved_wrapper = wrapper_path or _default_wrapper_path()
    antigravity = json.dumps(
        {
            "mcpServers": {
                "comsol": {
                    "command": resolved_wrapper,
                    "args": ["--transport", "stdio", "--backend", backend, "--cores", str(cores)],
                    "env": {"COMSOL_MCP_LOG_LEVEL": "INFO"},
                }
            }
        },
        indent=2,
        ensure_ascii=False,
    )
    claude = json.dumps(
        {
            "mcpServers": {
                "comsol": {
                    "command": resolved_wrapper,
                    "args": ["--transport", "stdio", "--backend", backend, "--cores", str(cores)],
                }
            }
        },
        indent=2,
        ensure_ascii=False,
    )
    codex = (
        "[mcp_servers.comsol]\n"
        f'command = "{resolved_wrapper}"\n'
        f'args = ["--transport", "stdio", "--backend", "{backend}", "--cores", "{cores}"]\n'
    )
    return {"antigravity": antigravity, "claude": claude, "codex": codex}


async def _doctor(live_probe: bool = False) -> int:
    env = discover_environment()
    report: dict[str, Any] = {
        "protocol": PROTOCOL_NAME,
        "protocol_version": PROTOCOL_VERSION,
        "server_version": SERVER_VERSION,
        "environment": env,
    }
    if live_probe:
        backend = LiveComsolBackend(default_cores=2, default_multi=True)
        try:
            status = await backend.session_start(cores=2, multi=True, renderer="sw")
            report["live_probe"] = {"ok": True, "status": status}
        except Exception as exc:
            report["live_probe"] = {"ok": False, "error": str(exc)}
        finally:
            try:
                await backend.session_stop()
            finally:
                backend._worker.shutdown(wait=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if env.get("comsol_bin_exists") and env.get("comsol_backends") else 1


async def _demo_heat(out_dir: Path, cores: int = 2) -> int:
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = LiveComsolBackend(default_cores=cores, default_multi=True)
    name = "copper_heat_demo"
    try:
        await backend.model_create(name, label="3D Copper Conduction Demo")
        await backend.param_set(
            name,
            {"Lx": "0.1[m]", "Ly": "0.04[m]", "Lz": "0.04[m]", "T_cold": "300[K]", "T_hot": "400[K]"},
            {"Lx": "Length", "Ly": "Width", "Lz": "Height", "T_cold": "Cold face", "T_hot": "Hot face"},
        )
        await backend.component_create(name, "comp1", 3, "geom1", "mesh1")
        await backend.geometry_add(name, "comp1", "geom1", "blk1", "Block", {"size": ["Lx", "Ly", "Lz"]})
        await backend.geometry_build(name, "comp1", "geom1")
        await backend.material_create(
            name,
            "comp1",
            "mat_cu",
            "Copper",
            {"thermalconductivity": "400[W/(m*K)]", "density": "8960[kg/m^3]", "heatcapacity": "385[J/(kg*K)]"},
        )
        await backend.physics_add(name, "comp1", "geom1", "ht", "HeatTransfer")
        await backend.physics_feature_add(
            name,
            "comp1",
            "ht",
            "temp_cold",
            "TemperatureBoundary",
            2,
            box_selection={"xmin": "-1e-6", "xmax": "1e-6", "condition": "inside"},
            properties={"T0": "T_cold"},
        )
        await backend.physics_feature_add(
            name,
            "comp1",
            "ht",
            "temp_hot",
            "TemperatureBoundary",
            2,
            box_selection={"xmin": "0.1-1e-6", "xmax": "0.1+1e-6", "condition": "inside"},
            properties={"T0": "T_hot"},
        )
        mesh_res = await backend.mesh_build(name, "comp1", "mesh1", hauto=7)
        await backend.study_create(name, "std1", "Stationary")
        val_res = await backend.model_validate(name)
        solve_res = await backend.study_solve(name, "std1")
        eval_res = await backend.results_evaluate(name, "T", unit="K", save_csv=str(out_dir / "T_field.csv"))
        plot_res = await backend.results_plot_export(name, str(out_dir / "T_surface.png"), expr="T", dim=3)
        mph_res = await backend.model_save(name, str(out_dir / "copper_heat_demo.mph"))
        java_res = await backend.model_save(name, str(out_dir / "copper_heat_demo.java"))
        summary = {
            "mesh": mesh_res,
            "validation": val_res,
            "solve": solve_res,
            "eval_T_K": eval_res,
            "plot": plot_res,
            "saved_mph": mph_res,
            "saved_java": java_res,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    finally:
        try:
            await backend.session_stop()
        finally:
            backend._worker.shutdown(wait=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="comsol-ctl", description="CLI for comsol-autonomous MCP toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect local COMSOL, MPh, MCP, and manuals")
    p_doc.add_argument("--live", action="store_true", help="Also start/stop a live COMSOL server probe")

    p_cfg = sub.add_parser("print-mcp-config", help="Print ready-to-use client MCP configuration snippets")
    p_cfg.add_argument("--client", choices=["antigravity", "claude", "codex", "all"], default="all")
    p_cfg.add_argument("--backend", choices=["live", "mock"], default="live")
    p_cfg.add_argument("--cores", type=int, default=4)

    p_demo = sub.add_parser("demo-heat", help="Run a live 3D steady-state heat conduction benchmark")
    p_demo.add_argument("--out-dir", type=Path, default=Path("./demo_heat_out"))
    p_demo.add_argument("--cores", type=int, default=2)

    sub.add_parser("serve", add_help=False, help="Run the comsol-mcp server (passes args through)")

    args, rest = parser.parse_known_args(argv)
    if args.cmd == "doctor":
        return asyncio.run(_doctor(live_probe=args.live))
    if args.cmd == "print-mcp-config":
        cfgs = _client_configs(backend=args.backend, cores=args.cores)
        if args.client == "all":
            for k, v in cfgs.items():
                print(f"=== {k} ===\n{v}\n")
        else:
            print(cfgs[args.client])
        return 0
    if args.cmd == "demo-heat":
        return asyncio.run(_demo_heat(out_dir=args.out_dir, cores=args.cores))
    if args.cmd == "serve":
        mcp_args = build_mcp_parser().parse_args(rest)
        run_server(mcp_args)
        return 0
    print(f"Unknown command: {args.cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
