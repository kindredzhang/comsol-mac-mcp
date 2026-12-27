"""End-to-end live COMSOL 6.4.0.293 verification over real MCP JSON-RPC Stdio."""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

SERVER_BIN = str(Path(__file__).resolve().parents[1] / "bin" / "comsol-mcp")


def _parse_tool_json(result: Any) -> dict[str, Any]:
    for block in result.content:
        text = getattr(block, "text", None)
        if text is not None:
            return json.loads(text)
    raise AssertionError(f"Tool result had no text block: {result}")


def _list_mphservers() -> set[int]:
    r = subprocess.run(["pgrep", "-f", "comsollauncher.*mphserver|comsol.*mphserver"], capture_output=True, text=True)
    if r.returncode != 0:
        return set()
    return {int(line.strip()) for line in r.stdout.splitlines() if line.strip().isdigit()}


class TestLiveComsol64MCP(unittest.TestCase):
    def test_copper_conduction_compile_and_security(self) -> None:
        before_pids = _list_mphservers()
        asyncio.run(self._run_async())
        after_pids = _list_mphservers()
        leaked = after_pids - before_pids
        self.assertEqual(leaked, set(), f"Leaked COMSOL mphserver PIDs after session_stop: {leaked}")

    async def _run_async(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            params = StdioServerParameters(
                command=SERVER_BIN,
                args=["--transport", "stdio", "--backend", "live", "--cores", "2", "--jobs-dir", str(out_dir / "jobs")],
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    # Create model & parameters
                    r = _parse_tool_json(await session.call_tool("comsol_model_create", {"name": "copper_test"}))
                    self.assertTrue(r["ok"], r)

                    status = _parse_tool_json(await session.call_tool("comsol_session_status", {}))
                    self.assertTrue(status["ok"], status)
                    self.assertTrue(status["data"]["connected"])
                    self.assertGreater(status["data"]["licensed_modules_count"], 10)
                    self.assertIn("mphclient -port", status["data"]["gui_attach_command"])

                    r = _parse_tool_json(
                        await session.call_tool(
                            "comsol_param_set",
                            {
                                "name": "copper_test",
                                "params": {
                                    "Lx": "0.1[m]",
                                    "Ly": "0.04[m]",
                                    "Lz": "0.04[m]",
                                    "T_cold": "300[K]",
                                    "T_hot": "400[K]",
                                },
                            },
                        )
                    )
                    self.assertTrue(r["ok"], r)

                    r = _parse_tool_json(
                        await session.call_tool("comsol_component_create", {"name": "copper_test", "comp_tag": "comp1", "sdim": 3})
                    )
                    self.assertTrue(r["ok"], r)

                    r = _parse_tool_json(
                        await session.call_tool(
                            "comsol_geometry_add",
                            {
                                "name": "copper_test",
                                "comp_tag": "comp1",
                                "geom_tag": "geom1",
                                "feature_tag": "blk1",
                                "feature_type": "Block",
                                "properties": {"size": ["Lx", "Ly", "Lz"]},
                            },
                        )
                    )
                    self.assertTrue(r["ok"], r)

                    g = _parse_tool_json(await session.call_tool("comsol_geometry_build", {"name": "copper_test"}))
                    self.assertTrue(g["ok"], g)
                    self.assertEqual(g["data"]["n_domains"], 1)
                    self.assertEqual(g["data"]["n_boundaries"], 6)

                    m = _parse_tool_json(
                        await session.call_tool(
                            "comsol_material_create",
                            {
                                "name": "copper_test",
                                "mat_tag": "mat_cu",
                                "label": "Copper",
                                "properties": {
                                    "thermalconductivity": "400[W/(m*K)]",
                                    "density": "8960[kg/m^3]",
                                    "heatcapacity": "385[J/(kg*K)]",
                                },
                            },
                        )
                    )
                    self.assertTrue(m["ok"], m)

                    p = _parse_tool_json(
                        await session.call_tool(
                            "comsol_physics_add",
                            {"name": "copper_test", "phys_tag": "ht", "interface": "HeatTransfer"},
                        )
                    )
                    self.assertTrue(p["ok"], p)

                    bc1 = _parse_tool_json(
                        await session.call_tool(
                            "comsol_physics_feature_add",
                            {
                                "name": "copper_test",
                                "phys_tag": "ht",
                                "feature_tag": "temp_cold",
                                "feature_type": "TemperatureBoundary",
                                "dim": 2,
                                "box_selection": {"xmin": "-1e-6", "xmax": "1e-6", "condition": "inside"},
                                "properties": {"T0": "T_cold"},
                            },
                        )
                    )
                    self.assertTrue(bc1["ok"], bc1)
                    self.assertEqual(len(bc1["data"]["selected_entities"]), 1, f"Expected 1 cold face, got {bc1}")

                    bc2 = _parse_tool_json(
                        await session.call_tool(
                            "comsol_physics_feature_add",
                            {
                                "name": "copper_test",
                                "phys_tag": "ht",
                                "feature_tag": "temp_hot",
                                "feature_type": "TemperatureBoundary",
                                "dim": 2,
                                "box_selection": {"xmin": "0.1-1e-6", "xmax": "0.1+1e-6", "condition": "inside"},
                                "properties": {"T0": "T_hot"},
                            },
                        )
                    )
                    self.assertTrue(bc2["ok"], bc2)
                    self.assertEqual(len(bc2["data"]["selected_entities"]), 1, f"Expected 1 hot face, got {bc2}")

                    mesh = _parse_tool_json(await session.call_tool("comsol_mesh_build", {"name": "copper_test", "hauto": 7}))
                    self.assertTrue(mesh["ok"], mesh)
                    self.assertGreater(mesh["data"]["num_elements"], 0)
                    self.assertGreater(mesh["data"]["min_quality"], 0.1)

                    st = _parse_tool_json(
                        await session.call_tool("comsol_study_create", {"name": "copper_test", "study_tag": "std1", "study_type": "Stationary"})
                    )
                    self.assertTrue(st["ok"], st)

                    val = _parse_tool_json(await session.call_tool("comsol_model_validate", {"name": "copper_test"}))
                    self.assertTrue(val["ok"], val)
                    self.assertTrue(val["data"]["passed"], val)

                    solve = _parse_tool_json(
                        await session.call_tool("comsol_study_solve", {"name": "copper_test", "study_tag": "std1"})
                    )
                    self.assertTrue(solve["ok"], solve)
                    self.assertTrue(solve["data"]["solved"])
                    self.assertEqual(solve["data"]["problems"], [])

                    csv_path = out_dir / "T_field.csv"
                    ev = _parse_tool_json(
                        await session.call_tool(
                            "comsol_results_evaluate",
                            {"name": "copper_test", "expression": "T", "unit": "K", "save_csv": str(csv_path)},
                        )
                    )
                    self.assertTrue(ev["ok"], ev)
                    stats = ev["data"]["result"]
                    self.assertGreaterEqual(stats["min"], 299.5)
                    self.assertLessEqual(stats["min"], 300.5)
                    self.assertGreaterEqual(stats["max"], 399.5)
                    self.assertLessEqual(stats["max"], 400.5)
                    self.assertGreaterEqual(stats["mean"], 349.0)
                    self.assertLessEqual(stats["mean"], 351.0)
                    self.assertTrue(csv_path.exists())

                    png_path = out_dir / "T_plot.png"
                    plt_res = _parse_tool_json(
                        await session.call_tool(
                            "comsol_results_plot_export",
                            {"name": "copper_test", "output_path": str(png_path), "expr": "T", "dim": 3},
                        )
                    )
                    self.assertTrue(plt_res["ok"], plt_res)
                    self.assertTrue(png_path.exists())
                    self.assertGreater(png_path.stat().st_size, 5000)
                    self.assertTrue(png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

                    mph_path = out_dir / "copper_test.mph"
                    s_mph = _parse_tool_json(
                        await session.call_tool("comsol_model_save", {"name": "copper_test", "path": str(mph_path)})
                    )
                    self.assertTrue(s_mph["ok"], s_mph)
                    self.assertTrue(mph_path.exists())
                    self.assertGreater(mph_path.stat().st_size, 1000)

                    java_path = out_dir / "copper_test.java"
                    s_java = _parse_tool_json(
                        await session.call_tool("comsol_model_save", {"name": "copper_test", "path": str(java_path)})
                    )
                    self.assertTrue(s_java["ok"], s_java)
                    self.assertTrue(java_path.exists())
                    self.assertGreater(java_path.stat().st_size, 200)

                    comp = _parse_tool_json(
                        await session.call_tool("comsol_batch_compile", {"java_file": str(java_path)})
                    )
                    self.assertTrue(comp["ok"], comp)
                    self.assertEqual(comp["data"]["returncode"], 0, comp)
                    self.assertTrue(comp["data"]["compiled"], comp)
                    self.assertTrue(Path(comp["data"]["class_file"]).exists())

                    api_ok = _parse_tool_json(
                        await session.call_tool(
                            "comsol_api_invoke",
                            {"name": "copper_test", "steps": [{"method": "param"}, {"method": "varnames"}]},
                        )
                    )
                    self.assertTrue(api_ok["ok"], api_ok)
                    self.assertIn("Lx", api_ok["data"]["result"])

                    api_blk = _parse_tool_json(
                        await session.call_tool(
                            "comsol_api_invoke",
                            {"name": "copper_test", "steps": [{"method": "getClass"}]},
                        )
                    )
                    self.assertFalse(api_blk["ok"])
                    self.assertEqual(api_blk["error"]["code"], "E_API_BLOCKED")

                    stop = _parse_tool_json(await session.call_tool("comsol_session_stop", {}))
                    self.assertTrue(stop["ok"], stop)


if __name__ == "__main__":
    unittest.main()
