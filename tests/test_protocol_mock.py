"""End-to-end JSON-RPC Stdio MCP verification against the zero-license mock backend."""

from __future__ import annotations

import asyncio
import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

SERVER_BIN = str(Path(__file__).resolve().parents[1] / "bin" / "comsol-mcp")

EXPECTED_TOOLS = {
    "comsol_discover",
    "comsol_session_start",
    "comsol_session_attach",
    "comsol_session_status",
    "comsol_session_stop",
    "comsol_model_create",
    "comsol_model_load",
    "comsol_model_list",
    "comsol_model_save",
    "comsol_model_remove",
    "comsol_model_tree",
    "comsol_model_inspect",
    "comsol_param_set",
    "comsol_param_list",
    "comsol_component_create",
    "comsol_geometry_add",
    "comsol_geometry_boolean",
    "comsol_geometry_build",
    "comsol_material_create",
    "comsol_physics_add",
    "comsol_physics_feature_add",
    "comsol_mesh_build",
    "comsol_study_create",
    "comsol_study_solve",
    "comsol_model_validate",
    "comsol_results_evaluate",
    "comsol_results_plot_export",
    "comsol_results_export",
    "comsol_api_invoke",
    "comsol_reference_lookup",
    "comsol_batch_compile",
    "comsol_batch_start",
    "comsol_batch_status",
    "comsol_batch_log",
    "comsol_batch_cancel",
    "comsol_batch_list",
    "comsol_check_csv_gate",
}


def _parse_tool_json(result: Any) -> dict[str, Any]:
    for block in result.content:
        text = getattr(block, "text", None)
        if text is not None:
            return json.loads(text)
    raise AssertionError(f"Tool result had no text block: {result}")


class TestProtocolMockStdio(unittest.TestCase):
    def test_full_mock_protocol_over_stdio(self) -> None:
        asyncio.run(self._run_async())

    async def _run_async(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            params = StdioServerParameters(
                command=SERVER_BIN,
                args=["--transport", "stdio", "--backend", "mock", "--jobs-dir", str(tmp_path / "jobs")],
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    self.assertIsNotNone(init.server_info)

                    # Tools inventory & schema check
                    tools_res = await session.list_tools()
                    tool_names = {t.name for t in tools_res.tools}
                    self.assertTrue(
                        EXPECTED_TOOLS.issubset(tool_names),
                        f"Missing tools: {sorted(EXPECTED_TOOLS - tool_names)}",
                    )
                    for t in tools_res.tools:
                        self.assertIsNotNone(t.input_schema)
                        self.assertIsNotNone(t.annotations, f"Missing annotations on {t.name}")

                    # Resources & templates
                    res_list = await session.list_resources()
                    res_uris = {str(r.uri) for r in res_list.resources}
                    self.assertIn("comsol://status", res_uris)
                    self.assertIn("comsol://models", res_uris)
                    self.assertIn("comsol://jobs", res_uris)
                    self.assertIn("comsol://protocol/spec", res_uris)

                    tmpl_list = await session.list_resource_templates()
                    tmpl_uris = {str(t.uri_template) for t in tmpl_list.resource_templates}
                    self.assertIn("comsol://model/{name}/tree", tmpl_uris)
                    self.assertIn("comsol://model/{name}/parameters", tmpl_uris)
                    self.assertIn("comsol://model/{name}/problems", tmpl_uris)

                    # Read spec & status resources
                    spec_read = await session.read_resource("comsol://protocol/spec")
                    spec_json = json.loads(spec_read.contents[0].text)
                    self.assertTrue(spec_json["ok"])
                    self.assertEqual(spec_json["data"]["protocol_version"], "1.0.0")

                    status_read = await session.read_resource("comsol://status")
                    status_json = json.loads(status_read.contents[0].text)
                    self.assertTrue(status_json["ok"])
                    self.assertEqual(status_json["data"]["mode"], "mock")

                    # Prompts
                    prompts_res = await session.list_prompts()
                    prompt_names = {p.name for p in prompts_res.prompts}
                    self.assertEqual(
                        prompt_names,
                        {"comsol_simulate_workflow", "comsol_diagnose_convergence", "comsol_batch_java_workflow"},
                    )
                    p_get = await session.get_prompt(
                        "comsol_simulate_workflow",
                        arguments={"goal": "3D copper conduction", "physics_domain": "heat"},
                    )
                    self.assertTrue(len(p_get.messages) >= 1)

                    # Discovery & reference lookup
                    disc = _parse_tool_json(await session.call_tool("comsol_discover", {}))
                    self.assertTrue(disc["ok"])
                    ref = _parse_tool_json(await session.call_tool("comsol_reference_lookup", {"query": "HeatTransfer"}))
                    self.assertTrue(ref["ok"])
                    self.assertGreaterEqual(ref["data"]["total_matches"], 1)

                    # Full mock modeling chain
                    self.assertTrue(_parse_tool_json(await session.call_tool("comsol_model_create", {"name": "m1"}))["ok"])
                    self.assertTrue(
                        _parse_tool_json(
                            await session.call_tool("comsol_param_set", {"name": "m1", "params": {"Lx": "0.1[m]", "T_hot": "400[K]"}})
                        )["ok"]
                    )
                    self.assertTrue(_parse_tool_json(await session.call_tool("comsol_component_create", {"name": "m1"}))["ok"])
                    self.assertTrue(
                        _parse_tool_json(
                            await session.call_tool("comsol_geometry_add", {"name": "m1", "properties": {"size": ["Lx", "0.04", "0.04"]}})
                        )["ok"]
                    )
                    self.assertTrue(_parse_tool_json(await session.call_tool("comsol_geometry_build", {"name": "m1"}))["ok"])
                    self.assertTrue(
                        _parse_tool_json(
                            await session.call_tool("comsol_material_create", {"name": "m1", "properties": {"thermalconductivity": "400[W/(m*K)]"}})
                        )["ok"]
                    )
                    self.assertTrue(_parse_tool_json(await session.call_tool("comsol_physics_add", {"name": "m1"}))["ok"])
                    self.assertTrue(
                        _parse_tool_json(
                            await session.call_tool(
                                "comsol_physics_feature_add",
                                {
                                    "name": "m1",
                                    "feature_tag": "temp_hot",
                                    "box_selection": {"xmin": "0.099", "xmax": "0.101"},
                                    "properties": {"T0": "T_hot"},
                                },
                            )
                        )["ok"]
                    )
                    mesh = _parse_tool_json(await session.call_tool("comsol_mesh_build", {"name": "m1", "hauto": 7}))
                    self.assertTrue(mesh["ok"])
                    self.assertTrue(_parse_tool_json(await session.call_tool("comsol_study_create", {"name": "m1"}))["ok"])
                    val = _parse_tool_json(await session.call_tool("comsol_model_validate", {"name": "m1"}))
                    self.assertTrue(val["ok"])
                    self.assertTrue(val["data"]["passed"])
                    solve = _parse_tool_json(await session.call_tool("comsol_study_solve", {"name": "m1"}))
                    self.assertTrue(solve["ok"])
                    self.assertTrue(solve["data"]["solved"])

                    # Dynamic resource template read
                    tree_read = await session.read_resource("comsol://model/m1/tree")
                    tree_json = json.loads(tree_read.contents[0].text)
                    self.assertTrue(tree_json["ok"])
                    self.assertEqual(tree_json["data"]["name"], "m1")

                    # Eval + save_csv + plot export (including return_image=True)
                    csv_out = tmp_path / "T.csv"
                    ev = _parse_tool_json(
                        await session.call_tool("comsol_results_evaluate", {"name": "m1", "expression": "T", "unit": "K", "save_csv": str(csv_out)})
                    )
                    self.assertTrue(ev["ok"])
                    self.assertTrue(csv_out.exists())
                    self.assertTrue(ev["data"]["result"]["truncated"])

                    png_out = tmp_path / "plot.png"
                    plt_res = await session.call_tool(
                        "comsol_results_plot_export",
                        {"name": "m1", "output_path": str(png_out), "expr": "T", "return_image": True},
                    )
                    plt_json = _parse_tool_json(plt_res)
                    self.assertTrue(plt_json["ok"])
                    self.assertTrue(png_out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                    self.assertTrue(any(getattr(b, "type", None) == "image" for b in plt_res.content))

                    # API invoke allowed & security denylist
                    api_ok = _parse_tool_json(
                        await session.call_tool(
                            "comsol_api_invoke",
                            {"name": "m1", "steps": [{"method": "param"}, {"method": "varnames"}]},
                        )
                    )
                    self.assertTrue(api_ok["ok"])
                    for forbidden in ("getClass", "getRuntime", "exec", "_secret"):
                        blocked = _parse_tool_json(
                            await session.call_tool(
                                "comsol_api_invoke",
                                {"name": "m1", "steps": [{"method": forbidden}]},
                            )
                        )
                        self.assertFalse(blocked["ok"])
                        self.assertEqual(blocked["error"]["code"], "E_API_BLOCKED")

                    # CSV physical gate pass & fail
                    good_csv = tmp_path / "good.csv"
                    with good_csv.open("w", newline="", encoding="utf-8") as fh:
                        w = csv.writer(fh)
                        w.writerow(["time_s", "min_nz", "min_quality"])
                        w.writerow([0.0, 0.85, 0.40])
                        w.writerow([0.1, 0.45, 0.25])
                    g_ok = _parse_tool_json(
                        await session.call_tool(
                            "comsol_check_csv_gate",
                            {
                                "csv_path": str(good_csv),
                                "rules": {"min_rows": 2, "columns": {"min_nz": {"min_ge": 0.20}, "min_quality": {"min_ge": 0.05}}},
                            },
                        )
                    )
                    self.assertTrue(g_ok["ok"])
                    self.assertTrue(g_ok["data"]["passed"])

                    bad_csv = tmp_path / "bad.csv"
                    with bad_csv.open("w", newline="", encoding="utf-8") as fh:
                        w = csv.writer(fh)
                        w.writerow(["time_s", "min_nz", "min_quality"])
                        w.writerow([0.0, 0.85, 0.40])
                        w.writerow([0.1, -0.10, 0.01])
                    g_bad = _parse_tool_json(
                        await session.call_tool(
                            "comsol_check_csv_gate",
                            {
                                "csv_path": str(bad_csv),
                                "rules": {"min_rows": 2, "columns": {"min_nz": {"min_ge": 0.20}, "min_quality": {"min_ge": 0.05}}},
                            },
                        )
                    )
                    self.assertTrue(g_bad["ok"])
                    self.assertFalse(g_bad["data"]["passed"])

                    # Stop session cleanly
                    stop = _parse_tool_json(await session.call_tool("comsol_session_stop", {}))
                    self.assertTrue(stop["ok"])


if __name__ == "__main__":
    unittest.main()
