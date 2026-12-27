"""End-to-end live COMSOL 6.4 v2.0 verification over MCP JSON-RPC Stdio (--cores 1)."""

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


class TestLiveComsol64V2Superhuman(unittest.TestCase):
    def test_v2_superhuman_pipeline(self) -> None:
        before_pids = _list_mphservers()
        asyncio.run(self._run_async())
        after_pids = _list_mphservers()
        leaked = after_pids - before_pids
        self.assertEqual(leaked, set(), f"Leaked COMSOL mphserver PIDs: {leaked}")

    async def _run_async(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            params = StdioServerParameters(
                command=SERVER_BIN,
                args=[
                    "--transport",
                    "stdio",
                    "--backend",
                    "live",
                    "--cores",
                    "1",
                    "--jobs-dir",
                    str(out_dir / "jobs"),
                    "--manuals-db",
                    str(out_dir / "manuals.sqlite3"),
                ],
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    # 1. Official PDF manuals discovery & FTS5 auto-index search
                    mlist = _parse_tool_json(await session.call_tool("comsol_manual_list", {}))
                    self.assertTrue(mlist["ok"], mlist)
                    self.assertGreaterEqual(mlist["data"]["total_pdfs"], 90, mlist)

                    msearch = _parse_tool_json(
                        await session.call_tool("comsol_manual_search", {"query": "getAllowedPropertyValues", "max_hits": 3})
                    )
                    self.assertTrue(msearch["ok"], msearch)
                    self.assertGreaterEqual(msearch["data"]["hit_count"], 1, msearch)
                    print(
                        f"\n[LIVE V2] Manuals: {mlist['data']['total_pdfs']} PDFs across {mlist['data']['total_modules']} modules; "
                        f"FTS5 hit page={msearch['data']['hits'][0]['page']} ({msearch['data']['hits'][0]['manual']})",
                        flush=True,
                    )

                    # 2. Build parameterized 3D copper heat conduction blueprint
                    bp = _parse_tool_json(
                        await session.call_tool(
                            "comsol_blueprint_build",
                            {"blueprint_id": "heat_conduction_3d", "model_name": "v2_copper", "overrides": {"hauto": 7}},
                        )
                    )
                    self.assertTrue(bp["ok"], bp)
                    self.assertTrue(bp["data"]["validation"]["passed"], bp)
                    expected_q = bp["data"]["analytical_reference"]["expected_Q_W"]
                    self.assertAlmostEqual(expected_q, 640.0, delta=0.1)

                    # 3. Runtime node schema introspection (locale-independent Java tag path)
                    schema = _parse_tool_json(
                        await session.call_tool("comsol_node_schema", {"name": "v2_copper", "node_path": "comp1/physics/ht/temp_cold"})
                    )
                    self.assertTrue(schema["ok"], schema)
                    self.assertGreater(schema["data"]["properties_count"], 0, schema)
                    self.assertIn("T0", schema["data"]["properties"])
                    print(
                        f"[LIVE V2] node_schema comp1/physics/ht/temp_cold: {schema['data']['properties_count']} props, "
                        f"T0={schema['data']['properties']['T0']['value']}",
                        flush=True,
                    )

                    # 4. Named spatial Box selections, variable, nonlocal integration coupling
                    sel_c = _parse_tool_json(
                        await session.call_tool(
                            "comsol_selection_create",
                            {
                                "name": "v2_copper",
                                "sel_tag": "sel_cold",
                                "sel_type": "Box",
                                "dim": 2,
                                "properties": {"xmin": "-1e-6", "xmax": "1e-6", "condition": "inside"},
                            },
                        )
                    )
                    self.assertTrue(sel_c["ok"], sel_c)
                    self.assertEqual(sel_c["data"]["count"], 1, sel_c)

                    sel_h = _parse_tool_json(
                        await session.call_tool(
                            "comsol_selection_create",
                            {
                                "name": "v2_copper",
                                "sel_tag": "sel_hot",
                                "sel_type": "Box",
                                "dim": 2,
                                "properties": {"xmin": "0.1-1e-6", "xmax": "0.1+1e-6", "condition": "inside"},
                            },
                        )
                    )
                    self.assertTrue(sel_h["ok"], sel_h)
                    self.assertEqual(sel_h["data"]["count"], 1, sel_h)

                    var = _parse_tool_json(
                        await session.call_tool(
                            "comsol_variable_set",
                            {"name": "v2_copper", "var_tag": "var1", "variables": {"q_expected": "400[W/(m*K)]*(T_hot-T_cold)/Lx"}},
                        )
                    )
                    self.assertTrue(var["ok"], var)

                    cpl = _parse_tool_json(
                        await session.call_tool(
                            "comsol_coupling_create",
                            {"name": "v2_copper", "op_tag": "intop_hot", "op_type": "Integration", "dim": 2, "selection": "sel_hot"},
                        )
                    )
                    self.assertTrue(cpl["ok"], cpl)

                    # 5. Solver tuning & diagnostics
                    sc = _parse_tool_json(
                        await session.call_tool("comsol_solver_configure", {"name": "v2_copper", "study_tag": "std1", "linear_solver": "mumps", "rtol": "1e-5"})
                    )
                    self.assertTrue(sc["ok"], sc)
                    diag = _parse_tool_json(await session.call_tool("comsol_study_diagnose", {"name": "v2_copper", "study_tag": "std1"}))
                    self.assertTrue(diag["ok"], diag)
                    self.assertTrue(diag["data"]["healthy"], diag)

                    # 6. Automated 3-level mesh convergence study (Richardson + GCI)
                    gci_csv = out_dir / "gci.csv"
                    gci = _parse_tool_json(
                        await session.call_tool(
                            "comsol_mesh_convergence_study",
                            {
                                "name": "v2_copper",
                                "expression": "T",
                                "unit": "K",
                                "hauto_levels": [8, 7, 6],
                                "stat": "mean",
                                "save_csv": str(gci_csv),
                            },
                        )
                    )
                    self.assertTrue(gci["ok"], gci)
                    elems = [row["num_elements"] for row in gci["data"]["levels"]]
                    self.assertEqual(len(elems), 3)
                    self.assertTrue(elems[0] < elems[1] < elems[2], f"Expected monotonic refinement, got {elems}")
                    self.assertTrue(gci["data"]["gci"]["available"], gci)
                    print(
                        f"[LIVE V2] Mesh convergence elems={elems}, obs={[round(r['observable'], 3) for r in gci['data']['levels']]}, "
                        f"GCI={gci['data']['gci']}",
                        flush=True,
                    )

                    # 7. Physical conservation check via derived-value surface integrals (|Q| ≈ 640 W)
                    q_cold = _parse_tool_json(
                        await session.call_tool(
                            "comsol_results_derived_value",
                            {
                                "name": "v2_copper",
                                "num_tag": "int_q_cold",
                                "num_type": "IntSurface",
                                "expression": "ht.ntflux",
                                "unit": "W",
                                "dim": 2,
                                "selection": "sel_cold",
                            },
                        )
                    )
                    self.assertTrue(q_cold["ok"], q_cold)
                    q_hot = _parse_tool_json(
                        await session.call_tool(
                            "comsol_results_derived_value",
                            {
                                "name": "v2_copper",
                                "num_tag": "int_q_hot",
                                "num_type": "IntSurface",
                                "expression": "ht.ntflux",
                                "unit": "W",
                                "dim": 2,
                                "selection": "sel_hot",
                            },
                        )
                    )
                    self.assertTrue(q_hot["ok"], q_hot)
                    qc = q_cold["data"]["scalar_value"]
                    qh = q_hot["data"]["scalar_value"]
                    self.assertIsNotNone(qc)
                    self.assertIsNotNone(qh)
                    rel_err_hot = abs(abs(qh) - 640.0) / 640.0
                    balance_err = abs(abs(qc) - abs(qh)) / max(abs(qh), 1e-9)
                    print(f"[LIVE V2] Surface flux Q_cold={qc:.3f} W, Q_hot={qh:.3f} W (analytical=640.0 W, balance_err={balance_err*100:.4f}%)", flush=True)
                    self.assertLess(rel_err_hot, 0.02, f"Expected |Q_hot| ≈ 640 W, got {qh}")
                    self.assertLess(balance_err, 0.02, f"Heat balance violated: cold={qc}, hot={qh}")

                    # 8. CutLine3D dataset
                    ds = _parse_tool_json(
                        await session.call_tool(
                            "comsol_dataset_create",
                            {
                                "name": "v2_copper",
                                "dataset_tag": "cln_center",
                                "dataset_type": "CutLine3D",
                                "properties": {"genpoints": [["0", "0.02", "0.02"], ["0.1", "0.02", "0.02"]]},
                            },
                        )
                    )
                    self.assertTrue(ds["ok"], ds)

                    # 9. Multi-view visual QA (mesh quality + temperature field)
                    vis = _parse_tool_json(
                        await session.call_tool(
                            "comsol_visual_inspect",
                            {
                                "name": "v2_copper",
                                "output_dir": str(out_dir / "vis"),
                                "targets": ["mesh", "field"],
                                "expr": "T",
                                "views": ["iso", "xy"],
                                "width": 640,
                                "height": 480,
                            },
                        )
                    )
                    self.assertTrue(vis["ok"], vis)
                    self.assertEqual(vis["data"]["count"], 4, vis)
                    for img in vis["data"]["images"]:
                        p = Path(img["path"])
                        self.assertTrue(p.exists())
                        self.assertGreater(p.stat().st_size, 4000, f"PNG too small: {img}")
                        self.assertTrue(p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                    labels = [f"{Path(x['path']).name}({x['bytes']}B)" for x in vis["data"]["images"]]
                    print(f"[LIVE V2] visual_inspect exported 4 PNGs: {labels}", flush=True)

                    # 10. Model-as-Code Java diff
                    base_java = out_dir / "v2_copper_base.java"
                    s_j = _parse_tool_json(
                        await session.call_tool("comsol_model_save", {"name": "v2_copper", "path": str(base_java), "format": "java"})
                    )
                    self.assertTrue(s_j["ok"], s_j)
                    await session.call_tool("comsol_param_set", {"name": "v2_copper", "params": {"T_hot": "425[K]"}})
                    diff = _parse_tool_json(
                        await session.call_tool("comsol_model_diff", {"name": "v2_copper", "baseline_java_path": str(base_java)})
                    )
                    self.assertTrue(diff["ok"], diff)
                    self.assertTrue(diff["data"]["changed"], diff)
                    self.assertIn("425[K]", diff["data"]["unified_diff"])
                    print(f"[LIVE V2] model_diff: +{diff['data']['added_lines']}/-{diff['data']['removed_lines']} lines", flush=True)

                    stop = _parse_tool_json(await session.call_tool("comsol_session_stop", {}))
                    self.assertTrue(stop["ok"], stop)


if __name__ == "__main__":
    unittest.main()
