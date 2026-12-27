# comsol-mac-mcp

**MCP 2.4 Server & v2.0 Agent Simulation Protocol for COMSOL Multiphysics 6.x on macOS (Apple Silicon).**

面向 AI Agent 的 **COMSOL Multiphysics 6.x（macOS Apple Silicon）** 高阶仿真 MCP 协议（`v2.0.0` / `server 0.3.0`）。核心目标不是模拟鼠标点 GUI，而是发挥 Agent 真正超越顶级人类建模手的工程优势：**零幻觉实时 Schema 自省、96 份官方 PDF 手册 FTS5 秒查、空间/逻辑选择器、自动 Richardson/GCI 网格无关性验证、全局守恒硬校验、多视角视觉 QA、高通量有界并发批处理与 Model-as-Code Java Diff**。

> Official native `COMSOL MCP Server` was introduced starting in **COMSOL Multiphysics v2027**. This open-source project brings a standardized, `mcp 2.x`-native Agent simulation protocol to **COMSOL 6.x** installations using only documented official interfaces (CLI, Client–Server RMI, Java Model API, and MPh).

---

## What's New in v2.0 (`server 0.3.0`)

- **59 MCP Tools · 9 Resources (6 static + 3 templates) · 5 Prompts · 20 Error Codes** (all using `mcp.server.mcpserver.MCPServer` for `mcp>=2.0.0`, no legacy `FastMCP`).
- **Live Node Schema Introspection (`comsol_node_schema`)**: Locale-independent Java tag-path lookup returning `properties`, `value_type`, `allowed_values`, `entry_keys`, and callable methods — zero property-name guessing even in non-English COMSOL locales.
- **SQLite FTS5 Search over Installed Official PDF Manuals (`comsol_manual_list` / `index` / `search`)**: Auto-discovers **96 official PDFs across 46 modules** and auto-indexes `COMSOL_ProgrammingReferenceManual.pdf` on first query with BM25 ranking and safe query sanitization.
- **Definitions, Selections, Materials & Multiphysics**: Named spatial/boolean selections (`Box`/`Ball`/`Cylinder`/`Disk`/`Adjacent`/`Union`/`Intersection`/`Difference`/`Complement`/`Explicit`), variables, functions, nonlocal couplings (`Integration`/`Average`/`Maximum`/`Minimum`), 15 SI material presets, and `Multiphysics` nodes.
- **Production Meshing & Solver Tuning**: `BndLayer` + `BndLayerProp`, local `Size`, `Distribution`, `Swept`, `Mapped`, `Refine`; `comsol_solver_configure` with `hasProperty` dynamic probing (`rtol`/`stol`/`dtech`/`maxiter`/`tstepsbdf`); self-healing `comsol_study_diagnose`; one-click `comsol_model_submit_batch`.
- **Automated Scientific Verification**:
  - `comsol_mesh_convergence_study`: coarse-to-fine solve with **Richardson extrapolation & Roache GCI ($F_s=1.25$)**.
  - `comsol_parametric_sweep_batch`: bounded-concurrency Cartesian `comsol batch` sweep with CSV physical gates.
  - `comsol_model_diff`: Model-as-Code `.java` unified diff against baseline files or loaded models.
- **Derived-Value Integrals, Datasets & Visual QA**: `CutPlane`/`CutLine3D`/`CutPoint3D`, `IntSurface`/`IntVolume`/`AvSurface`, and `comsol_visual_inspect` (mesh-quality & field PNGs, optional inline MCP `Image`).
- **6 Parameterized Starter Blueprints** (`comsol_blueprint_list` / `build`): `heat_conduction_3d`, `structural_cantilever_3d`, `laminar_channel_2d`, `thermo_mechanical_3d`, `electrostatics_capacitor_3d`, `acoustics_eigenmodes_3d`.
- **Apple Silicon (`macarm64`) Battle-Tested Fixes**:
  - Auto-switches unsupported default `PARDISO` direct solvers to **`MUMPS`**.
  - Explicit JPype 1D/2D array & scalar boxing (`JInt`, `JBoolean`, `JDouble`, `JArray(JString, 2)`) supporting properties like `CutLine3D.genpoints` and headless `-3drend sw` PNG exports.
- **Dual Backends (`live` + `mock`)**: Deterministic zero-license `mock` backend runs full CI across `ubuntu-latest` and `macos-latest`.

---

## Verified Live Benchmark (COMSOL 6.4.0.293, `macarm64`, `--cores 1`)

Verified via `tests/test_live_v2_superhuman.py` over real MCP JSON-RPC Stdio (`30.364s`, zero leaked `mphserver` PIDs):

- **Manuals FTS5**: `96` PDFs / `46` modules discovered; exact hit on `COMSOL_ProgrammingReferenceManual.pdf` page `33` for `getAllowedPropertyValues`.
- **Schema Introspection**: `comp1/physics/ht/temp_cold` returned `9` properties (`T0=T_cold`).
- **3-Level Mesh Convergence**: `elems=[111, 404, 676]`, `T_mean=[350.065, 350.057, 351.551] K`, `r21=1.1872`, `r32=1.5382`, `gci_fine_pct=0.530954%`.
- **Surface Heat Flux Conservation (`IntSurface(ht.ntflux)`)**: `Q_cold = 640.000 W`, `Q_hot = -640.000 W` (analytical `640.0 W`, **`balance_err = 0.0000%`**).
- **Datasets, Visual QA & Java Diff**: `CutLine3D` (`genpoints` 2D matrix), 4 valid PNGs exported (`mesh` 61 KB / `field` 52 KB), and `comsol_model_diff` caught `+5/-3` lines after changing `T_hot`. *(Note: headless `view("view1").camera()` presets may fall back to the same framing on some `macarm64` builds.)*

---

## Quick Start / 快速上手

```bash
git clone https://github.com/liuli-cc/comsol-mac-mcp.git
cd comsol-mac-mcp

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
chmod +x bin/comsol-mcp bin/comsol-ctl

# Environment & official manual inventory check
./bin/comsol-ctl doctor

# Optional: index core Programming Reference Manual (requires poppler/pdftotext)
./bin/comsol-ctl index-manuals --module COMSOL_Multiphysics --manual COMSOL_ProgrammingReferenceManual.pdf
./bin/comsol-ctl search-manuals "getAllowedPropertyValues"

# Print ready-to-paste client configs with your exact clone path
./bin/comsol-ctl print-mcp-config --client all --backend live --cores 4

# Run the MCP server
./bin/comsol-mcp --transport stdio --backend live --cores 4
# Or zero-license mock mode
./bin/comsol-mcp --transport stdio --backend mock
# Or Streamable HTTP (/mcp)
./bin/comsol-mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

Templates live under [`config/`](config/):
- Antigravity (`~/.gemini/config/mcp_config.json`): [`config/antigravity_mcp_config.json`](config/antigravity_mcp_config.json)
- Claude Code: [`config/claude_code_mcp.json`](config/claude_code_mcp.json)
- Codex (`~/.codex/config.toml`): [`config/codex_mcp.toml`](config/codex_mcp.toml)

---

## Documentation / 文档

- Control-surface dissection & ecosystem analysis (ZH): [`docs/01_COMSOL64_控制面拆解与生态调研.md`](docs/01_COMSOL64_控制面拆解与生态调研.md)
- **Formal v2.0.0 protocol specification (ZH, current)**: [`docs/02_COMSOL_Agent_MCP协议规范_v2.0.md`](docs/02_COMSOL_Agent_MCP协议规范_v2.0.md)
- v1.0.0 specification archive (ZH): [`docs/02_COMSOL_Agent_MCP协议规范_v1.0.md`](docs/02_COMSOL_Agent_MCP协议规范_v1.0.md)

---

## Testing / 验证测试

```bash
# Zero-license MCP 2.4 Stdio protocol + FTS5 unit suite (runs in CI on macOS & Ubuntu)
python -m unittest tests/test_protocol_mock.py -v

# Live COMSOL 6.x v2.0 end-to-end verification (single-core friendly: --cores 1)
python -m unittest tests/test_live_v2_superhuman.py -v

# Live COMSOL 6.x v1.0 regression test (incl. comsol compile & security denylist)
python -m unittest tests/test_live_comsol64.py -v
```

---

## Compliance & License / 合规与许可

- **License**: [MIT License](LICENSE) — `Copyright (c) 2026 liuli-cc`.
- **No DRM / License Bypass**: `live` mode requires a valid, legally licensed local installation of COMSOL Multiphysics. This project interacts solely with documented public COMSOL interfaces and never modifies, proxies, or bypasses license or DRM mechanisms.
- **Trademarks**: COMSOL and COMSOL Multiphysics are trademarks or registered trademarks of COMSOL AB. This project is an independent community tool not affiliated with or endorsed by COMSOL AB.
