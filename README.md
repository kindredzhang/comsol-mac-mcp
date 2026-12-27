# comsol-mac-mcp

**MCP 2.4 Server & Agent Simulation Protocol for COMSOL Multiphysics 6.x on macOS (Apple Silicon).**

面向 AI Agent 的 **COMSOL Multiphysics 6.x（macOS Apple Silicon）** 建模、求解、可视化、异步批处理与物理/网格门槛校验 MCP 协议与参考实现（基于 `mcp 2.4.0` + `mph 1.4.0`）。

> Official native `COMSOL MCP Server` was introduced starting in **COMSOL Multiphysics v2027**. This open-source project brings a standardized, `mcp 2.x`-native Agent simulation protocol to **COMSOL 6.x** installations using only documented official interfaces (CLI, Client–Server RMI, Java Model API, and MPh).

---

## Highlights / 核心特性

- **Full MCP 2.4 Protocol Surface**: **37 Tools**, **7 Resources** (4 static + 3 URI templates), and **3 Workflow Prompts** using `mcp.server.mcpserver.MCPServer` (compatible with `mcp>=2.0.0`, no legacy `FastMCP`).
- **Single-Thread JVM Affinity**: Dedicated `SingleThreadJVMWorker` serializes all MPh/JPype calls onto one OS thread, preventing `Cannot access client instance from different thread` crashes.
- **Apple Silicon (`macarm64`) Battle-Tested Fixes**:
  - Auto-switches unsupported default `PARDISO` direct solvers to **`MUMPS`** on macOS ARM64 (`problems == []`).
  - Explicit JPype scalar boxing (`JInt` / `JBoolean` / `JDouble`) prevents `ExportFeatureClient.set` overload ambiguity during headless `-3drend sw` PNG export.
- **Robust Agent Modeling (`box_selection`)**: Create boundary/domain conditions with spatial bounding boxes instead of fragile manual face-ID guessing.
- **Safe Universal Java API Bridge (`comsol_api_invoke`)**: Chained calls strictly rooted at `model.java`, restricted to `com.comsol.*` receivers with an explicit reflection/OS execution denylist — covers all licensed modules without arbitrary code execution.
- **Non-Blocking Batch Engine & Physical Gates**: Async `comsol compile` + `comsol batch` job tracking (`job.json`, logs, cancel) plus pure-Python `comsol_check_csv_gate` (`min_rows`, `no_nan`, `min_ge`, `max_le`, `abs_max_le`).
- **Human-in-the-Loop GUI Attach**: Defaults to `multi='on'`, exposing the exact `comsol mphclient -port <port>` command so engineers can inspect live models in COMSOL Desktop while the Agent drives the session.
- **Context-Window Protection**: Large `numpy` arrays are automatically summarized (`shape`, `dtype`, `size`, `min`, `max`, `mean`, `std`, bounded preview) with optional `save_csv`.
- **Dual Backends (`live` + `mock`)**: Deterministic zero-license `mock` mode enables CI and protocol integration testing without COMSOL installed.

---

## Architecture / 总体架构

```mermaid
flowchart LR
    A["AI Agent Client\n(Antigravity / Claude Code / Codex)"] -->|"MCP JSON-RPC\nstdio / streamable-http"| B["comsol-mcp (MCPServer 2.4)\n37 Tools · 7 Resources · 3 Prompts"]
    B --> C{"Backend"}
    C -->|"live"| D["SingleThreadJVMWorker\n(JVM thread affinity)"]
    C -->|"mock"| E["MockComsolBackend\n(zero-license CI)"]
    D --> F["MPh 1.4 + Safe Java Bridge"]
    F --> G["COMSOL 6.x mphserver\n(multi='on')"]
    G -.->|"comsol mphclient -port P"| H["COMSOL Desktop GUI"]
    B --> I["BatchJobManager\nasync comsol compile / batch"]
    I --> J["COMSOL CLI\n(-np N -3drend sw)"]
    I --> K["comsol_check_csv_gate"]
```

---

## Quick Start / 快速上手

### 1. Install

```bash
git clone https://github.com/liuli-cc/comsol-mac-mcp.git
cd comsol-mac-mcp

# Recommended with uv (or standard python3 -m venv .venv)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
chmod +x bin/comsol-mcp bin/comsol-ctl
```

### 2. Environment Check & Client Config

```bash
# Inspect local COMSOL installation, CLI, Python packages, and PDF manuals
./bin/comsol-ctl doctor

# Add --live to run a quick start/stop handshake against local COMSOL mphserver
./bin/comsol-ctl doctor --live

# Print ready-to-paste configs with your exact absolute path
./bin/comsol-ctl print-mcp-config --client all --backend live --cores 4
```

### 3. Run the 3D Copper Conduction Benchmark (Optional, requires COMSOL license)

```bash
./bin/comsol-ctl demo-heat --out-dir ./demo_heat_out --cores 2
```

### 4. Start MCP Server Manually

```bash
# Stdio transport (default, recommended for desktop/CLI agents)
./bin/comsol-mcp --transport stdio --backend live --cores 4

# Zero-license mock mode
./bin/comsol-mcp --transport stdio --backend mock

# Streamable HTTP transport (/mcp)
./bin/comsol-mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

---

## Client Configuration Templates / 客户端接入模板

Templates live under [`config/`](config/) — replace `/path/to/comsol-mac-mcp` with your clone path (or run `./bin/comsol-ctl print-mcp-config`):

- Antigravity (`~/.gemini/config/mcp_config.json`): [`config/antigravity_mcp_config.json`](config/antigravity_mcp_config.json)
- Claude Code: [`config/claude_code_mcp.json`](config/claude_code_mcp.json)
- Codex (`~/.codex/config.toml`): [`config/codex_mcp.toml`](config/codex_mcp.toml)

### Example Agent Prompt

> Using the `comsol` MCP and following `comsol_simulate_workflow`, build a `0.1 × 0.04 × 0.04 m` 3D copper steady-state heat conduction model (`300 K` at `x=0`, `400 K` at `x=0.1` via `box_selection`), validate before solving, check temperature bounds, export a PNG plot plus `.mph`/`.java` files, and call `comsol_session_stop` when done.

---

## Documentation / 文档

- Control-surface dissection & ecosystem analysis (ZH): [`docs/01_COMSOL64_控制面拆解与生态调研.md`](docs/01_COMSOL64_控制面拆解与生态调研.md)
- Formal `comsol-simulation-mcp` v1.0.0 protocol specification (ZH): [`docs/02_COMSOL_Agent_MCP协议规范_v1.0.md`](docs/02_COMSOL_Agent_MCP协议规范_v1.0.md)

---

## Testing / 验证测试

```bash
# Zero-license MCP 2.4 Stdio protocol verification (runs in CI on macOS & Ubuntu)
python -m unittest tests/test_protocol_mock.py -v

# Live COMSOL 6.4.0.293 end-to-end verification (requires local licensed COMSOL)
# Validates: 3D heat conduction (T_min≈300 K, T_max≈400 K, T_mean≈350 K),
#            headless PNG export, .mph/.java save, comsol compile, E_API_BLOCKED,
#            and zero leaked mphserver processes.
python -m unittest tests/test_live_comsol64.py -v
```

Verified locally on macOS Apple Silicon (`Darwin arm64`), Python `3.12.14`, COMSOL Multiphysics `6.4.0.293` (46 licensed modules), `mcp 2.4.0`, `mph 1.4.0`.

---

## Compliance & License / 合规与许可

- **License**: [MIT License](LICENSE) — `Copyright (c) 2026 liuli-cc`.
- **No DRM / License Bypass**: `live` mode requires a valid, legally licensed local installation of COMSOL Multiphysics. This project interacts solely with documented public COMSOL interfaces (CLI, Client–Server RMI, Java Model API, and MPh) and never modifies, proxies, or bypasses license or DRM mechanisms.
- **Trademarks**: COMSOL and COMSOL Multiphysics are trademarks or registered trademarks of COMSOL AB. This project is an independent community tool not affiliated with or endorsed by COMSOL AB.
