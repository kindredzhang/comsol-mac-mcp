# COMSOL 6.4 控制面拆解与 Agent MCP 生态调研

> 调研与实测时间：2026-12-27  
> 本机环境：macOS Apple Silicon (`macarm64`) · COMSOL Multiphysics `6.4.0.293` · Python `3.12` · `mcp 2.4.0` · `mph 1.4.0` · `jpype1 1.8.1`

---

## 一、COMSOL 接入 Agent MCP 的生态现状（核实结论）

| 生态维度 | 现状 | 与本机 COMSOL 6.4 的关系 |
|---|---|---|
| **官方原生 MCP** | COMSOL 在 **v2027**（2026 年底发布）才正式内置 `COMSOL MCP Server`（Windows 上为 `comsolmcpserver.exe`，macOS/Linux 随主程序集成），允许外部 Agent 通过客户端–服务端模式驱动统一 API。 | **COMSOL 6.3 / 6.4 / 6.5 均无官方原生 MCP Server**。本机 `/Applications/COMSOL64/Multiphysics/plugins` 中未见 `mcp` / `chatbot` / `llm` / `openai` 插件。 |
| **社区开源 MCP** | 存在社区项目（如 `wjc9011/COMSOL_Multiphysics_MCP`、`777gegewu/comsol-mcp`），主要通过 Python `mph` 或桌面 Java Shell 封装几何/物理/网格/求解/RAG 工具。 | 社区仓库多依赖 `mcp 1.x`（`FastMCP`），且普遍缺少：1) `mcp 2.x`（`MCPServer`）兼容；2) 单线程 JVM 亲和力调度；3) 非阻塞 `comsol compile` / `comsol batch` 作业引擎；4) 物理/网格/ALE 质量硬门槛。 |
| **本实现定位** | `comsol-mac-mcp`（`pyproject.toml` + `.venv`，依赖 `mcp 2.4.0`、`mph 1.4.0`、`jpype1 1.8.1`、`numpy 2.5.5`）。 | 基于本地公开接口实现完整的 Agent MCP 仿真协议与可运行服务，无需额外升级至 v2027。 |

---

## 二、关于 `rea` 技能的说明与合规拆解边界

1. **本地状态**：经检索 `~/.gemini`、`~/.agents`、`~/.claude`、`~/.codex` 以及 `PATH`，**本机未安装 `rea`（Reverse Engineer Anything）技能或 `rea-agents` CLI**。
2. **为何不反编译二进制**：`rea` 主要用于剖析没有源码或文档的黑盒闭源程序。COMSOL 6.4 已完整提供官方文档化的公开控制面（CLI、RMI 服务端、Java Model API、PDF 手册），且合规边界严格禁止绕过许可证/DRM 或反编译闭源内部组件。
3. **本报告采用的方法**：沿用 REA 的**“证据驱动控制面拆解”（Evidence-Driven Control-Surface Dissection）**思路——逐项以本机真实文件路径、CLI 帮助输出、JAR 清单、Python `mph`/`mcp` 运行时自省与实测连通结果作为证据，建立四层控制面映射，再据此设计 MCP 协议。

---

## 三、COMSOL 6.4 四层公开控制面拆解（附本机实测证据）

```mermaid
flowchart TB
    L4["Layer 4: Python 桥接与 MCP SDK 层\nMPh 1.4.0 (JPype 1.8.1) + MCP 2.4.0 (MCPServer)"]
    L3["Layer 3: 官方 Java Model API 层\ncom.comsol.model_* / clientapi / methodexec JAR"]
    L2["Layer 2: Client-Server RMI 会话层\ncomsol mphserver (multi='on') + comsol mphclient -port <P>"]
    L1["Layer 1: CLI 与无头批处理层\ncomsol batch / compile / -np / -3drend sw"]
    L4 --> L3 --> L2 --> L1
```

### Layer 1：CLI 与无头批处理控制面

- **实测路径**：`/Applications/COMSOL64/Multiphysics/bin/comsol`（版本输出：`COMSOL Multiphysics 6.4.0.293`）
- **核心子命令与关键开关**（取自 `comsol -h` 与子命令 `-h`）：
  - `comsol compile [-classpathadd <path>] <Model.java>`：将 Java 模型源文件编译为 `.class` 字节码。
  - `comsol -np <N> -3drend <ogl|sw> batch -inputfile <file.class|.mph> [-outputfile <out>] [-nosave] [-study <tag>] [-pname <p>] [-plist <v>] -batchlog <log>`：无头批处理求解器，支持 Apple Silicon 软件渲染 `-3drend sw`（避免无桌面上下文时 OpenGL 崩溃）。
  - `comsol mphserver` / `comsol mphclient -port <port>`：服务端与可并行挂载的桌面 GUI 客户端。
  - 其他选项：`-autosave off`、`-alloc`、`-blas <armpl|veclib|openblas>`、`-keeplicenses`、`-tmpdir`。
- **关键工程约束**：重型三维瞬态/ALE 求解不应阻塞 MCP 单次同步调用，必须封装为异步子进程作业（`comsol_batch_compile` / `comsol_batch_start` / `comsol_batch_status` / `comsol_batch_log` / `comsol_batch_cancel`）。

### Layer 2：Client–Server RMI 会话控制面

- **MPh 自动探测输出（实测）**：
  - `root`: `/Applications/COMSOL64/multiphysics`
  - `jvm`: `/Applications/COMSOL64/multiphysics/java/macarm64/jre/Contents/Home/lib/server/libjvm.dylib`
  - `server`: `['/Applications/COMSOL64/multiphysics/bin/macarm64/comsol', 'mphserver']`
- **实测连通指标**：`mph.start(cores=2)` 在 **7.43 秒** 内完成启动与握手，识别出 **46 个已授权模块**（含 `Comsol core`, `AC/DC`, `Acoustics`, `CFD`, `Design`, `CAD Import`, `Battery Design` 等）。
- **人机协同关键能力**：启动 `mph.Server(multi='on', ...)` 后，AI Agent 与工程师的桌面 GUI 可同时通过 `comsol mphclient -port <port>` 连接到同一服务端实例，实现“Agent 建模/调参/求解，人实时审阅模型树与图形”。
- **避坑点**：若 `multi='off'`，一旦 Client 断开 Server 会立即退出；反之由 Server 所有者显式调用 `client.disconnect()` + `server.stop()` 可彻底清理后台 JVM 进程。

### Layer 3：官方 Java Model API 与文档资源控制面

- **关键 API 插件**（`/Applications/COMSOL64/Multiphysics/plugins/`）：
  - `com.comsol.api_1.0.0.jar`、`com.comsol.applapi_1.0.0.jar`、`com.comsol.clientapi_1.0.0.jar`
  - `com.comsol.model_1.0.0.jar`、`com.comsol.model.edit_1.0.0.jar`
  - `com.comsol.methodexec_1.0.0.jar`、`com.comsol.methodexecmph_1.0.0.jar`
  - `com.comsol.graphicsserver_1.0.0.jar`、`com.comsol.webbridge_1.0.0.jar`
- **实测对象类型**：`model.java.getClass().getName()` 返回 `com.comsol.clientapi.impl.ModelClient`。
- **关键本地参考手册**（`/Applications/COMSOL64/Multiphysics/doc/pdf/COMSOL_Multiphysics/`）：共 **14 份**官方 PDF，包括 `COMSOL_ProgrammingReferenceManual.pdf`、`COMSOL_ReferenceManual.pdf`、`COMSOL_PostprocessingAndVisualization.pdf`、`ApplicationProgrammingGuide.pdf` 等。
- **Agent 适配策略**：
  - 高频建模/网格/求解/后处理提供**强类型高层工具**，并以 `box_selection` 自动创建 `BoxSelection` 节点来替代极易出错的人工面编号猜测。
  - 其余 40+ 专业物理模块的边缘 API 通过**受限安全链式反射工具 `comsol_api_invoke`** 统一开放，起点锁定为 `model.java`、中间对象限定在 `com.comsol.*` 包前缀、黑名单拦截所有 JVM 反射/进程执行方法。

### Layer 4：Python `mph 1.4.0` 与 `mcp 2.4.0` 契约控制面

- **`mcp 2.4.0` 重大变更（实测踩坑）**：
  - `mcp.server.fastmcp.FastMCP` **已移除**，导入会直接报 `ModuleNotFoundError`。
  - 必须改用 `from mcp.server.mcpserver import MCPServer, Context, Image` 以及 `from mcp.types import ToolAnnotations`。
  - `ToolAnnotations` 字段为 `read_only_hint` / `destructive_hint` / `idempotent_hint` / `open_world_hint` / `title`。
  - Streamable HTTP 入口为 `MCPServer.run_streamable_http_async(host=..., port=..., streamable_http_path="/mcp")`。
- **`mph 1.4.0` 线程亲和力约束（实测确认）**：
  - `mph.session.start()` 源码显式检查 `threading.current_thread()`，跨线程访问直接抛出 `RuntimeError('Cannot access client instance from different thread.')`。
  - 因此 MCP 异步事件循环与 JPype/MPh 调用之间必须隔离出一条**专用单线程执行器** `SingleThreadJVMWorker`（`ThreadPoolExecutor(max_workers=1, thread_name_prefix="comsol-jvm")`）。
- **Stdio JSON-RPC 纯净度约束**：
  - MCP Stdio 传输使用 `stdout` 传输 JSON-RPC 帧；服务端所有日志必须严格走 `stderr`，禁止任何库代码 `print()`。

---

## 四、控制面到协议层的映射总结

| 拆解发现的问题 | 协议设计对应解法（见 `02_COMSOL_Agent_MCP协议规范_v1.0.md`） |
|---|---|
| COMSOL 6.4 无官方 MCP Server | 自建 `comsol-simulation-mcp` v1.0 协议与 `mcp 2.4.0` 服务端 |
| JPype / MPh 强制单线程亲和 | `SingleThreadJVMWorker` 全局串行化全部 Live JVM 调用 |
| 边界/域 ID 编号不稳定，Agent 易填错 | `comsol_physics_feature_add` 内置 `box_selection` 自动建盒选并回传命中实体数 |
| 大型场数据易撑爆 LLM 上下文 | `to_jsonable` 自动汇总统计（`min/max/mean/std/shape/size`）并截断，支持 `save_csv` 落盘 |
| 长时三维/ALE 求解会阻塞会话 | 异步 `comsol compile` + `comsol batch` 作业管理器（持久化 `job.json` 与日志） |
| 静默失败/网格反转/能量不守恒风险 | 内置 `comsol_model_validate` 与 `comsol_check_csv_gate` 硬门槛 |
| 46 个授权模块无法逐一穷举封装 | `comsol_api_invoke` 受限安全 Java 链式调用，覆盖 100% 公开模型 API |
| 无许可证 CI 与单元测试需求 | `LiveComsolBackend` + `MockComsolBackend` 双后端严格同构 |
| Apple Silicon (`macarm64`) 默认直接求解器报 `不支持 PARDISO` | `study_solve` 自动将 `Direct` 节点 `pardiso` 切换为 `mumps`（实测 `problems == []`） |
| JPype 下 `ExportFeatureClient.set(String, int)` 与 `boolean` 重载歧义 | `_java_set_property` 显式装箱为 `jpype.JInt` / `jpype.JBoolean` / `jpype.JDouble`（实测无头 PNG 导出通过） |
