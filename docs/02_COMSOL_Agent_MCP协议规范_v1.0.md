# COMSOL Agent 仿真 MCP 协议规范（v1.0.0 — 历史存档）

> **注意**：本规范已升级至 [v2.0.0（59 Tools · 9 Resources · 5 Prompts）](02_COMSOL_Agent_MCP协议规范_v2.0.md)。本文保留作为 v1.0 历史参考。

- **协议名称**：`comsol-simulation-mcp`
- **协议版本**：`1.0.0`
- **参考实现版本**：`comsol-autonomous 0.2.0`（基于 Python `mcp 2.4.0` + `mph 1.4.0`）
- **目标平台**：COMSOL Multiphysics 6.x（已在 macOS Apple Silicon `6.4.0.293` 实测通过），同时兼容零许可证 `mock` 后端。

---

## 一、总体架构与传输模式

```mermaid
flowchart LR
    A["AI Agent 客户端\n(Antigravity / Claude / Codex / 自定义 Agent)"] -->|"MCP JSON-RPC\nstdio 或 streamable-http (/mcp)"| B["comsol-mcp (MCPServer 2.4)\n37 Tools · 7 Resources · 3 Prompts"]
    B --> C{"Backend 模式"}
    C -->|"live"| D["SingleThreadJVMWorker\n(单线程亲和调度)"]
    C -->|"mock"| E["MockComsolBackend\n(内存确定性仿真)"]
    D --> F["MPh 1.4.0 Client\n+ 安全 Java 链式桥"]
    F --> G["COMSOL 6.4 mphserver\n(multi='on')"]
    G -.->|"comsol mphclient -port P"| H["工程师桌面 GUI\n(人机协同只读/接管)"]
    B --> I["BatchJobManager\n异步 comsol compile / batch"]
    I --> J["COMSOL CLI\n(-np N -3drend sw)"]
    I --> K["CSV 物理/网格硬门槛\ncomsol_check_csv_gate"]
```

### 1.1 支持的传输协议
1. **Stdio（默认，推荐本地 Agent）**：`comsol-mcp --transport stdio --backend live --cores 4`
   - 所有日志严格输出至 `stderr`，确保 `stdout` JSON-RPC 帧纯净。
2. **Streamable HTTP（远程或共享工作站）**：`comsol-mcp --transport streamable-http --host 127.0.0.1 --port 8000`
   - 端点路径：`/mcp`。

### 1.2 生命周期与并发契约
- **懒启动（Lazy Start）**：Server 启动阶段不占用 COMSOL 许可证或启动 JVM；仅在首次调用 `comsol_session_start` 或模型操作工具时启动本地 `comsol mphserver`。
- **单线程 JVM 亲和**：所有 `LiveComsolBackend` 操作必须经过 `SingleThreadJVMWorker`（`ThreadPoolExecutor(max_workers=1)`）。
- **异步批处理隔离**：`comsol_batch_compile` 与 `comsol_batch_start` 通过 `asyncio.create_subprocess_exec` 在独立进程执行，绝不阻塞 JVM 交互线程。
- **人机协同**：默认以 `multi='on'` 启动服务端，`comsol_session_status` 返回可直接执行的 `comsol mphclient -port <port>` 命令。

---

## 二、统一响应信封与错误码规范

### 2.1 成功信封
```json
{
  "ok": true,
  "protocol": "comsol-simulation-mcp",
  "protocol_version": "1.0.0",
  "data": {}
}
```
可选字段：`warnings`（字符串列表）、`meta`（附加上下文）。

### 2.2 错误信封
```json
{
  "ok": false,
  "protocol": "comsol-simulation-mcp",
  "protocol_version": "1.0.0",
  "error": {
    "code": "E_MODEL_NOT_FOUND",
    "message": "Model 'foo' is not loaded.",
    "hint": "Call comsol_model_list to inspect loaded models or comsol_model_create first."
  }
}
```

### 2.3 标准错误码表（15 个）

| 错误码 | 含义 | 典型恢复建议 |
|---|---|---|
| `E_BACKEND_UNAVAILABLE` | 未发现 COMSOL 安装、`comsol` CLI 或 `mph` 依赖 | 改用 `--backend mock` 或检查 `COMSOL_BIN` |
| `E_SESSION_NOT_STARTED` | 需要活动会话但尚未建立 | 调用 `comsol_session_start` 或 `comsol_session_attach` |
| `E_MODEL_NOT_FOUND` | 指定模型未加载 | 先调用 `comsol_model_list` / `comsol_model_create` / `comsol_model_load` |
| `E_MODEL_ALREADY_EXISTS` | 创建模型时名称冲突 | 换用新名称或先 `comsol_model_remove` |
| `E_NODE_NOT_FOUND` | 节点路径不存在 | 先查阅 `comsol_model_tree` |
| `E_INVALID_API_CHAIN` | `comsol_api_invoke` 参数或方法链非法/返回 null | 校验方法名、参数个数及数组类型 |
| `E_API_BLOCKED` | 命中反射/系统命令黑名单或越界非 `com.comsol.*` 对象 | 仅在 `model.java` 的 `com.comsol.*` 对象树上调用 |
| `E_SOLVE_FAILED` | 求解器报错 | 调用 `comsol_model_validate` 与 `comsol_diagnose_convergence` 提示词排查 |
| `E_CONVERGENCE_OR_MESH_GATE` | 未通过收敛性/网格质量/物理门槛 | 加密网格、平滑非光滑函数或调整容差 |
| `E_EVAL_FAILED` | 表达式求值失败 | 确认已求解且物理场变量名正确 |
| `E_EXPORT_FAILED` | 图像或数据导出失败（含 PNG 签名校验失败） | 检查表达式、数据集与目标目录权限 |
| `E_JOB_NOT_FOUND` | 找不到指定 `job_id` | 调用 `comsol_batch_list` 查询 |
| `E_COMPILE_FAILED` | `comsol compile` 超时或失败 | 检查 Java 源码语法与类路径 |
| `E_PATH_SECURITY` | 路径含 NUL 字节或越出 `COMSOL_MCP_ALLOWED_DIRS` | 使用白名单允许目录内的路径 |
| `E_INVALID_ARGUMENT` | 参数格式或取值非法 | 参照工具 Schema 修正 |

---

## 三、上下文窗口保护协议

大型有限元数组若直接序列化，会瞬间耗尽 LLM 上下文。协议强制 `to_jsonable(obj, max_array_items=64)`：
- `numpy.ndarray` 自动输出：
  ```json
  {
    "_type": "ndarray",
    "shape": [101],
    "dtype": "float64",
    "size": 101,
    "min": 300.0,
    "max": 400.0,
    "mean": 350.0,
    "std": 29.15,
    "truncated": true,
    "values": [300.0, "..."]
  }
  ```
- 需要完整数组时，调用 `comsol_results_evaluate(..., save_csv=...)` 或 `comsol_results_export(...)` 落盘，Agent 只读取摘要统计与文件路径。

---

## 四、工具清单（37 个 Tools）

| 分组 | 工具名 | 注解 | 核心作用 |
|---|---|---|---|
| **会话与探测 (5)** | `comsol_discover` | 只读 | 探测本机 COMSOL 安装、CLI、Python 包、CPU 核数与 PDF 手册 |
| | `comsol_session_start` | 写入 | 启动本地 `mphserver` + `Client`（默认 `multi=True`, `renderer='sw'`） |
| | `comsol_session_attach` | 写入 | 挂载到已有的外部 `comsol mphserver`（`host`, `port`） |
| | `comsol_session_status` | 只读 | 返回会话状态、端口、`gui_attach_command`、模块数与已加载模型 |
| | `comsol_session_stop` | 破坏性 | 断开 Client 并安全关闭本服务拥有的 Server |
| **模型生命周期 (7)** | `comsol_model_create` | 写入 | 创建空模型（自动懒启动会话） |
| | `comsol_model_load` | 写入 | 加载 `.mph` 模型文件 |
| | `comsol_model_list` | 只读 | 列出当前会话加载的所有模型及组件/研究摘要 |
| | `comsol_model_save` | 写入 | 保存为 `.mph` / `.java` / `.m`（按扩展名自动识别） |
| | `comsol_model_remove` | 破坏性 | 从会话内存移除模型 |
| | `comsol_model_tree` | 只读 | 返回参数、组件、几何、材料、物理、网格、研究、结果、导出全览 |
| | `comsol_model_inspect` | 只读 | 检查指定节点路径的属性、子节点与问题消息 |
| **参数 (2)** | `comsol_param_set` | 写入 | 批量设置带单位全局参数及描述 |
| | `comsol_param_list` | 只读 | 列出参数表达式、SI 求值与描述 |
| **建模 (7)** | `comsol_component_create` | 写入 | 创建组件（1D/2D/3D）及对应 `geom`、`mesh` 容器 |
| | `comsol_geometry_add` | 写入 | 添加几何基元或外部 CAD/STL 导入特征 |
| | `comsol_geometry_boolean` | 写入 | 添加布尔运算（`Union`/`Difference`/`Intersection`/`Compose`） |
| | `comsol_geometry_build` | 写入 | 构建几何并返回域/边界/边/顶点数量 |
| | `comsol_material_create` | 写入 | 创建材料并写入 `propertyGroup('def')` 属性 |
| | `comsol_physics_add` | 写入 | 添加任意物理场接口（如 `HeatTransfer`, `LaminarFlow`, `SolidMechanics`） |
| | `comsol_physics_feature_add` | 写入 | 添加边界/域条件，支持 ID 列表、`all`、命名选择或 **`box_selection` 自动盒选** |
| **网格、研究与校验 (4)** | `comsol_mesh_build` | 写入 | 配置 `hauto`（1–9）或自定义 `hmax/hmin/hgrad`、自动创建生成器并返回质量统计 |
| | `comsol_study_create` | 写入 | 创建研究及求解步（`Stationary`/`Transient`/`Eigenfrequency`/`Frequency`/`Parametric`） |
| | `comsol_study_solve` | 写入 | 运行指定研究并返回耗时、解、数据集与问题列表 |
| | `comsol_model_validate` | 只读 | 求解前检查：问题消息、参数求值、物理场、网格质量阈值、研究存在性 |
| **后处理与导出 (3)** | `comsol_results_evaluate` | 只读 | 表达式求值，返回统计摘要 + 截断预览，可选 `save_csv` |
| | `comsol_results_plot_export` | 写入 | 创建/复用 PlotGroup 并导出 PNG（校验 PNG 魔数，可选返回 MCP `Image`） |
| | `comsol_results_export` | 写入 | 执行已有导出节点或临时创建 `Data` 节点导出 CSV/TXT |
| **通用安全桥与参考 (2)** | `comsol_api_invoke` | 写入 | 从 `model.java` 出发安全链式调用 `com.comsol.*` API，覆盖全部授权模块 |
| | `comsol_reference_lookup` | 只读 | 检索内置 COMSOL 6.4 标签参考库及本地 PDF 手册列表 |
| **异步批处理与门槛 (7)** | `comsol_batch_compile` | 写入 | 异步执行 `comsol compile`，返回 `.class` 路径与编译日志 |
| | `comsol_batch_start` | 写入 | 启动非阻塞 `comsol batch` 子进程并持久化 `job.json` |
| | `comsol_batch_status` | 只读 | 轮询任务状态、返回码、耗时与日志尾部 |
| | `comsol_batch_log` | 只读 | 读取 `batch.log`、`stdout.log`、`stderr.log` 尾部 |
| | `comsol_batch_cancel` | 破坏性 | 发送 `SIGTERM`（5 秒后 `SIGKILL`）终止批处理任务 |
| | `comsol_batch_list` | 只读 | 列出本次服务生命周期内跟踪的所有批处理任务 |
| | `comsol_check_csv_gate` | 只读 | 对 CSV 执行物理与网格硬门槛（`min_rows`, `no_nan`, `min_ge`, `max_le`, `abs_max_le`） |

---

## 五、资源清单（7 个 Resources）与提示模板（3 个 Prompts）

### 5.1 MCP Resources
- `comsol://status` — 当前会话状态 JSON
- `comsol://models` — 已加载模型清单 JSON
- `comsol://model/{name}/tree` — 指定模型结构树 JSON
- `comsol://model/{name}/parameters` — 指定模型参数表 JSON
- `comsol://model/{name}/problems` — 指定模型校验与问题报告 JSON
- `comsol://jobs` — 跟踪中的异步批处理作业清单 JSON
- `comsol://protocol/spec` — 本协议机器可读规范 JSON

### 5.2 MCP Prompts
- `comsol_simulate_workflow(goal, physics_domain="general")` — 端到端仿真标准作业流程
- `comsol_diagnose_convergence(model_name, error_summary="")` — 收敛失败与网格畸变系统排查清单
- `comsol_batch_java_workflow(java_path, cores=4)` — 编译 + 非阻塞批处理 + CSV 门槛验收流程

---

## 六、安全边界与 `comsol_api_invoke` 语法

### 6.1 链式调用格式
```json
{
  "name": "copper_heat",
  "steps": [
    {"method": "param", "args": []},
    {"method": "varnames", "args": []}
  ],
  "return_result": true
}
```
### 6.2 强制安全策略
1. **固定根节点**：仅允许从 `model.java` 开始。
2. **包前缀白名单**：每一次中间方法调用前，检查接收对象类名必须以 `com.comsol.` 开头；严禁穿透至 `java.lang.Class`、`java.lang.Runtime`、`java.io.File` 等非 COMSOL 类。
3. **方法黑名单**：拦截所有 `_` 开头方法及 `getClass`, `forName`, `getClassLoader`, `getRuntime`, `exec`, `exit`, `halt`, `load`, `loadLibrary`, `ProcessBuilder`, `setSecurityManager`, `newInstance`, `getDeclaredMethod(s)`, `getDeclaredField(s)`, `getDeclaredConstructor(s)`, `getMethod(s)`, `getField(s)`, `invoke`, `setAccessible`, `defineClass`, `getSystemClassLoader`, `getenv`, `getProperties`, `setProperty`。
4. **路径保护**：拒绝含 NUL 字节的路径；设置环境变量 `COMSOL_MCP_ALLOWED_DIRS`（冒号分隔）后强制限制所有读写路径位于允许目录树内。
5. **合规底线**：协议绝不修改、绕过或代理任何 COMSOL 许可证或 DRM 校验机制。
