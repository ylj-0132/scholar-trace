# ScholarTrace 的 DSH 全流程离线实验

正式入口对每个问题各自执行 Locator → Evidence，单问和多问都通过 `structured_output` 返回页码。下面的 Workflow 批次图描述对照实验。只有显式选择 Workflow 的实验组加载 `workflow-plugin.mjs`、Workflow PTC 和对应的 Node 运行时。

一次论文调查由一个 Master 根 Session 驱动。Master 请求 `audit_action`，实验插件校验动作后调用 DSH 官方 `spawn` 后端，等待独立子 Agent 的结果。Locator 收到页面索引，Evidence 收到所选页的文字和图片，Reflection 与 Synthesis 收到已有调查结果。Python 桥接程序复用单 Worker 原型的 PDF 读取函数。

```text
Master 根 Session
  ├─ audit_action READ_PAPER → Locator → Evidence → 首次 Reflection
  ├─ audit_action READ_PAPER_AND_REFLECT
  │  ├─ DSH Workflow → 两个 Locator → 两个 Evidence
  │  └─ 第二次 Reflection（读取本轮开始前的 findings）
  └─ audit_action DECIDE → Synthesis → 带 finding ID 的报告
```

在 `deep-research` 下运行，需要本地 LightMem PDF、历史 manifest、现有 Python 环境和官方 SDK 0.2.2rc2。

```powershell
$dshSdk = Join-Path $env:TEMP 'scholartrace-dsh-sdk-022rc2'
# 首次运行时安装
.venv/Scripts/python.exe -m pip install --target $dshSdk 'deepseek-harness-sdk==0.2.2rc2'
$env:PYTHONPATH = "$dshSdk;$PWD/src"
node --test variants/dsh-audit/test-policy.mjs
.venv/Scripts/python.exe -B variants/dsh-audit/offline.py
```

从终端打印的本地目录打开 `result.json`。每个 finding 带有证据子 Session、Locator 子 Session 和 PDF 页码。用 `sessions` 映射查找相应 JSONL。子 Session 的文件头保留 `parentSession`，`root-events.json` 合并重启前后的 Master 事件。运行器退出后重新读磁盘检查每条 Session 确实结束。产物在已忽略的 `data/local-dsh-audit/`，含论文文本和附件，仅供本地查看。

`evidence-trace.json` 从报告的 `source_ids` 出发，记录每条 finding 对应的 Locator、Evidence、PDF 页码和读页工具事件序号。插件在根 Session 记录 `DECIDE` 的工具结果后，通过官方 `traceSession()` 校验子 Session 关系，通过 `traceEvent()` 核对工具结果引用的调用序号。导出只读取已提交的事件，复用正常运行的模型请求。SDK 只路由内置斜杠命令，实验通过 Session 事件触发导出。 [Session Query](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/docs/subsystems/session-query.md) · [SDK 命令路由](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/packages/sdk/server/README.md)

实验使用真实 LightMem PDF 和脚本模型。由插件直接 `spawn` 的 Locator、Evidence、Reflection 和 Synthesis 分别选择 DSH preset。通过 Workflow 启动的 Locator 从任务 prompt 得到角色说明。DSH 在每次模型请求前用注册工具时提供的 `when` 条件决定公布和允许执行哪些工具。Master 只看到 `audit_action`，Evidence 可以使用 `read_evidence_pages` 和 `structured_output`，两个 Workflow Locator 各自只看到 `structured_output`，其余角色没有工具。读页授权绑定 Evidence 子 Session，在子任务结束时撤销。读页工具复用 Python 桥接程序，以 DSH 原生附件把图片和文字交给下一次模型请求。测试会模拟 Reflection 调用隐藏的调度工具，以及 Evidence 请求越界页码。

两问批次由插件调用官方 `workflowEngine.start()`。固定脚本以 `parallel()` 启动两个 `agent()`，调用上限为两个。每个 Locator 获得自己的问题和相同的页面索引。插件通过 `workflow/agent-start` 收集子 Session ID，在两个 Locator 返回后把页码交给对应分支。`result.json` 的 `locator_workflows` 记录完成轮次和 Workflow ID，finding 记录对应的 Locator Session ID。遇到子任务返回 `null`，插件中止该批次。当前接口无法从 `agent()` 指定 Evidence 使用的角色 preset 和预分配 Session ID，因此 Evidence 继续由插件直接启动并逐页授权。[固定版 Workflow 实现说明](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/packages/workflow/workflow-ptc/README.md)

Workflow 给 Locator 的 `agent()` 传入输出 schema。DSH 给对应子 Session 注册 `structured_output`，接受整数数组并把对象直接交回脚本。离线测试故意先发 `['9']`，核对 DSH 记下错误，再提交 `[9]`。这次修正多用了一次本地模型请求。页码是否在 PDF 范围内、是否重复、是否值得取证，仍由 ScholarTrace 判断。 [官方结构化输出实现](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/packages/subagent/subagent/src/structured.ts)

Evidence 的 `spawn` 使用 `outputSchema` 声明 finding 的正文、页码、证据条目、限定、内容 Rubric 和关键细节。DSH 校验后通过 `result.structured` 返回对象。实验先提交缺少字段的 finding，验证拒绝后再提交完整结果。`tools.guard()` 在提前提交或引用未读页时拒绝执行。ScholarTrace 使用正式 Evidence 解析器复核结果。

第一轮结束后，离线脚本关闭 DSH 运行时，再用新实例调用 `resume_session()`。SDK 从 JSONL 恢复同一个根 Session，恢复动作本身不发模型请求。下一次 `audit_action` 通过官方 `sessionQuery.readSession()` 读取该根 Session 的事件，用工具调用序号和调用 ID 匹配上一轮的 `tool/call` 与 `tool/result`。成功结果携带版本、PDF 哈希及完整轮次状态，ScholarTrace 用它恢复 findings、Reflection、预算和停止状态。旧版结果缺少版本信息，不能续跑。若上一条调度没有成功结果，插件拒绝自动续跑，防止静默跳过失败或重跑同一轮。[官方 Session Query](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/packages/session-query/session-query/README.md)

独立的 `interrupted/` 测试在第二轮 Locator 已发出模型请求、Master 的工具调用已落盘、该轮结果尚未提交时强制结束 SDK 启动的本地运行时。重启后根 Session 恢复，重试请求收到 `audit_round_without_checkpoint`，没有新子任务。轮内自动重试涉及重新调度和去重，可以作为独立策略讨论。

## 可以讨论的架构取舍

| 部分 | DSH 提供 | ScholarTrace 决定 |
| --- | --- | --- |
| 执行 | 根与子 Session、并行执行、工具声明及结构校验 | 哪些角色何时启动、收到哪份快照、允许读哪些页 |
| 恢复 | 日志落盘、会话 resume、原始事件读取 | 成功工具结果的检查点格式、版本和 PDF 绑定、未提交轮次的处理 |
| 审计 | Session 父子关系、工具调用和结果间的事件引用 | 报告如何使用 finding、finding 对应哪些页和读页事件、证据语义是否充分 |

使用上面的 SDK 环境运行 `.venv/Scripts/python.exe -B variants/dsh-audit/compare_locators.py`，可重放两条 LightMem 路径。两条路径各运行两个并行 Locator，使用相同的角色任务文本、输出 schema 和本地脚本模型。一条通过 `workflowEngine.start()` 调度，另一条直接用 `subagents.startActivation()`。各自产生 23 次本地请求、10 个落盘 Session，并恢复根 Session 后完成 `DECIDE`。其中两条 Locator 分支均返回第 9 和第 12 页，四条关键细节的报告去向相同。Workflow 路径另外提供运行 ID 和成员事件。两条路径的汇总在 `locator-comparison.json`。

两问任务的对照支持保留直接 Spawn 作为简单并行的实验选项，并使用 Workflow 研究有顺序依赖或需要记录批次进度的任务。两组都保留 DSH 的子 Session、结构化输出和持久化。历史 Python 运行使用真实模型和不同的提问轨迹，记录的 Token 仅供定位原始实验。在同一条件下对比真实模型费用和质量仍需另行验证。 [官方并行 Workflow](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/packages/workflow/workflow-ptc/README.md) · [官方 Spawn](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/packages/subagent/subagent-spawn-in-process/README.md)

## DSH 面试演示

1. **模型调用与结构化输出。** 运行 `.venv/Scripts/python.exe -B variants/dsh-audit/compare_model_api.py`。脚本从 LightMem 全流程捕获 Table 6 Locator 的首个模型请求，并原样通过 HTTP 发送到同一个脚本模型。两边都先收到 `{"pages":["9"]}`，第二次收到 `{"pages":[9]}`。直接 HTTP 由调用方构造校验错误，DSH 由 `structured_output` 校验并记录错误。打开 `model-api-comparison.json`，按 `session_path` 和事件序号找到拒绝与接受的结果。相同请求数只适用于这次受控回放。 [官方结构化输出源码](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/packages/subagent/subagent/src/structured.ts)
2. **子 Agent 调度。** 打开 `locator-comparison.json` 找到两组运行目录。两条路径各自建立相同数量的子 Session，Workflow 路径还记录 Locator 批次的运行 ID。可以用这个例子解释 `spawn` 如何启动单个子任务，以及 Workflow 如何管理整批任务。 [官方 Workflow](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/packages/workflow/workflow-ptc/README.md)
3. **追踪和恢复。** 从 `evidence-trace.json` 任选一条 finding，按 Evidence Session ID 和事件序号找到读页的 `tool/call` 和 `tool/result`。再查看 `interrupted/result.json`，对比只留下调用的半轮。用这个例子区分 DSH 的会话恢复与应用判断一轮是否已经提交。 [官方 Session Query](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/docs/subsystems/session-query.md)

LightMem 离线测试用同一份冻结中间状态核对第二次 Reflection 的输入。Rubric 并集保留两个任务标签命中的 finding 和一个显式锚点，full-history 保留四条 finding。两个模式的 finding ID 和证据条目与正式 `PaperReflector` 一致。报告验证四条关键细节的去向，并保留两次 Reflection 的候选分析和 Master 判断的修订记录。脚本模型的固定回答用于验证执行链路和证据关联，报告的科学解释质量需独立复核。

固定版 SDK 实测直接恢复子 Session 会要求先恢复根 Session。官方 Web 客户端的 Trajectory 页签使用会话事件显示工具输入、输出和耗时。本次运行采用 `sdk-minimal`，使用 Session Query 核对持久化事件。Web 端实际展示与跨子 Session 导航尚待界面验证。 [官方 Trajectory 文档](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/packages/client/ui-trajectory/README.md)

[固定版官方子 Agent 接口](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/packages/subagent/subagent/README.md)


## 正式命令的离线验收

在上述 SDK 环境中运行 `.venv/Scripts/python.exe -B variants/dsh-audit/verify_cli.py`。脚本通过正式 CLI 读取 LightMem，验证主动决定与预算耗尽，并检查本机 HTTP 请求中的模型名、图片、PDF 引文与 Session 事件。将输出的 decided 目录作为参数，运行 `.venv/Scripts/python.exe -B variants/dsh-audit/verify_python_cli.py DECIDED_DIR`，可用相同问题和脚本回答重放 Python 后端。对照保存在新目录的 comparison.json。

运行 `python -m deep_research.dsh_recovery OUTPUT` 可以离线检查已提交轮次、中断位置以及能否恢复。已提交且正常结束的轮次可以加 `--resume-to NEW_OUTPUT` 继续同一个根 Session。继续运行会使用当前配置的模型服务。轮内中断需要检查日志并在新目录重跑。
