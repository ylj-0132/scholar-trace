# ScholarTrace Worker 的 DSH 离线原型

这个实验用 DSH 官方 Python SDK 和 MCP 客户端，重放 LightMem 的一个真实取证任务。ScholarTrace 提供历史 Locator 选页、原论文和现有 Worker 解析器。页面工具直接从 PDF 提取文字并渲染图片，DSH 驱动模型请求与页面工具调用，并生成原生 Session 事件。本地模拟端点重放历史结构化回答，用于验证接入链路。

在 `deep-research` 下，以已具备 ScholarTrace 依赖的 Python 环境运行。PowerShell 示例：

```powershell
$dshSdk = Join-Path $env:TEMP 'scholartrace-dsh-sdk-022rc2'
.venv/Scripts/python.exe -m pip install --target $dshSdk 'deepseek-harness-sdk==0.2.2rc2'
$env:PYTHONPATH = "$dshSdk;$PWD/src"
.venv/Scripts/python.exe -B -m unittest discover -s variants/dsh-worker
.venv/Scripts/python.exe -B variants/dsh-worker/replay.py
```

重放需要本地的 LightMem PDF 和历史审查结果。脚本先核对 PDF 哈希，再通过回环地址执行。临时 DSH home、原生会话及图像缓存随进程正常退出清理。脚本把验收信息打印到终端。

生产环境原有的 Evidence Worker 一次请求就接收页面。此原型用两次模型请求，先选择工具，再消费工具结果。工具只允许读取历史 Locator 选中的页面。正式审查仍走现有入口。

相关官方实现：[Python SDK](https://github.com/deepseek-ai/deepseek-harness/tree/dsh-v0.2.2-rc.2/python/sdk) · [MCP 客户端](https://github.com/deepseek-ai/deepseek-harness/tree/dsh-v0.2.2-rc.2/packages/mcp/mcp-client) · [DeepSeek Messages 适配器](https://github.com/deepseek-ai/deepseek-harness/tree/dsh-v0.2.2-rc.2/packages/llm/llm-deepseek)
