# 单 agent 研究模块

一个模型在一次独立会话中决定检索方向、检查缺口、补搜并写作。研究循环使用标准库；模型和检索通过公开接口注入，导入模块不加载 SDK、连接数据库或读取密钥。

## 离线演示

在项目根目录 `deep_research` 执行：

```powershell
python -m app.single_agent --demo
python -m pytest tests -q
python -m mypy app/single_agent --strict
python -m ruff check app/single_agent tests
```

演示执行网页检索、本地检索、补搜、生成报告四轮决策，输出报告、来源、完整会话和调用事件；不调用 API。命令行仅提供离线演示，不会自动进入付费模式。

## 公开接口

```python
from app.single_agent import ModelReply, SingleAgentRunner

# model(messages) -> ModelReply(content, usage=None)
# web_search(query, limit) / local_search(query, limit) -> list[dict]
runner = SingleAgentRunner(
    model=my_model,
    web_search=my_web_search,
    local_search=my_local_search,
    max_steps=12,
    max_tool_calls=8,
    max_seconds=120,
    call_guard=my_budget_guard,
)
result = runner.run("调研产品是否满足内部需求，并给出证据")
record = result.to_dict()
```

`run` 只接收问题字符串，参考答案、评分要点不应混入问题或工具资料。每次运行重新建立会话、来源池和计数；注入的模型客户端与工具本身也应当无跨任务会话记忆。不要在并发线程中共享有状态的模拟模型或预算守卫，除非它们自行支持并发。

模型每轮返回一个 JSON 动作：

```json
{"action":"web_search","query":"检索词","limit":4}
```

也可使用 `local_search`，或返回 `{"action":"final","answer":"Markdown 报告"}`。无效动作和未知的 WEB/LOC 引用编号会反馈给模型修正，修正同样消耗模型调用额度。仅允许两种检索动作，不执行任意函数或 shell。检索失败作为错误观察交还模型，模型可以选择其他来源；模型调用失败则结束本次运行，不自动重试。

来源字段保留，`source_id` 替换为本次运行唯一的 `WEB1`、`LOC2` 等编号。原始来源对象不会被修改。报告的引用编号有效不代表结论获得证据支持，内容正确性仍需独立评审。

## 接入现有项目

安装现有项目依赖后，可将现有 ChatTongyi 和检索函数接入。以下是程序化接入示例，执行 `run` 会调用真实 API，需先准备外部计量和预算控制：

```python
from langchain_community.chat_models import ChatTongyi
from app.mult_agents.config import AppConfig
from app.mult_agents.rag.core import RAGConfig
from app.mult_agents.tools import (
    bocha_web_search_records, init_rag_system,
    search_knowledge_base_records,
)
from app.single_agent import SingleAgentRunner, TongyiModel

config = AppConfig.from_file()
init_rag_system(config.api_key, RAGConfig(
    milvus_host=config.milvus_host,
    milvus_port=config.milvus_port,
    collection_name=config.milvus_collection,
))
client = ChatTongyi(
    model=config.model,
    dashscope_api_key=config.api_key,
    max_retries=1,  # 一个 SDK 尝试；额外重试应由外部计量管理
    model_kwargs={"temperature": 0.3},
)
runner = SingleAgentRunner(
    TongyiModel(client),
    lambda query, limit: bocha_web_search_records(query, count=limit),
    lambda query, limit: search_knowledge_base_records(query, limit=limit),
    call_guard=budget_guard,  # 由实验模块实现；不是本模块提供的人民币账本
)
```

`budget_guard(kind)` 在每次模型或工具调用前执行，`kind` 为 `model`、`web_search` 或 `local_search`；余额不足时应抛出 `BudgetExceeded`。这只是接入接口：费用预留、实际结算、全局并发预算与未知费用处理必须由外部已计量的模型/检索包装器完成。没有预算守卫时，只执行次数和时限检查，不承诺满足 100 元上限。不要将未经计量的接入示例用于正式同预算测评。

现有检索函数会将部分后端异常转换为空列表，上面的兼容接入因此不能区分所有“无命中”和“检索故障”。正式测评需注入能保留错误与计量信息的检索包装器。该共享适配器与全局账本属于前置实施任务，本模块不假称已完成这些任务。

TongyiModel 保留返回的 `usage_metadata`，没有时读取 `response_metadata.token_usage`，都缺失时保留 `None`；不会把未知用量换算为零元。尚未在本环境运行真实 SDK 联调。

## 终止与结果口径

| status | 含义 |
|---|---|
| completed | 模型提交了非空报告；不等于通过质量评审 |
| max_steps | 模型调用次数上限已到，可能尚无报告 |
| tool_limit | 检索调用次数上限已到；不表示人民币预算耗尽 |
| budget_exhausted | 外部预算守卫或已计量调用拒绝继续 |
| timed_out | 运行期限已到，迟到报告不接受 |
| error | 模型、适配器等出现不可继续的错误 |

`model_calls` 与 `tool_calls` 统计实际进入对应可调用对象的尝试，包含失败；调用前被预算守卫拒绝的请求不计入，拒绝事件单独保存。SDK 内部重试不等于一次真实请求，须通过禁用隐式重试或外部计量解决。

时限是在调用前后检查的协作式期限，不会取消已阻塞的同步请求，也不能追回费用。真实客户端还应设置供应方支持的网络超时。原始模型输出、来源与错误会出现在结果里，保存日志时按研究资料的访问权限处理。

## 已确认的测试边界

以 `SingleAgentRunner.run(query)` 验证研究循环、会话隔离、来源与报告、预算/次数/时限和异常终止；以 `TongyiModel` 的公开调用验证消息与用量转换。只替换模型、检索、时钟这些外部边界，不测试私有辅助方法。
