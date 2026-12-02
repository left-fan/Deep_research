"""An explicitly offline demonstration; no credentials or SDKs required."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .runner import ModelReply, SingleAgentRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="单 agent 离线研究循环演示（不调用 API）"
    )
    parser.add_argument("--demo", action="store_true", help="使用固定模拟模型和资料")
    args = parser.parse_args()
    if not args.demo:
        parser.error("请选择 --demo；真实模型需通过 Python 接口显式接入")

    actions = iter(
        [
            {"action": "web_search", "query": "产品限制"},
            {"action": "local_search", "query": "内部需求"},
            {"action": "web_search", "query": "补充部署条件"},
            {
                "action": "final",
                "answer": (
                    "# 模拟研究报告\n\n产品限制见 [WEB1]，内部需求见 [LOC2]，"
                    "部署条件见 [WEB3]。\n\n这是固定模拟资料，不是真实研究结论。"
                ),
            },
        ]
    )

    def model(messages: list[dict[str, str]]) -> ModelReply:
        return ModelReply(json.dumps(next(actions), ensure_ascii=False))

    def web(query: str, limit: int) -> list[dict[str, Any]]:
        return [{"url": "https://example.org/demo", "snippet": f"模拟网页：{query}"}]

    def local(query: str, limit: int) -> list[dict[str, Any]]:
        return [{"doc_id": "demo-requirements", "snippet": "模拟内部需求"}]

    result = SingleAgentRunner(model, web, local).run(
        "比较产品限制、内部需求和部署条件"
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
