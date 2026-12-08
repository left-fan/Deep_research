"""在后端容器中运行 python -m app.test.tavily_api_test 验证一次真实搜索。"""

import logging

from app.mult_agents.web_search import web_search_records


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    records = web_search_records("Milvus 向量数据库官方文档", count=3)
    if not records:
        raise SystemExit("未返回网页证据，请查看上方 Tavily 日志。")
    for record in records:
        print(f"{record['source_id']} {record['title']}\n{record['url']}\n{record['snippet'][:160]}\n")
