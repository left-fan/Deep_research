"""通过 Tavily Search 获取可引用的网页证据。"""

import json
import logging
import os
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

logger = logging.getLogger("mult_agents")


def web_search_records(query: str, count: int = 8) -> list[dict]:
    """按 Tavily 的相关性排序返回报告使用的网页记录。"""
    query = query.strip()
    if not query or count <= 0:
        return []
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        logger.warning("未配置 TAVILY_API_KEY，跳过网页检索")
        return []

    limit = min(count, 20)
    payload = {
        "query": query,
        "max_results": limit,
        "search_depth": "basic",
        "include_published_date": True,
    }
    request = Request(
        "https://api.tavily.com/search",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
    except HTTPError as exc:
        logger.warning("Tavily 搜索失败，HTTP %s", exc.code)
        return []
    except (OSError, HTTPException, ValueError) as exc:
        logger.warning("Tavily 请求或响应解析失败 (%s)", type(exc).__name__)
        return []

    pages = result.get("results") if isinstance(result, dict) else None
    if not isinstance(pages, list):
        logger.warning("Tavily 响应缺少 results 列表")
        return []

    records = []
    for page in pages[:limit]:
        if not isinstance(page, dict):
            continue
        url = str(page.get("url") or "").strip()
        snippet = str(page.get("content") or "").strip()
        try:
            parsed = urlsplit(url)
            domain = parsed.hostname
        except ValueError:
            continue
        if parsed.scheme not in {"http", "https"} or not domain or not snippet:
            continue
        records.append({
            "source_id": f"WEB-{len(records) + 1}",
            "title": str(page.get("title") or domain),
            "url": url,
            "snippet": snippet,
            "domain": domain,
            "source_type": "web",
            "published_at": page.get("published_date") or "",
        })
    logger.info("Tavily 搜索完成，返回 %d 条网页证据", len(records))
    return records
