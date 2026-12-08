import io
import json
from urllib.error import HTTPError

import pytest

from app.mult_agents import web_search


def test_tavily_maps_results_to_report_sources(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-token")

    def respond(request, timeout):
        assert request.full_url == "https://api.tavily.com/search"
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == "Bearer test-token"
        assert timeout == 30
        payload = json.loads(request.data)
        assert payload["query"] == "向量数据库"
        assert payload["max_results"] == 4
        assert payload["search_depth"] == "basic"
        pages = [
            {"title": "缺少链接", "content": "忽略此条"},
            {"title": "手册", "url": "https://example.org/docs", "content": "摘录", "published_date": "2026-01-01"},
            {"url": "https://example.net/guide", "content": "另一条摘录"},
        ]
        return io.BytesIO(json.dumps({"results": pages}).encode())

    monkeypatch.setattr(web_search, "urlopen", respond)
    records = web_search.web_search_records("向量数据库", count=4)
    assert records[0] == {
        "source_id": "WEB-1", "title": "手册", "url": "https://example.org/docs",
        "snippet": "摘录", "domain": "example.org", "source_type": "web", "published_at": "2026-01-01",
    }
    assert records[1]["source_id"] == "WEB-2"
    assert records[1]["published_at"] == ""


def test_missing_key_skips_request(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(web_search, "urlopen", lambda *a, **kw: pytest.fail("unexpected HTTP request"))
    assert web_search.web_search_records("查询") == []


@pytest.mark.parametrize("response", [b"invalid JSON", b'{"results":null}', 401, 429])
def test_unavailable_search_returns_no_evidence(monkeypatch, caplog, response):
    monkeypatch.setenv("TAVILY_API_KEY", "private-test-value")

    def respond(request, timeout):
        if isinstance(response, int):
            raise HTTPError(request.full_url, response, "rejected", {}, None)
        return io.BytesIO(response)

    monkeypatch.setattr(web_search, "urlopen", respond)
    assert web_search.web_search_records("查询") == []
    assert "private-test-value" not in caplog.text
