import copy
import json

import pytest

from app.single_agent import BudgetExceeded, ModelReply, SingleAgentRunner


class ScriptedModel:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.requests = []

    def __call__(self, messages):
        self.requests.append(copy.deepcopy(messages))
        action = next(self.actions)
        if isinstance(action, ModelReply):
            return action
        return ModelReply(json.dumps(action, ensure_ascii=False))


def test_agent_researches_a_gap_before_writing_report():
    model = ScriptedModel(
        {"action": "web_search", "query": "产品限制", "limit": 2},
        {"action": "local_search", "query": "内部要求", "limit": 2},
        {"action": "web_search", "query": "补充缺失的限制", "limit": 2},
        {"action": "final", "answer": "方案满足内部要求 [LOC2]，限制已核实 [WEB3]。"},
    )
    searches = []

    def web(query, limit):
        searches.append(query)
        return [{"url": "https://example.org/limits", "snippet": query}]

    def local(query, limit):
        return [{"doc_id": "requirements", "snippet": "内部要求"}]

    result = SingleAgentRunner(model, web, local).run("调研产品是否满足内部要求")

    assert result.status == "completed"
    assert result.model_calls == 4
    assert result.tool_calls == 3
    assert searches == ["产品限制", "补充缺失的限制"]
    assert [source["source_id"] for source in result.sources] == [
        "WEB1",
        "LOC2",
        "WEB3",
    ]
    assert "[LOC2]" in result.final
    assert "内部要求" in model.requests[-1][-3]["content"]
    assert len(result.events) == 7
    assert (
        json.loads(json.dumps(result.to_dict(), ensure_ascii=False))["status"]
        == "completed"
    )


def test_budget_denial_stops_before_a_paid_tool_request():
    model = ScriptedModel({"action": "web_search", "query": "资料"})
    calls = []

    def guard(kind):
        if kind == "web_search":
            raise BudgetExceeded("remaining budget is reserved for grading")

    def search(query, limit):
        calls.append(query)
        return []

    result = SingleAgentRunner(model, search, search, call_guard=guard).run("研究问题")

    assert result.status == "budget_exhausted"
    assert result.model_calls == 1
    assert result.tool_calls == 0
    assert calls == []
    assert result.final == ""
    assert result.events[-1].status == "denied"


def test_expired_model_reply_is_recorded_but_not_accepted_as_a_report():
    now = [0.0]

    def model(messages):
        now[0] = 3.0
        return ModelReply('{"action":"final","answer":"late report"}')

    result = SingleAgentRunner(
        model,
        lambda q, n: [],
        lambda q, n: [],
        max_seconds=2.0,
        clock=lambda: now[0],
    ).run("问题")

    assert result.status == "timed_out"
    assert result.final == ""
    assert result.model_calls == 1
    assert result.elapsed_seconds == 3.0
    assert result.events[0].output is not None


@pytest.mark.parametrize(
    "invalid",
    [
        ModelReply("not JSON"),
        ["not an action"],
        {"action": "execute_shell", "query": "do something"},
        {"action": "web_search", "query": " "},
        {"action": "web_search", "query": "资料", "limit": True},
        {"action": "final", "answer": " "},
        {"action": "final", "answer": "伪造引用 [WEB99]"},
    ],
)
def test_invalid_model_actions_receive_feedback_without_executing_tools(invalid):
    model = ScriptedModel(
        invalid, {"action": "final", "answer": "资料不足，无法核实。"}
    )

    def forbidden_search(query, limit):
        raise AssertionError("invalid action must not execute tools")

    result = SingleAgentRunner(model, forbidden_search, forbidden_search).run("问题")

    assert result.status == "completed"
    assert result.tool_calls == 0
    assert result.model_calls == 2
    assert "invalid_action" in model.requests[1][-1]["content"]


def test_reused_runner_starts_a_fresh_conversation_for_each_query():
    requests = []

    def model(messages):
        requests.append(copy.deepcopy(messages))
        return ModelReply('{"action":"final","answer":"说明资料不足。"}')

    runner = SingleAgentRunner(model, lambda q, n: [], lambda q, n: [])
    first = runner.run("first-private-query")
    second = runner.run("second-query")

    assert first is not second
    assert "first-private-query" not in json.dumps(requests[1])
    assert len(requests[1]) == 2
    assert second.model_calls == 1


@pytest.mark.parametrize(
    "options",
    [
        {"max_steps": 0},
        {"max_steps": True},
        {"max_tool_calls": -1},
        {"max_seconds": 0},
        {"max_seconds": float("nan")},
    ],
)
def test_invalid_limits_are_rejected_before_running(options):
    with pytest.raises(ValueError):
        SingleAgentRunner(
            lambda m: ModelReply(""), lambda q, n: [], lambda q, n: [], **options
        )


def test_tool_failure_is_observed_and_agent_can_use_another_source():
    model = ScriptedModel(
        {"action": "web_search", "query": "资料"},
        {"action": "local_search", "query": "备用资料"},
        {"action": "final", "answer": "依据备用资料 [LOC1]；网页检索失败。"},
    )

    def failed_search(query, limit):
        raise OSError("search service unavailable")

    result = SingleAgentRunner(
        model,
        failed_search,
        lambda q, n: [{"doc_id": "backup", "snippet": "备用资料"}],
    ).run("问题")

    assert result.status == "completed"
    assert result.tool_calls == 2
    assert result.events[1].status == "error"
    assert "OSError" in model.requests[1][-1]["content"]
    assert len(result.sources) == 1


def test_model_exception_returns_a_failed_run_with_an_attempt_record():
    def unavailable(messages):
        raise ConnectionError("model service unavailable")

    result = SingleAgentRunner(unavailable, lambda q, n: [], lambda q, n: []).run(
        "问题"
    )

    assert result.status == "error"
    assert result.model_calls == 1
    assert result.final == ""
    assert result.events[0].status == "error"
    assert "ConnectionError" in result.stop_reason


def test_tool_call_limit_stops_a_repeated_search_without_sending_it():
    model = ScriptedModel(
        {"action": "web_search", "query": "第一次"},
        {"action": "web_search", "query": "第二次"},
    )
    calls = []

    def search(query, limit):
        calls.append(query)
        return []

    result = SingleAgentRunner(model, search, search, max_tool_calls=1).run("问题")

    assert result.status == "tool_limit"
    assert calls == ["第一次"]
    assert result.tool_calls == 1
    assert result.model_calls == 2


def test_faulty_budget_service_returns_error_without_calling_model():
    def unavailable_guard(kind):
        raise ConnectionError("budget ledger unavailable")

    model = ScriptedModel({"action": "final", "answer": "must not execute"})
    result = SingleAgentRunner(
        model,
        lambda q, n: [],
        lambda q, n: [],
        call_guard=unavailable_guard,
    ).run("问题")

    assert result.status == "error"
    assert result.model_calls == 0
    assert model.requests == []
    assert result.events[0].status == "error"


def test_invalid_output_recovery_is_bounded_by_model_call_limit():
    result = SingleAgentRunner(
        lambda messages: ModelReply("invalid JSON"),
        lambda q, n: [],
        lambda q, n: [],
        max_steps=3,
    ).run("问题")

    assert result.status == "max_steps"
    assert result.model_calls == 3
    assert result.tool_calls == 0
    assert result.final == ""
