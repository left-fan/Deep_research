from types import SimpleNamespace

from app.single_agent.adapters import TongyiModel


def test_tongyi_adapter_passes_conversation_and_keeps_provider_usage():
    requests = []

    class Client:
        def invoke(self, messages):
            requests.append(messages)
            return SimpleNamespace(
                content=[
                    {"type": "text", "text": '{"action":"final","answer":"报告"}'}
                ],
                usage_metadata=None,
                response_metadata={
                    "token_usage": {"input_tokens": 50, "output_tokens": 20}
                },
            )

    messages = [
        {"role": "system", "content": "规则"},
        {"role": "user", "content": "问题"},
    ]
    reply = TongyiModel(Client())(messages)

    assert requests == [messages]
    assert reply.content == '{"action":"final","answer":"报告"}'
    assert reply.usage == {"input_tokens": 50, "output_tokens": 20}
