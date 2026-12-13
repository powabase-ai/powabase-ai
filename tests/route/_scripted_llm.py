"""Scripted model streams for route tests that run the real agentic engine.

``litellm.completion`` is replaced with a function returning one of these
streams per call, so the agent loop, its tools and its events are agentic's
own and only the model is scripted.
"""

import json

from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    Delta,
    Function,
    ModelResponseStream,
    StreamingChoices,
)


def stream(content_parts, tool_call=None, breaks=False):
    """A streamed model response: ``content_parts`` as content deltas, then,
    if given, one call of tool ``tool_call[0]`` with arguments ``tool_call[1]``.
    With ``breaks`` the stream raises after its content, as a dropped
    connection does."""

    def chunks():
        for part in content_parts:
            yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(content=part))])
        if breaks:
            raise ConnectionError("the model's stream broke")
        if tool_call is not None:
            name, arguments = tool_call
            yield ModelResponseStream(
                choices=[
                    StreamingChoices(
                        delta=Delta(
                            content=None,
                            tool_calls=[
                                ChatCompletionDeltaToolCall(
                                    id=f"call_{name}",
                                    index=0,
                                    type="function",
                                    function=Function(name=name, arguments=json.dumps(arguments)),
                                )
                            ],
                        )
                    )
                ]
            )
        yield ModelResponseStream(
            choices=[
                StreamingChoices(
                    delta=Delta(content=None),
                    finish_reason="tool_calls" if tool_call else "stop",
                )
            ]
        )

    return chunks()


def system_prompt(kwargs) -> str:
    """The system prompt of a completion call ("" when it has none)."""
    for message in kwargs.get("messages") or []:
        if message.get("role") == "system":
            content = message.get("content")
            if isinstance(content, list):
                return "".join(part.get("text", "") for part in content if isinstance(part, dict))
            return content or ""
    return ""


def offered_tools(kwargs) -> set[str]:
    """The names of the tools a completion call offers the model."""
    return {t.get("function", {}).get("name") for t in (kwargs.get("tools") or [])}
