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


def stream(content_parts, tool_call=None):
    """A streamed model response: ``content_parts`` as content deltas, then,
    if given, one call of tool ``tool_call[0]`` with arguments ``tool_call[1]``."""

    def chunks():
        for part in content_parts:
            yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(content=part))])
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


def offered_tools(kwargs) -> set[str]:
    """The names of the tools a completion call offers the model."""
    return {t.get("function", {}).get("name") for t in (kwargs.get("tools") or [])}
