# Copyright (c) OpenMMLab. All rights reserved.

from typing import Any, TypeVar

from lmdeploy.serve.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
)

_ToolCallT = TypeVar('_ToolCallT')
_ChatCompletionResponseChoiceT = TypeVar('_ChatCompletionResponseChoiceT', ChatCompletionResponseChoice,
                                         ChatCompletionResponseStreamChoice)


def get_model_list(server_context) -> list[str]:
    """Return the model and adapter names exposed by a server."""
    model_names = [server_context.async_engine.model_name]
    cfg = server_context.engine_config
    model_names += getattr(cfg, 'adapters', None) or []
    return model_names


def filter_parallel_tool_calls(tool_calls: list[_ToolCallT] | None,
                               parallel_tool_calls: bool | None) -> list[_ToolCallT] | None:
    """Filter to the first tool call only when parallel_tool_calls is false."""

    if parallel_tool_calls is not False or not tool_calls:
        return tool_calls
    return tool_calls[:1]


def filter_parallel_tool_call_deltas(tool_calls: list[Any] | None,
                                     parallel_tool_calls: bool | None) -> list[Any] | None:
    """Filter to index zero tool deltas only when parallel_tool_calls is
    false."""

    if parallel_tool_calls is not False or not tool_calls:
        return tool_calls
    return [tool_call for tool_call in tool_calls if tool_call.index == 0]


def maybe_filter_parallel_tool_calls(
    choice: _ChatCompletionResponseChoiceT,
    request: ChatCompletionRequest,
) -> _ChatCompletionResponseChoiceT:
    """Filter to the first tool call only when parallel_tool_calls is false."""

    if request.parallel_tool_calls is not False:
        return choice

    if isinstance(choice, ChatCompletionResponseChoice) and choice.message.tool_calls:
        choice.message.tool_calls = filter_parallel_tool_calls(
            choice.message.tool_calls, request.parallel_tool_calls)
    elif isinstance(choice, ChatCompletionResponseStreamChoice) and choice.delta.tool_calls:
        choice.delta.tool_calls = filter_parallel_tool_call_deltas(
            choice.delta.tool_calls, request.parallel_tool_calls)

    return choice


def get_engine_vocab_size(async_engine) -> int | None:
    """Return the engine vocabulary size when exposed as a positive int."""
    engine = getattr(async_engine, 'engine', None)
    vocab_size = getattr(engine, 'vocab_size', None)
    if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0:
        return vocab_size
    return None


def validate_token_ids(input_ids: list[int],
                       vocab_size: int | None = None,
                       field_name: str = 'input_ids') -> str:
    """Validate that pre-tokenized IDs are non-negative ints within vocab_size."""
    if not isinstance(input_ids, list) or len(input_ids) == 0:
        return f'The {field_name} must not be an empty list.'
    for idx, token_id in enumerate(input_ids):
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            return f'The {field_name}[{idx}] must be an integer, got {token_id!r}.'
        if token_id < 0:
            return f'The {field_name}[{idx}] must be non-negative, got {token_id}.'
        if vocab_size is not None and token_id >= vocab_size:
            return f'The {field_name}[{idx}] ({token_id}) must be less than vocab_size ({vocab_size}).'
    return ''
