# Copyright (c) OpenMMLab. All rights reserved.

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import APIRouter

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.serve.openai.chat_completions.validation import check_request as check_chat_request
from lmdeploy.serve.openai.endpoints import auxiliary
from lmdeploy.serve.openai.endpoints.generate import check_request as check_generate_request
from lmdeploy.serve.openai.protocol import (
    ChatCompletionRequest,
    GenerateReqInput,
    PoolingRequest,
    PPLRequest,
)
from lmdeploy.serve.openai.utils import get_engine_vocab_size, validate_token_ids


class _SessionManager:

    @staticmethod
    def has(session_id):
        return False


def _make_context(vocab_size=16):
    async def _reward(input_ids):
        return [[0.5] for _ in input_ids]

    async def _ppl(input_ids):
        return 1.25

    async_engine = SimpleNamespace(
        model_name='fake-model',
        engine=SimpleNamespace(vocab_size=vocab_size),
        tokenizer=SimpleNamespace(encode=lambda text: [1, 2]),
        async_get_reward_score=_reward,
        async_get_ppl=_ppl,
    )
    return SimpleNamespace(
        engine_config=PytorchEngineConfig(),
        async_engine=async_engine,
        session_manager=_SessionManager(),
        response_parser_cls=SimpleNamespace(tool_parser_cls=object()),
    )


def _route_handler(path: str, context):
    router = APIRouter()
    auxiliary.register(router, context)
    for route in router.routes:
        if getattr(route, 'path', None) == path:
            return route.endpoint
    raise AssertionError(f'Route {path} not registered')


@pytest.mark.parametrize('vocab_size, expected', [
    (16, 16),
    (0, None),
    (-1, None),
    (True, None),
    (None, None),
])
def test_get_engine_vocab_size(vocab_size, expected):
    async_engine = SimpleNamespace(engine=SimpleNamespace(vocab_size=vocab_size))
    assert get_engine_vocab_size(async_engine) == expected


@pytest.mark.parametrize('ids, vocab_size, fragment', [
    ([], 16, 'empty'),
    ([-1], 16, 'non-negative'),
    ([0, -3], None, 'non-negative'),
    ([16], 16, 'vocab_size'),
    ([0, 99], 16, 'vocab_size'),
    ([True], 16, 'integer'),
    ([1, False], 16, 'integer'),
])
def test_validate_token_ids_rejects_invalid_values(ids, vocab_size, fragment):
    assert fragment in validate_token_ids(ids, vocab_size=vocab_size)


def test_validate_token_ids_accepts_in_range_values():
    assert validate_token_ids([0, 1, 15], vocab_size=16) == ''
    assert validate_token_ids([0, 999], vocab_size=None) == ''


@pytest.mark.parametrize('ids, fragment', [
    ([-1], 'non-negative'),
    ([1, -2, 3], 'non-negative'),
    ([16], 'vocab_size'),
    ([], 'empty'),
])
def test_generate_and_chat_check_request_reject_invalid_input_ids(ids, fragment):
    context = _make_context(vocab_size=16)
    gen_req = GenerateReqInput(input_ids=ids, max_tokens=1)
    chat_req = ChatCompletionRequest(model='fake-model', messages=[], input_ids=ids)

    assert fragment in check_generate_request(gen_req, context)
    assert fragment in check_chat_request(chat_req, context)


def test_generate_and_chat_check_request_reject_bool_input_ids():
    context = _make_context(vocab_size=16)
    gen_req = GenerateReqInput(input_ids=[1], max_tokens=1)
    gen_req.input_ids = [True]
    chat_req = ChatCompletionRequest(model='fake-model', messages=[], input_ids=[1])
    chat_req.input_ids = [True]

    assert 'integer' in check_generate_request(gen_req, context)
    assert 'integer' in check_chat_request(chat_req, context)


def test_generate_and_chat_check_request_accept_valid_input_ids():
    context = _make_context(vocab_size=16)
    assert check_generate_request(GenerateReqInput(input_ids=[0, 15], max_tokens=1), context) == ''
    assert check_chat_request(
        ChatCompletionRequest(model='fake-model', messages=[], input_ids=[0, 15]), context) == ''


@pytest.mark.parametrize('bad_input, fragment', [
    ([-1], 'non-negative'),
    ([1, 16], 'vocab_size'),
    ([True], 'invalid type'),
    ([1, True], 'integer'),
    ([[0, 1], [-1]], 'non-negative'),
    ([[0, 1], [16]], 'vocab_size'),
    ([[0, 1], []], 'empty'),
    ([[True]], 'integer'),
])
def test_pooling_rejects_invalid_token_ids(bad_input, fragment):
    context = _make_context(vocab_size=16)
    handler = _route_handler('/pooling', context)
    req = PoolingRequest.model_construct(model='fake-model', input=bad_input, encoding_format='float')

    resp = asyncio.run(handler(req))
    assert resp.status_code == 400
    assert fragment in json.loads(resp.body)['message']


def test_pooling_accepts_valid_token_ids():
    context = _make_context(vocab_size=16)
    handler = _route_handler('/pooling', context)

    for valid in ([0, 15], [[0, 1], [2, 15]]):
        res = asyncio.run(handler(PoolingRequest(model='fake-model', input=valid)))
        assert len(res['data']) == (1 if isinstance(valid[0], int) else len(valid))


@pytest.mark.parametrize('bad_input, fragment', [
    ([-1, 2], 'non-negative'),
    ([16], 'vocab_size'),
    ([True], 'integer'),
    ([], 'empty'),
])
def test_get_ppl_rejects_invalid_token_ids(bad_input, fragment):
    context = _make_context(vocab_size=16)
    handler = _route_handler('/get_ppl', context)
    req = PPLRequest.model_construct(input=bad_input)

    resp = asyncio.run(handler(req))
    assert resp.status_code == 400
    assert fragment in json.loads(resp.body)['message']


def test_get_ppl_accepts_valid_token_ids_and_text():
    context = _make_context(vocab_size=16)
    handler = _route_handler('/get_ppl', context)

    assert asyncio.run(handler(PPLRequest(input=[0, 15]))) == {'ppl': 1.25}
    assert asyncio.run(handler(PPLRequest(input='hello'))) == {'ppl': 1.25}
