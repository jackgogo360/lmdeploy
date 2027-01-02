from types import SimpleNamespace

import pytest

from lmdeploy.pytorch.config import QuantizationConfig


@pytest.mark.parametrize('block_size', [None, [128, 128], (128, 128)])
def test_fp8_accepts_supported_weight_block_size(block_size):
    quant_cfg = {'quant_method': 'fp8'}
    if block_size is not None:
        quant_cfg['weight_block_size'] = block_size

    cfg = QuantizationConfig.from_config(SimpleNamespace(quantization_config=quant_cfg))
    assert cfg.quant_method == 'fp8'
    assert cfg.weight_block_size == block_size


@pytest.mark.parametrize(
    'block_size',
    [
        [64, 64],
        [96, 96],  # Matches a 2x2 scale grid for 192x192 weights under 128x128 kernels.
        [128, 64],
        [128],
        128,
        '128,128',
        [True, 128],
    ])
def test_fp8_rejects_unsupported_weight_block_size(block_size):
    with pytest.raises(ValueError, match='Unsupported fp8 weight_block_size'):
        QuantizationConfig(quant_method='fp8', weight_block_size=block_size)

    with pytest.raises(ValueError, match='Unsupported fp8 weight_block_size'):
        QuantizationConfig.from_config(
            SimpleNamespace(quantization_config={
                'quant_method': 'fp8',
                'weight_block_size': block_size,
            }))


def test_non_fp8_ignores_fp8_weight_block_size_check():
    cfg = QuantizationConfig(quant_method='awq', weight_block_size=[64, 64])
    assert cfg.weight_block_size == [64, 64]
