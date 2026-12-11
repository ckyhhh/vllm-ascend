# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepared-input coverage for the ``fuse_mtp_qkv_norm_rope`` opt-in.

The prepared-input adapter currently skips every MTP layer. With the opt-in the
draft layers join the same path as target layers, so both the wrapping decision
and the position gathering are pinned here. Pure CPU: no NPU, no weights.
"""

from types import SimpleNamespace

import torch

from vllm_ascend.models.qwen4_exp import input_adapter as ia


class _Rotary(torch.nn.Module):
    def __init__(self, rows=8, dim=4):
        super().__init__()
        self.register_buffer("cos_sin_cache", torch.zeros(rows, dim))


def _layer(name, *, fuse=None):
    rotary = _Rotary()
    layer = SimpleNamespace(
        layer_name=name,
        rotary_emb=rotary,
        q_norm=SimpleNamespace(weight=torch.zeros(2, dtype=torch.float32)),
    )
    if fuse is not None:
        layer.fuse_mtp_qkv_norm_rope = fuse
    return layer, rotary


def test_draft_layer_without_opt_in_keeps_upstream_rotary():
    target, _ = _layer("model.layers.0.attn")
    draft, draft_rotary = _layer("mtp.0.attn", fuse=False)

    ia.Qwen4ExpPreparedInputAdapter([target, draft])

    assert isinstance(target.rotary_emb, ia._Qwen4ExpPreparedRotaryEmbedding)
    assert draft.rotary_emb is draft_rotary


def test_draft_layer_with_opt_in_is_wrapped():
    draft, draft_rotary = _layer("mtp.0.attn", fuse=True)

    ia.Qwen4ExpPreparedInputAdapter([draft])

    assert isinstance(draft.rotary_emb, ia._Qwen4ExpPreparedRotaryEmbedding)
    assert draft.rotary_emb.delegate is draft_rotary


def test_positions_are_prepared_for_target_layers_only_without_opt_in():
    target, _ = _layer("model.layers.0.attn")
    draft, _ = _layer("mtp.0.attn", fuse=False)

    adapter = ia.Qwen4ExpPreparedInputAdapter([target, draft])
    adapter.prepare_positions(torch.arange(4), 4)

    assert target.rotary_emb._prepared_cos_sin is not None
    assert getattr(draft, "_qsa_prepared_cos_sin", None) is None


def test_positions_are_prepared_for_draft_layers_with_opt_in():
    target, _ = _layer("model.layers.0.attn")
    draft, _ = _layer("mtp.0.attn", fuse=True)

    adapter = ia.Qwen4ExpPreparedInputAdapter([target, draft])
    adapter.prepare_positions(torch.arange(4), 4)

    assert target.rotary_emb._prepared_cos_sin is not None
    assert draft.rotary_emb._prepared_cos_sin is not None
