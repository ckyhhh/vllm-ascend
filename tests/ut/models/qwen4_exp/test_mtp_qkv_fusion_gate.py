# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate tests for ``fuse_mtp_qkv_norm_rope``.

The option only re-routes MTP draft layers, so both the opt-in conditions and
the fallback decision are pinned here. The fused kernel itself is out of scope:
these tests never execute it.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp import qsa


def _make_owner(
    monkeypatch,
    *,
    prefix,
    has_triton=True,
    pcp=1,
    dcp=1,
    fusion_enabled=True,
):
    """Build the attention owner without running the upstream constructor."""
    monkeypatch.setattr(qsa, "HAS_TRITON", has_triton)
    monkeypatch.setattr(
        qsa,
        "get_ascend_config",
        lambda: SimpleNamespace(
            ascend_compilation_config=SimpleNamespace(fuse_mtp_qkv_norm_rope=fusion_enabled)
        ),
    )
    monkeypatch.setattr(qsa, "share_topk_buffer", lambda owner: None)

    def stub_upstream_init(self, **kwargs):
        # The PCP path ends with an indexer call; only that attribute is needed.
        self.indexer = SimpleNamespace(configure_pcp_cache_backends=lambda cfg: None)

    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", stub_upstream_init)

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
        )
    )
    owner = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    qsa.AscendQwen4ExpQSAAttention.__init__(owner, vllm_config=vllm_config, prefix=prefix)
    return owner


@pytest.mark.parametrize(
    ("prefix", "has_triton", "pcp", "dcp", "fusion_enabled", "expected"),
    [
        ("mtp.", True, 1, 1, True, True),
        # Target layers keep the fused path they already had; the option is MTP-only.
        ("model.layers.0.", True, 1, 1, True, False),
        ("mtp.", False, 1, 1, True, False),
        ("mtp.", True, 2, 1, True, False),
        ("mtp.", True, 1, 2, True, False),
        ("mtp.", True, 1, 1, False, False),
    ],
)
def test_fusion_requires_every_condition(
    monkeypatch, prefix, has_triton, pcp, dcp, fusion_enabled, expected
):
    owner = _make_owner(
        monkeypatch,
        prefix=prefix,
        has_triton=has_triton,
        pcp=pcp,
        dcp=dcp,
        fusion_enabled=fusion_enabled,
    )
    assert owner.fuse_mtp_qkv_norm_rope is expected


def _dispatch(monkeypatch, *, layer_name, fuse, eligible=False):
    events = []
    owner = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    owner.layer_name = layer_name
    owner.fuse_mtp_qkv_norm_rope = fuse

    monkeypatch.setattr(
        qsa.AscendQwen4ExpQSAAttention,
        "_main_fused_norm_rope_eligible",
        lambda self, qkv, positions: events.append("eligible") or eligible,
    )
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAAttention,
        "_project_qkv_gate",
        lambda self, qkv, positions: events.append("decomposed") or "decomposed",
    )
    out = owner._project_qkv_gate(torch.zeros(2, 4), torch.zeros(2, dtype=torch.int64))
    return events, out


def test_mtp_layer_without_opt_in_skips_eligibility_check(monkeypatch):
    events, out = _dispatch(monkeypatch, layer_name="mtp.0.attn", fuse=False)
    assert events == ["decomposed"]
    assert out == "decomposed"


def test_mtp_layer_with_opt_in_still_falls_back_when_not_eligible(monkeypatch):
    events, out = _dispatch(monkeypatch, layer_name="mtp.0.attn", fuse=True, eligible=False)
    assert events == ["eligible", "decomposed"]
    assert out == "decomposed"


def test_target_layer_checks_eligibility_even_when_option_off(monkeypatch):
    events, out = _dispatch(monkeypatch, layer_name="model.layers.0.attn", fuse=False)
    assert events == ["eligible", "decomposed"]
    assert out == "decomposed"


def test_eligible_mtp_layer_with_opt_in_enters_fused_path(monkeypatch):
    class _ReachedFusedPath(RuntimeError):
        pass

    events = []
    owner = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    owner.layer_name = "mtp.0.attn"
    owner.fuse_mtp_qkv_norm_rope = True

    def rotary_emb_stub(qkv):
        raise _ReachedFusedPath

    owner.rotary_emb = SimpleNamespace(_match_cos_sin_cache_dtype=rotary_emb_stub)

    monkeypatch.setattr(
        qsa.AscendQwen4ExpQSAAttention,
        "_main_fused_norm_rope_eligible",
        lambda self, qkv, positions: True,
    )
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAAttention,
        "_project_qkv_gate",
        lambda self, qkv, positions: events.append("decomposed") or "decomposed",
    )

    with pytest.raises(_ReachedFusedPath):
        owner._project_qkv_gate(torch.zeros(2, 4), torch.zeros(2, dtype=torch.int64))
    assert events == []  # the decomposed path was never taken
