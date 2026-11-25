# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the GR00T N1.5 port (tiny config, random weights).

Numerical parity with the HF reference is checked offline by
`manual/gr00t_n15_parity.py`.
"""

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from sglang.multimodal_gen.runtime.models.vlas import gr00t_n15_core as core_mod
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n15_core import (
    GR00TN15ArchConfig,
    build_core_model,
    load_core_weights,
    map_checkpoint_key,
    padded_causal_attention,
)
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n15_policy import (
    GR00TN15PolicyModel,
    GR00TN15SdeConfig,
    flow_step_mean_std,
    timestep_bucket,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
    GR00TN15Observation,
    build_prompt,
    eagle_frames,
    eagle_pixel_values,
    normalize,
    unnormalize,
)

TINY = GR00TN15ArchConfig(
    vision_hidden_size=32,
    vision_intermediate_size=64,
    vision_num_layers=2,
    vision_num_heads=2,
    vision_image_size=28,
    llm_hidden_size=32,
    llm_intermediate_size=64,
    llm_num_layers=2,
    llm_num_heads=4,
    llm_num_kv_heads=2,
    llm_head_dim=8,
    llm_vocab_size=64,
    image_token_index=60,
    backbone_embedding_dim=32,
    hidden_size=16,
    input_embedding_dim=24,
    action_dim=6,
    action_horizon=4,
    max_state_dim=8,
    max_num_embodiments=3,
    num_target_vision_tokens=2,
    max_seq_len=16,
    vl_sa_num_layers=1,
    vl_sa_num_heads=2,
    vl_sa_head_dim=16,
    dit_num_layers=2,
    dit_num_heads=2,
    dit_head_dim=12,
    dit_output_dim=16,
    dit_cross_attention_dim=32,
    value_head_hidden_sizes=(8,),
)

# Module prefix -> checkpoint prefix, the inverse of the loader's mapping.
_TO_CKPT = (
    ("vision.", "backbone.eagle_model.vision_model.vision_model."),
    ("mlp1.", "backbone.eagle_model.mlp1.0."),
    ("llm.", "backbone.eagle_model.language_model.model."),
    ("action_head.", "action_head."),
)


def _random_model(seed: int = 0):
    model = build_core_model(
        TINY, device=torch.device("cpu"), dtype=torch.float32, with_value_head=True
    )
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * 0.1)
    return model


def _to_checkpoint(model) -> dict[str, torch.Tensor]:
    out = {}
    for name, tensor in model.state_dict().items():
        for src, dst in _TO_CKPT:
            if name.startswith(src):
                out[dst + name[len(src) :]] = tensor.clone()
                break
    return out


def test_checkpoint_key_mapping_skips_unused_heads():
    assert (
        map_checkpoint_key("backbone.eagle_model.language_model.lm_head.weight") is None
    )
    assert (
        map_checkpoint_key("backbone.eagle_model.vision_model.vision_model.head.probe")
        is None
    )
    assert (
        map_checkpoint_key(
            "backbone.eagle_model.language_model.model.layers.3.mlp.up_proj.weight"
        )
        == "llm.layers.3.mlp.up_proj.weight"
    )
    assert map_checkpoint_key("backbone.eagle_model.mlp1.0.bias") == "mlp1.bias"
    assert map_checkpoint_key("action_head.vlln.weight") == "action_head.vlln.weight"


def test_load_core_weights_round_trip_skips_truncated_layers(tmp_path):
    source = _random_model(seed=1)
    ckpt = _to_checkpoint(source)
    # A full-depth checkpoint carries layers past select_layer; they must be ignored.
    ckpt["backbone.eagle_model.language_model.model.layers.7.mlp.up_proj.weight"] = (
        torch.zeros(64, 32)
    )
    ckpt["backbone.eagle_model.language_model.lm_head.weight"] = torch.zeros(64, 32)
    path = tmp_path / "model.safetensors"
    save_file(ckpt, str(path))
    target = _random_model(seed=2)
    assert load_core_weights(target, [path]) == []
    for (name, a), (_, b) in zip(
        source.state_dict().items(), target.state_dict().items()
    ):
        assert torch.equal(a, b), name


def test_load_core_weights_reports_missing_tensors(tmp_path):
    ckpt = _to_checkpoint(_random_model())
    ckpt.pop("action_head.vlln.weight")
    path = tmp_path / "model.safetensors"
    save_file(ckpt, str(path))
    with pytest.raises(ValueError, match="missing"):
        load_core_weights(_random_model(), [path])


def test_padded_causal_attention_matches_trimmed_segments(monkeypatch):
    """HF FA2 unpad contract: valid rows attend causally within their own
    contiguous segment, padded rows come out as exact zeros."""
    monkeypatch.setattr(core_mod, "_flash_attn", lambda: None)
    gen = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 8, 4, 8, generator=gen) for _ in range(3))
    k, v = k[:, :, :2], v[:, :, :2]  # GQA: 4 query heads, 2 kv heads
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0]])
    out = padded_causal_attention(
        q,
        k,
        v,
        scale=8**-0.5,
        attention_mask=mask,
        unpad=core_mod.build_unpad_info(mask),
    )
    for b in range(2):
        idx = mask[b].nonzero().flatten()
        ref = F.scaled_dot_product_attention(
            q[b, idx].transpose(0, 1),
            k[b, idx].repeat_interleave(2, dim=1).transpose(0, 1),
            v[b, idx].repeat_interleave(2, dim=1).transpose(0, 1),
            is_causal=True,
            scale=8**-0.5,
        ).transpose(0, 1)
        torch.testing.assert_close(out[b, idx], ref)
        assert torch.equal(out[b, mask[b] == 0], torch.zeros_like(out[b, mask[b] == 0]))


def _observation(batch: int, *, seq_len: int = 14) -> GR00TN15Observation:
    image_tokens = TINY.num_image_tokens
    ids = torch.randint(
        0, 50, (batch, seq_len), generator=torch.Generator().manual_seed(3)
    )
    ids[:, 2 : 2 + image_tokens] = TINY.image_token_index
    mask = torch.ones(batch, seq_len, dtype=torch.long)
    mask[:, -2:] = 0
    return GR00TN15Observation(
        prompt=[""] * batch,
        pixel_values=torch.rand(batch, 3, 28, 28) * 2 - 1,
        input_ids=ids,
        attention_mask=mask,
        state=torch.rand(batch, 1, TINY.max_state_dim),
        state_mask=torch.ones(batch, 1, TINY.max_state_dim, dtype=torch.bool),
        embodiment_id=torch.tensor([2] * batch),
        noise=torch.randn(batch, TINY.action_horizon, TINY.action_dim),
        step_noise=None,
        batch_size=batch,
        num_cameras=1,
    )


def test_policy_sample_actions_contract():
    policy = GR00TN15PolicyModel(
        _random_model(), model_path="", device=torch.device("cpu")
    )
    obs = _observation(batch=2)
    context = policy.encode_prefix(obs)
    assert context.vl_embs.shape == (2, 14, TINY.backbone_embedding_dim)
    assert context.state_features.shape == (2, 1, TINY.input_embedding_dim)
    result = policy.sample_actions(context, noise=obs.noise, compute_value=True)
    assert result.chains.shape == (2, 5, TINY.action_horizon, TINY.action_dim)
    assert torch.equal(result.chains[:, 0], obs.noise)
    assert torch.equal(result.chains[:, -1], result.actions)
    assert torch.equal(result.log_probs, torch.zeros_like(result.log_probs))
    assert result.value.shape == (2,)
    again = policy.sample_actions(policy.encode_prefix(obs), noise=obs.noise)
    assert torch.equal(again.actions, result.actions)


def test_encode_prefix_rejects_image_token_mismatch():
    policy = GR00TN15PolicyModel(
        _random_model(), model_path="", device=torch.device("cpu")
    )
    obs = _observation(batch=1)
    bad = GR00TN15Observation(
        **{
            **{f: getattr(obs, f) for f in obs.__struct_fields__},
            "pixel_values": obs.pixel_values.repeat(2, 1, 1, 1),
        }
    )
    with pytest.raises(ValueError, match="image token count"):
        policy.encode_prefix(bad)


def test_timestep_buckets_and_eval_step_are_euler():
    assert [
        int(timestep_bucket(i, num_steps=4, buckets=1000, batch_size=1))
        for i in range(4)
    ] == [0, 250, 500, 750]
    x, v = torch.randn(2, 4, 6, dtype=torch.float64), torch.randn(
        2, 4, 6, dtype=torch.float64
    )
    for step in range(4):
        mean, std = flow_step_mean_std(x, v, step=step, num_steps=4, sde=None)
        torch.testing.assert_close(mean, x + v / 4)
        assert torch.equal(std, torch.zeros_like(std))


@pytest.mark.parametrize("method", ["flow_sde", "flow_cps"])
def test_sde_noise_only_on_listed_steps(method):
    x, v = torch.randn(2, 4, 6), torch.randn(2, 4, 6)
    sde = GR00TN15SdeConfig(noise_method=method, noise_level=0.5, sde_steps=(1,))
    stds = [flow_step_mean_std(x, v, step=i, num_steps=4, sde=sde)[1] for i in range(4)]
    assert all(bool((s == 0).all()) for i, s in enumerate(stds) if i != 1)
    assert bool((stds[1] > 0).all())


def test_min_max_normalization_round_trip_and_degenerate_dims():
    stats = {"min": torch.tensor([0.0, 1.0]), "max": torch.tensor([2.0, 1.0])}
    x = torch.tensor([[0.5, 7.0]])
    normed = normalize(x, "min_max", stats)
    assert torch.equal(normed, torch.tensor([[-0.5, 0.0]]))
    assert torch.allclose(unnormalize(normed, "min_max", stats)[..., 0], x[..., 0])


def test_prompt_layout_and_pixels():
    prompt = build_prompt("pick up the bowl", num_images=2, tokens_per_image=3)
    assert prompt.count("<IMG_CONTEXT>") == 6
    assert (
        prompt.index("<image 1><img>")
        < prompt.index("<image 2><img>")
        < prompt.index("pick up")
    )
    assert prompt.endswith("<|im_start|>assistant\n")
    frames = torch.randint(0, 256, (3, 3, 256, 256), dtype=torch.uint8)
    out = eagle_frames(frames, crop_scale=0.95, image_size=224)
    assert out.shape == (3, 3, 224, 224) and out.dtype == torch.uint8
    pixels = eagle_pixel_values(out)
    assert float(pixels.min()) >= -1.0 and float(pixels.max()) <= 1.0
