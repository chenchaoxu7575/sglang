# Copyright 2025 The RLinf Authors.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Sampling follows RLinf's GR00T N1.5 rollout head
# (rlinf/models/embodiment/gr00t/gr00t_n1d5/gr00t_action_model.py, Apache-2.0)
# on top of Isaac-GR00T's FlowmatchingActionHead (Apache-2.0).
"""GR00T N1.5 policy: prefix encode, per-step velocity, flow-matching loop.

The stage framework drives three calls:
`encode_prefix(obs) -> context`, `denoise_step(context, x_t, timestep) -> v`
(the unit a denoise CUDA graph would capture), and `sample_actions`.
GR00T time runs 0 -> 1 (x_0 is noise), the prefix is backbone features
consumed by DiT cross-attention (no KV cache), and every head is indexed by
an embodiment id.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import msgspec
import torch
from torch import nn

from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n15_core import (
    _KEY_PREFIXES,
    GR00TN15ArchConfig,
    GR00TN15CoreModel,
    build_core_model,
    checkpoint_has_value_head,
    load_core_weights,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
    QWEN3_TOKENIZER_ID,
    GR00TN15Observation,
)

if TYPE_CHECKING:
    from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n15 import (
        GR00TN15PipelineConfig,
    )


class GR00TN15Context(msgspec.Struct, kw_only=True):
    """Per-request prefix state consumed by every denoise step."""

    vl_embs: torch.Tensor  # [B, S, backbone_dim] after vlln + VL self-attention
    state_features: torch.Tensor  # [B, 1, input_embedding_dim]
    embodiment_id: torch.Tensor  # [B] int64
    backbone_features: torch.Tensor | None = None  # [B, S, backbone_dim], pre-vlln


class GR00TN15SdeConfig(msgspec.Struct, frozen=True, kw_only=True):
    """RLinf train-mode exploration noise; steps not listed run the eval ODE update."""

    noise_method: str = "flow_sde"
    noise_level: float = 0.5
    sde_steps: tuple[int, ...] = ()


class GR00TN15ActionResult(msgspec.Struct, kw_only=True):
    actions: torch.Tensor  # [B, T, action_dim] normalized, model dtype
    chains: torch.Tensor  # [B, num_steps + 1, T, action_dim]
    velocities: list[torch.Tensor]
    log_probs: torch.Tensor  # [B, num_steps, T, action_dim]
    value: torch.Tensor | None  # [B]


def timestep_bucket(
    step: int, *, num_steps: int, buckets: int, batch_size: int
) -> torch.Tensor:
    """RLinf `(idx / num_steps * buckets).to(int64)`, computed on CPU as upstream."""
    idx = torch.tensor(step).expand(batch_size)
    return ((idx / float(num_steps)) * buckets).to(torch.int64)


def flow_step_mean_std(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    *,
    step: int,
    num_steps: int,
    sde: GR00TN15SdeConfig | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RLinf `sample_mean_var_val` update in the model dtype.

    The eval branch is x0_pred*(1-(t+dt)) + x1_pred*(t+dt), not x_t + v*dt; the
    two differ in bf16 rounding.
    """
    batch = x_t.shape[0]
    device = x_t.device
    idx = torch.tensor(step).expand(batch)
    timesteps = torch.linspace(0, 1, num_steps + 1, device=device, dtype=x_t.dtype)
    t_input = timesteps[idx][:, None, None].expand_as(x_t)
    delta = (timesteps[idx + 1] - timesteps[idx])[:, None, None].expand_as(x_t)
    x0_pred = x_t - v_t * t_input
    x1_pred = x_t + v_t * (1 - t_input)
    method = "eval" if sde is None or step not in sde.sde_steps else sde.noise_method
    if method == "eval":
        x0_weight = 1 - (t_input + delta)
        x1_weight = t_input + delta
        std = torch.zeros_like(t_input)
    elif method == "flow_sde":
        noise_level = torch.tensor(sde.noise_level).to(device)
        safe_t = torch.where(timesteps == 0, timesteps[1], timesteps)
        sigmas = noise_level * torch.sqrt((1 - timesteps) / safe_t)[:-1]
        sigma_i = sigmas[idx][:, None, None].expand_as(x_t)
        x0_weight = (
            torch.ones_like(t_input)
            - (t_input + delta)
            - sigma_i**2 * delta / (2 * (1 - t_input))
        )
        x1_weight = t_input + delta
        std = torch.sqrt(delta) * sigma_i
    elif method == "flow_cps":
        noise_level = torch.tensor(sde.noise_level).to(device)
        cos_term = torch.cos(torch.pi * noise_level / 2).to(device)
        sin_term = torch.sin(torch.pi * noise_level / 2).to(device)
        x0_weight = (torch.ones_like(t_input) - (t_input + delta)) * cos_term
        x1_weight = t_input + delta
        std = (1 - (t_input + delta)) * sin_term
    else:
        raise ValueError(f"Unsupported GR00T N1.5 noise method {method!r}")
    return x0_pred * x0_weight + x1_pred * x1_weight, std


def gaussian_log_prob(
    sample: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """RLinf `get_logprob_norm` (non-safe branch); sigma == 0 gives 0."""
    mask = sigma == 0
    sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
    constant = -torch.log(sigma_safe) - 0.5 * torch.log(
        2 * torch.pi * torch.ones_like(sample)
    )
    exponent = -0.5 * torch.pow((sample - mu) / sigma_safe, 2)
    return torch.where(mask, torch.zeros_like(constant), constant + exponent)


def resolve_tokenizer_path(model_path: str | Path, explicit: str | None) -> str:
    """Explicit path or hub id, else a tokenizer copy inside the checkpoint, else
    the installed gr00t package's Eagle dir (located on disk, never imported),
    else the Qwen3 hub tokenizer, which equals Eagle's once its tokens are added."""
    if explicit:
        return explicit
    model_dir = Path(model_path)
    candidates = [model_dir / "eagle2_hg_model", model_dir / "tokenizer"]
    spec = importlib.util.find_spec("gr00t")
    if spec is not None and spec.submodule_search_locations:
        for root in spec.submodule_search_locations:
            candidates.append(Path(root) / "model" / "backbone" / "eagle2_hg_model")
    for path in candidates:
        if (path / "tokenizer_config.json").is_file():
            return str(path)
    return QWEN3_TOKENIZER_ID


VALUE_HEAD_PREFIX = "action_head.value_head."


def checkpoint_param_names_mapping(prefix: str) -> dict[str, str]:
    """Regex map from GR00T checkpoint keys to `prefix` + core parameter names.

    Same table as `map_checkpoint_key`; keys it skips (SigLIP pooling head,
    lm_head) match no pattern.
    """
    skipped = [src for src, dst in _KEY_PREFIXES if dst is None]
    mapping = {}
    for src, dst in _KEY_PREFIXES:
        if dst is None:
            continue
        nested = [re.escape(s[len(src) :]) for s in skipped if s.startswith(src)]
        guard = f"(?!{'|'.join(nested)})" if nested else ""
        mapping[rf"^{re.escape(src)}{guard}(.*)$"] = rf"{prefix}{dst}\1"
    return mapping


class GR00TN15PolicyModel(nn.Module):
    """Runtime wrapper; owns the core network and the sampling loop.

    Live parameters are `core.<name>`. `param_names_mapping` lets SGLang's
    weight-update path take GR00T checkpoint keys (what an RL actor holds).
    """

    param_names_mapping = checkpoint_param_names_mapping("core.")

    def __init__(
        self, core: GR00TN15CoreModel, *, model_path: str, device: torch.device
    ):
        super().__init__()
        self.core = core
        self.cfg = core.cfg
        self.model_path = model_path
        self.device = device
        self.dtype = core.mlp1.weight.dtype

    @classmethod
    def load(
        cls,
        local_path: str | Path,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        value_head_path: str | Path | None = None,
        with_value_head: bool = False,
    ) -> GR00TN15PolicyModel:
        """Load from a local checkpoint dir (config.json + *.safetensors).

        The value head comes from `value_head_path` or the checkpoint. With
        `with_value_head` and neither source it is allocated zero-filled, for
        a trainer to push through the weight-update API.
        """
        local_path = Path(local_path)
        with open(local_path / "config.json", encoding="utf-8") as f:
            arch = GR00TN15ArchConfig.from_checkpoint_config(json.load(f))
        files = sorted(local_path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No *.safetensors under {local_path}")
        extra = [Path(value_head_path)] if value_head_path is not None else []
        has_value_weights = bool(extra) or checkpoint_has_value_head(files)
        core = build_core_model(
            arch,
            device=device,
            dtype=dtype,
            with_value_head=with_value_head or has_value_weights,
        )
        missing = load_core_weights(core, [*files, *extra], strict=False)
        if not has_value_weights:
            unloaded = [n for n in missing if n.startswith(VALUE_HEAD_PREFIX)]
            with torch.no_grad():
                for name in unloaded:
                    core.get_parameter(name).zero_()
            missing = [n for n in missing if n not in unloaded]
        if missing:
            raise ValueError(
                f"GR00T N1.5 checkpoint is missing {len(missing)} tensors: {missing[:8]}"
            )
        return cls(core, model_path=str(local_path), device=device)

    @classmethod
    def from_pretrained(
        cls, model_path: str, config: GR00TN15PipelineConfig
    ) -> GR00TN15PolicyModel:
        from sglang.multimodal_gen.runtime.platforms import current_platform
        from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
            maybe_download_model,
        )

        local_path = maybe_download_model(
            model_path,
            force_diffusers_model=False,
            allow_patterns=["*.json", "*.safetensors", "experiment_cfg/*"],
        )
        return cls.load(
            local_path,
            device=torch.device(current_platform.device_type),
            dtype=config.torch_dtype(),
            value_head_path=config.value_head_path,
            with_value_head=config.with_value_head,
        )

    @torch.no_grad()
    def encode_prefix(self, observation: GR00TN15Observation) -> GR00TN15Context:
        """Backbone + VL self-attention + state encoder; inputs cast as RLinf does (fp32 -> bf16)."""
        input_ids = observation.input_ids.to(self.device)
        expected = observation.pixel_values.shape[0] * self.cfg.num_image_tokens
        if int((observation.input_ids == self.cfg.image_token_index).sum()) != expected:
            raise ValueError("GR00T N1.5 image token count does not match pixel_values")
        embodiment_id = observation.embodiment_id.to(self.device)
        state = observation.state.to(self.device, dtype=self.dtype)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            backbone = self.core.forward_backbone(
                pixel_values=observation.pixel_values.to(self.device, dtype=self.dtype),
                input_ids=input_ids,
                attention_mask=observation.attention_mask.to(self.device),
            )
            vl_embs = self.core.process_backbone(backbone)
        return GR00TN15Context(
            vl_embs=vl_embs,
            state_features=self.core.encode_state(state, embodiment_id),
            embodiment_id=embodiment_id,
            backbone_features=backbone,
        )

    @torch.no_grad()
    def denoise_step(
        self, context: GR00TN15Context, x_t: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        """Velocity at bucketed `timestep` ([B] int64); pure function of its inputs."""
        with set_forward_context(current_timestep=0, attn_metadata=None):
            return self.core.action_head.velocity(
                vl_embs=context.vl_embs,
                state_features=context.state_features,
                x_t=x_t,
                timestep=timestep,
                embodiment_id=context.embodiment_id,
            )

    def sample_noise(
        self, batch_size: int, *, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        return torch.randn(
            batch_size,
            self.cfg.action_horizon,
            self.cfg.action_dim,
            generator=generator,
            device=self.device,
            dtype=self.dtype,
        )

    @torch.no_grad()
    def sample_actions(
        self,
        context: GR00TN15Context,
        *,
        noise: torch.Tensor | None = None,
        step_noise: torch.Tensor | None = None,
        num_steps: int | None = None,
        sde: GR00TN15SdeConfig | None = None,
        generator: torch.Generator | None = None,
        compute_value: bool = False,
    ) -> GR00TN15ActionResult:
        """Integrate t: 0 -> 1. `step_noise[:, i]` feeds step i; only SDE steps use it."""
        batch = context.vl_embs.shape[0]
        num_steps = num_steps or self.cfg.num_inference_timesteps
        if noise is None:
            x_t = self.sample_noise(batch, generator=generator)
        else:
            x_t = noise.to(self.device, dtype=self.dtype)
        chains, velocities, log_probs = [x_t], [], []
        for step in range(num_steps):
            timestep = timestep_bucket(
                step,
                num_steps=num_steps,
                buckets=self.cfg.num_timestep_buckets,
                batch_size=batch,
            ).to(self.device)
            v_t = self.denoise_step(context, x_t, timestep)
            mean, std = flow_step_mean_std(
                x_t, v_t, step=step, num_steps=num_steps, sde=sde
            )
            if sde is not None and step in sde.sde_steps:
                eps = (
                    step_noise[:, step].to(self.device, dtype=self.dtype)
                    if step_noise is not None
                    else torch.randn(
                        x_t.shape,
                        generator=generator,
                        device=self.device,
                        dtype=self.dtype,
                    )
                )
                x_t = mean + eps * std
            else:
                # std is exactly zero on ODE steps; RLinf's `mean + eps * 0` equals mean.
                x_t = mean
            log_probs.append(gaussian_log_prob(x_t, mean, std))
            chains.append(x_t)
            velocities.append(v_t)
        value = None
        if compute_value:
            value = self.core.action_head.value(context.vl_embs, context.state_features)
        return GR00TN15ActionResult(
            actions=x_t,
            chains=torch.stack(chains, dim=1),
            velocities=velocities,
            log_probs=torch.stack(log_probs, dim=1),
            value=value,
        )


__all__ = [
    "checkpoint_param_names_mapping",
    "GR00TN15ActionResult",
    "GR00TN15Context",
    "GR00TN15PolicyModel",
    "GR00TN15SdeConfig",
    "flow_step_mean_std",
    "resolve_tokenizer_path",
    "timestep_bucket",
]
