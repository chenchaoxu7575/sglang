# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch

from sglang.multimodal_gen.configs.pipeline_configs.base import (
    ModelTaskType,
    PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
    GR00TN15ProcessorConfig,
)

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


# Dataclass because PipelineConfig is one; new standalone containers use msgspec.
@dataclass
class GR00TN15PipelineConfig(PipelineConfig):
    """NVIDIA GR00T N1.5 (Eagle 2.5 + flow-matching DiT) action policies."""

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    should_use_guidance: bool = False
    enable_autocast: bool = False

    embodiment_tag: str = "libero_franka"
    # RLinf rl_head_config.padding_value; pad tokens reach the unmasked action head.
    max_seq_len: int = 570
    default_num_inference_steps: int = 4
    # Eagle 2.5 tokenizer dir; see resolve_tokenizer_path for the fallbacks.
    tokenizer_path: str | None = None
    # RLinf critic head weights when the checkpoint has none.
    value_head_path: str | None = None
    state_bf16_roundtrip: bool = True
    materialize_dtype: str = "bf16"

    def torch_dtype(self) -> torch.dtype:
        return _DTYPES[self.materialize_dtype]

    def processor_config(self) -> GR00TN15ProcessorConfig:
        return GR00TN15ProcessorConfig(
            embodiment_tag=self.embodiment_tag,
            max_seq_len=self.max_seq_len,
            num_inference_steps=self.default_num_inference_steps,
            state_bf16_roundtrip=self.state_bf16_roundtrip,
        )

    def supports_dynamic_batching(self) -> bool:
        # Batch-level left padding changes every sample's pad positions, which
        # the unmasked action head sees; batching is not output-invariant.
        return False

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        return ModelDeploymentConfig()
