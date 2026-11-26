# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.5 metadata for the generic action endpoint."""

from __future__ import annotations

from typing import Any

import msgspec

from sglang.multimodal_gen.configs.sample.gr00t_n15 import (
    ACTION_SPACES,
    PREPROCESSED_FIELDS,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15 import (
    ENV_ACTION_CONVERTERS,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
    EMBODIMENT_LAYOUTS,
    EMBODIMENT_TAG_TO_ID,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


def gr00t_n15_action_metadata(server_args: ServerArgs) -> dict[str, Any]:
    config = server_args.pipeline_config
    layout = EMBODIMENT_LAYOUTS[config.embodiment_tag]
    return {
        "object": "action.metadata",
        "model": server_args.served_model_name,
        "model_path": server_args.model_path,
        "policy_family": config.policy_family,
        "input": {
            "image_keys": list(layout.video_keys),
            "image_dtype": "uint8",
            "state_keys": list(layout.state_keys),
            "embodiment_tag": config.embodiment_tag,
            "embodiment_id": EMBODIMENT_TAG_TO_ID[config.embodiment_tag],
            "max_seq_len": config.max_seq_len,
            "preprocessed_fields": ["state", *PREPROCESSED_FIELDS],
        },
        "output": {
            "action_type": "continuous",
            "action_horizon": config.action_horizon,
            "action_dim": config.action_dim,
            "action_keys": list(layout.action_keys),
            "action_spaces": [
                space
                for space in ACTION_SPACES
                if space != "env" or config.embodiment_tag in ENV_ACTION_CONVERTERS
            ],
            "dtype": "float32",
        },
        "runtime": {
            "materialize_dtype": config.materialize_dtype,
            "numerics_profile": config.numerics_profile,
            "perf": msgspec.to_builtins(config.perf_config()),
            "gpu_preprocess": config.enable_gpu_preprocess,
            "prompt_cache_size": config.prompt_cache_size,
            "parallelism": {"num_gpus": server_args.num_gpus},
        },
        "defaults": {
            "num_inference_steps": config.default_num_inference_steps,
            "action_space": "raw",
            "prefix_cache": False,
            "cuda_graph": config.enable_backbone_cuda_graph
            or config.enable_action_cuda_graph,
        },
        "capabilities": {
            # One request = one batch of N observations, never merged with others.
            "batch_inputs": True,
            "cross_request_batching": False,
            "multiple_candidates": False,
            "realtime_websocket": True,
            "openpi_websocket": False,
            "sde_sampling": True,
        },
    }
