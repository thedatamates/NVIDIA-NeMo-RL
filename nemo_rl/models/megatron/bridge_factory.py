# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional direct bridge factory support for downstream Megatron users."""

from __future__ import annotations

import importlib
from typing import Any

from transformers.configuration_utils import PretrainedConfig

from nemo_rl.models.policy import MegatronConfig


def bridge_from_hf_config(
    config: PretrainedConfig,
    megatron_config: MegatronConfig | None,
):
    factory_cls = _bridge_factory_cls(megatron_config)
    if factory_cls is None:
        from megatron.bridge import AutoBridge

        return AutoBridge.from_hf_config(config)
    return factory_cls.from_hf_config(config, megatron_config=megatron_config)


def bridge_from_hf_pretrained(
    path: str,
    megatron_config: MegatronConfig | None,
    **kwargs: Any,
):
    factory_cls = _bridge_factory_cls(megatron_config)
    if factory_cls is None:
        from megatron.bridge import AutoBridge

        return AutoBridge.from_hf_pretrained(path, **kwargs)
    return factory_cls.from_hf_pretrained(
        path,
        megatron_config=megatron_config,
        **kwargs,
    )


def _bridge_factory_cls(megatron_config: MegatronConfig | None):
    fqn = _bridge_factory_fqn(megatron_config)
    if not fqn:
        return None
    module_name, _, attr_name = fqn.rpartition(".")
    if not module_name or not attr_name:
        raise ValueError(
            f"Invalid bridge_factory_cls_fqn={fqn!r}; expected module.Class"
        )
    return getattr(importlib.import_module(module_name), attr_name)


def _bridge_factory_fqn(megatron_config: MegatronConfig | None) -> str | None:
    if megatron_config is None:
        return None
    return megatron_config.get("bridge_factory_cls_fqn")
