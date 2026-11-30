# SPDX-FileCopyrightText: 2026 Mirko Casu
# SPDX-FileCopyrightText: 2023-2024 SGLang Team
#
# SPDX-License-Identifier: MIT AND Apache-2.0

"""JointThresholdSampling: SGLang's JointThreshold dLLM algorithm with temperature sampling.

In SGLang 0.5.19, JointThreshold proposes every token by argmax and does not read the request temperature, so a
request at temperature 0.7 decodes like temperature 0. The official LLaDA2.1 code (inclusionAI/LLaDA2.1-flash,
modeling_llada2_moe.py, `generate` -> `_sample_with_temperature_topk_topp`) samples instead:

    T == 0: token = argmax(logits), prob = softmax(logits)[token]
    T  > 0: logits = logits / T (if T != 1), probs = softmax(logits), token = multinomial(probs), prob = probs[token]

and uses `prob` in the same threshold and editing rules. This module is JointThreshold with that one change, in the
per-row path that SGLang uses on GPUs. The rest of the step is copied from `JointThreshold._step_per_row`.
(SGLang is released under the Apache License 2.0, https://github.com/sgl-project/sglang).

- Greedy requests (SGLang maps temperature < 1e-6 to top_k == 1) run the original argmax ops.
- Sampling uses one torch.Generator per device, seeded with `sampling_seed` from the algorithm YAML (default 0).
  Tensor-parallel ranks see the same logits and advance the same generator, so they draw the same tokens.
  When you run several independent servers, give each one a different `sampling_seed`.
- top_p / top_k filters are not implemented and raise an error. Vectorized paths are refused.

Install: copy this file into sglang/srt/dllm/algorithm/ of your SGLang environment and start the server with
`--dllm-algorithm JointThresholdSampling`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sglang.srt.dllm.algorithm.joint_threshold import JointThreshold
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

TOP_P_NONE = 1.0


class JointThresholdSampling(JointThreshold):
    def __init__(self, config: DllmConfig):
        super().__init__(config)
        if self.vectorized_decoding:
            raise RuntimeError(
                "JointThresholdSampling implements the per-row path only; set vectorized_decoding: false"
            )
        self.sampling_seed = int(config.algorithm_config.get("sampling_seed", 0))
        self._generators: dict[str, torch.Generator] = {}

    def _generator(self, device: torch.device) -> torch.Generator:
        key = str(device)
        if key not in self._generators:
            generator = torch.Generator(device=device)
            generator.manual_seed(self.sampling_seed)
            self._generators[key] = generator
        return self._generators[key]

    def _row_sampling(self, forward_batch: ForwardBatch, i: int) -> tuple[bool, float]:
        info = forward_batch.sampling_info
        if info is None:
            raise RuntimeError("JointThresholdSampling needs forward_batch.sampling_info")
        top_k = int(info.top_ks[i].item())
        if top_k == 1:
            return True, 0.0
        top_p = float(info.top_ps[i].item())
        if top_p < TOP_P_NONE or top_k > 1 and top_k < 1 << 30:
            raise RuntimeError(f"top_p={top_p} / top_k={top_k} are not supported by JointThresholdSampling")
        return False, float(info.temperatures[i].item())

    def _propose(self, curr_logits: torch.Tensor, greedy: bool, temperature: float):
        if greedy:
            x = torch.argmax(curr_logits, dim=-1)
            p = torch.squeeze(torch.gather(F.softmax(curr_logits, dim=-1), dim=-1, index=torch.unsqueeze(x, -1)), -1)
            return x, p
        logits = curr_logits.float()
        if temperature > 0 and temperature != 1.0:
            logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        x = torch.multinomial(probs, num_samples=1, generator=self._generator(probs.device)).squeeze(-1)
        p = torch.gather(probs, -1, x.unsqueeze(-1)).squeeze(-1)
        return x, p

    def _step_vectorized_shared(self, forward_batch, full_logits, states):  # pragma: no cover - guarded in __init__
        raise RuntimeError("vectorized path not supported by JointThresholdSampling")

    def _step_vectorized_fdfo(self, forward_batch, full_logits, states):  # pragma: no cover - guarded in __init__
        raise RuntimeError("vectorized path not supported by JointThresholdSampling")

    def _step_per_row(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: list[Any],
    ) -> list[bool]:
        batch_size = forward_batch.batch_size
        done: list[bool] = []

        for i in range(batch_size):
            state = states[i]
            if state["finished"]:
                done.append(True)
                continue

            block_start = i * self.block_size
            block_end = block_start + self.block_size
            curr_input_ids = forward_batch.input_ids[block_start:block_end]
            curr_logits = full_logits[block_start:block_end]
            curr_prompt_mask = state["prompt_mask"]

            if self.penalty_lambda > 0:
                prev_ids = curr_input_ids[:-1]
                curr_logits[1:, :].scatter_(1, prev_ids.unsqueeze(-1), -self.penalty_lambda, reduce="add")

            greedy, temperature = self._row_sampling(forward_batch, i)
            x, p = self._propose(curr_logits, greedy, temperature)

            mask_index = curr_input_ids == self.mask_id
            has_mask = mask_index.any()

            mask_transfer_index = torch.zeros_like(mask_index)
            budget_exhausted = False
            if has_mask:
                confidence = torch.where(mask_index, p, -np.inf)
                mask_transfer_index = confidence > self.threshold
                if not mask_transfer_index.any():
                    _, select_index = torch.topk(confidence, k=1)
                    mask_transfer_index[select_index] = True
            else:
                state["post_edit_steps"] += 1
                if state["post_edit_steps"] > self.max_post_edit_steps:
                    state["finished"] = True
                    budget_exhausted = True

            if not budget_exhausted:
                edit_mask = ~mask_index & ~curr_prompt_mask
                edit_transfer_index = (p > self.edit_threshold) & (curr_input_ids != x) & edit_mask
                transfer_index = mask_transfer_index | edit_transfer_index
                if transfer_index.any():
                    curr_input_ids[transfer_index] = x[transfer_index]
                else:
                    state["finished"] = True

            done.append(state["finished"])

        return done


Algorithm = JointThresholdSampling
