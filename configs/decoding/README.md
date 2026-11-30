# Decoding files

The local inference servers read these files. `src/dllm_judges/runner/conf.py` points at them.

- `diffusiongemma/generation_config.json` is the generation config of `google/diffusiongemma-26B-A4B-it` with
  `t_max` and `t_min` set to 0.7. Every other value is the model's own. vLLM rejects a temperature in the request
  for diffusion models, so the constant temperature of the CALM protocol goes in this file.
- `llada21flash/joint_threshold.yaml` holds the Quality Mode of the LLaDA2.1 model card for SGLang's
  `--dllm-algorithm-config`: threshold 0.7, editing threshold 0.5, 16 post-edit steps and blocks of 32 tokens.
- `llada21flash/joint_threshold_sampling.py` adds the sampling rule of the official LLaDA code to SGLang as a new
  algorithm. SGLang's own `JointThreshold` ignores the temperature of the request, and this one uses it.
  `scripts/install_judge_envs.sh` copies the file into the SGLang environment.
