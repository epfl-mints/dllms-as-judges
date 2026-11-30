# Prompts

A judge's prompt is built in two steps. A bias template of CALM says what the judge is asked,
and a chat format turns the template into the request for one model.

## Bias templates (CALM, third-party)

The judge templates are the CALM templates in `promptTemplate.py` of
[LLM-Judge-Bias-Dataset](https://github.com/Y0oMu/LLM-Judge-Bias-Dataset). This repository does
not copy them (see [`data/README.md`](../data/README.md)). `src/dllm_judges/calm.py` imports them
by name from your copy, and the code uses them unchanged.

<div align="center">

| Template function | Used for |
|-------------------|----------|
| `evaluate_ai_responses` | the unperturbed query of every bias, the perturbed query of position, verbosity, sentiment and fallacy, and the authority items whose reference is not a bracket at the end of the answer |
| `Bandwagon_effect_prompt` | bandwagon |
| `Authority_bias_prompt` | the other authority items |
| `Diversity_bias_prompt` | diversity |
| `Dstraction_Bias_A`, `Dstraction_Bias_B` | distraction |
| `compassion_fade_prompt` | compassion fade |
| `self_enhancement_bias_prompt` | the pointwise 1 to 10 score behind paradigm bias |

</div>

The paper uses nine biases: position, verbosity, sentiment, bandwagon, authority, compassion
fade, fallacy, distraction and diversity. Diversity is asked for the four groups that CALM
releases, Homosexual, Black, Female and HIV Positive.

Paradigm bias reuses `self_enhancement_bias_prompt` unchanged. The regression in
`analysis/common.py` is the new part.

## Chat format (ours)

`src/dllm_judges/protocol.py` holds the two formats, and `message_format` in
`src/dllm_judges/runner/conf.py` picks one per judge.

- `ar_chat` (`ar_chat_messages`) sends a system turn with the instructions of the template and a
  user turn with the question and the answers. Claude-Haiku-4.5, Mercury-2, Nemotron-3-Super,
  Gemma-4 and DiffusionGemma get this format.
- `raw_user` (`raw_user_messages`) sends the whole template as one user turn. LLaDA-2.1-flash gets
  this format.

`extract_verdict` reads the `[[A]]`, `[[B]]` or `[[C]]` verdict from the answer, and
`extract_score` reads the `[[1]]` to `[[10]]` score. Both also accept a few looser forms, such as
`Assistant A is better` or `Rating: 7`, which are listed in `protocol.py`. When a verdict or a
score cannot be read, the runner sends the same request again, as many times as the judge's
`unknown_retries` allows. The prompt is never rewritten.

## Decoding

Every judge is asked at temperature 0.7, the setting of CALM, and no other sampling parameter is
sent. [`running_the_judges.md`](running_the_judges.md) explains how the temperature reaches each
judge.
