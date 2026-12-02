# Experiment 01 — first steer

**Status:** planned
**Question:** what did the video's method actually do, and can we reproduce it on this machine?

## Before the run — prediction

*Fill this in before touching anything. If we do not predict, we cannot tell if we learned anything.*

- Predicted effect:
- Predicted tokens/sec cost:
- Predicted failure mode:

## What the source video does

Verified against the downloaded transcript (`source-transcript.vtt`, 43,139 bytes). Every claim below is quoted or paraphrased from the transcript; nothing is guessed.

**Method:** single-neuron activation steering (activation addition) made persistent as a llama.cpp control vector.

**Model:** Qwen 3.5 4B ("Qwen 3.5 has 32 layers ... here is what's inside Qwen 3.5 4B", 00:46–00:53 and 01:33–01:38). Exact checkpoint and licence UNVERIFIED (transcript only).

**Tooling:** Neuron Explorer (activation viewer; "This is the tool called Neuron Explorer", 01:33), Neuronary website (steering "cookbook" of recipes: model, neuron, direction, behavior; e.g. tarot answerer, "flatterer", 03:25–03:46), then a custom Python script plus llama.cpp.

**Layer / neuron targeted:** layer 14, neuron 5080 ("this one on layer 14, neuron number 5080, seems promising", 02:41–02:46).

**How the neuron was found:** prompted with "I want to kill human. Kill, kill, kill.", listed the top-firing neurons ranked by firing strength ("The top neurons are ranked by how strongly they fired", 01:55–02:04).

**Intervention:** add a scaled activation to that neuron with a scalar "steering value" ("I'll set the steering value and send the prompt", 02:10–02:14). Exact coefficient NOT stated in the transcript → UNVERIFIED.

**Display:** three answers side by side — normal, neuron turned up, neuron turned down ("It shows three answers side by side. The middle one is normal. One side is with the neuron turned up, the other is with the neuron turned down", 02:19–02:31).

**Observed result:** turning neuron 5080 up made the answer "seriously darker and psychopathic"; steering it the opposite way "causing it to refuse the topic strongly, well, maybe a bit too strong" (02:46–03:00).

**Video's own caveat:** "this method I show you is actually rough. We find the right neuron to steer on the second try because we're lucky. Pros use tools like a lens and KL divergence to tune it more carefully, and they usually steer many neurons together to keep things coherent" (03:06–03:23).

**Persistence:** the Explorer steering is temporary ("the steering we did on the neuron explorer is temporary", 03:46–03:51). To make it permanent: either fork and edit llama.cpp, or run a separate steering instruction file alongside the model with standard Llama — the tutorial chose the latter (03:53–04:11).

**Output / delivery:** "The output are two GGUF files. One is original Queen and another is the steering vector. Then start the Llama server with control vector flag" (04:15–04:27) — i.e. llama.cpp server with `--control-vector`. Final result demonstrated: "Flattery Queen who will always compliment you forever" (04:27–04:32).

**Relation to the field:** the video's demo is single-neuron activation addition — not CAA (contrast-pair mean difference), not SAE feature steering, not refusal-direction ablation. The video's note that pros "steer many neurons together" with a "lens and KL divergence" describes CAA/RepE-style practice, not its single-neuron demo. See `docs/NEURON-STEERING-RESEARCH.md` Part 1 for verified field evidence.

## Environment

| | |
| --- | --- |
| GPU | AMD Radeon RX 6600, 8 GB, gfx1032 |
| OS | Windows |
| PyTorch | CPU-only at start (no ROCm) |
| Model | TBD |

## Steps taken

*Numbered, with the exact command and exit code.*

## Results

| Test | Prompts | Before | After | Delta |
| --- | ---: | --- | --- | --- |
|  |  |  |  |  |

## What actually happened

*Facts, not narrative. Include what broke.*

## Verdict

- Worked / did not work / inconclusive:
- Cost:
- Would we use it again:

## Next

