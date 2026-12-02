# Lab — Neuron Steering

**Question:** can we change what a model does by editing its activations at inference time, without retraining?

**Status:** first experiment scheduled. Nothing measured yet.

## Why this lab exists

Steering is the cheapest possible intervention. Fine-tuning needs a dataset, a GPU budget and a training run. Steering needs one forward pass and a direction vector. If it works even half as well as the papers claim, it changes what a small 8 GB card can do.

## The hypothesis to test first

From the technique in *"How to Edit an AI's Brain (Neuron Steering for Beginners)"* (Red Stapler, 4:39, source transcript attached to the first experiment):

A model's internal activations encode concepts as **directions**. If you find the direction for a concept, you can add or remove it and change the output behaviour — without touching the weights.

## The three things we want measured

1. **Does it steer at all?** Add the "refusal" direction and see if a compliant model starts refusing. Remove it and see if a refusing model complies.
2. **Does it cost anything?** Tokens/sec before and after, on the RX 6600.
3. **Does it generalise?** 20 prompts, not 1. A technique that works on one sentence is noise.

## Hardware reality

This machine is an **AMD RX 6600, 8 GB, RDNA2 (gfx1032), Windows**, with CPU-only PyTorch. Most steering tutorials assume CUDA. The first experiment must therefore also answer: *what steering tooling actually runs on this card?*

## Experiment list

| # | Experiment | Question | Status |
| --- | --- | --- | --- |
| 01 | [`01-first-steer`](experiments/01-first-steer/) | What did the video's method actually do, and can we reproduce it on this machine? | researched — method verified from transcript; reproduction ruled out on this hardware (CPU-only, 8 GB RX 6600; see docs/NEURON-STEERING-RESEARCH.md Part 2) |
| 02 | `planned` | Reproduce the video's steer (Qwen3-4B, layer 14 neuron 5080, control vector) on CUDA hardware; run CAA/ActAdd contrast-pair extraction | planned — blocked until a CUDA-capable machine is available (RTX 3060 12 GB / 4060 Ti 16 GB or Colab T4 minimum) |

## References

- Source video: `https://youtu.be/zupK-baYhXQ` — *How to Edit an AI's Brain (Neuron Steering for Beginners)*, Red Stapler
- Transcript: kept with experiment 01 (`experiments/01-first-steer/source-transcript.vtt`)
- Research: `docs/NEURON-STEERING-RESEARCH.md` — verified method, field evidence (ActAdd, CAA, RepE, SAE feature steering, refusal-direction ablation), RX 6600 verdict, Overbook relevance verdict
