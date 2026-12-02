# Machine-Ai-Lab

A lab for hands-on experiments that edit the internals of AI models — not prompt engineering, not fine-tuning, but direct intervention in the model's weights, activations and representations.

## What this is

Every direction of AI work has a different unit of change:

| Unit of change | What you edit | Where it lives |
| --- | --- | --- |
| Prompting | the input | outside the model |
| RAG | the context | outside the model |
| Fine-tuning | the weights | the model, retrained |
| **Steering** | **activations and directions** | **the model, at inference** |

This lab works on the fourth one: editing behaviour without retraining.

## Structure

```
labs/                 one folder per lab (a lab is a topic of experiments)
  <lab-name>/
    README.md         what this lab studies, the question it answers
    docs/             research: the technique, its sources, its limits
    experiments/      one folder per experiment, each with expected + actual
    results/          measured outcomes, tables, plots
    notes/            lessons that survived
tools/                shared scripts used across labs
references/           papers, model cards, external sources (by pointer)
```

## Labs

| Lab | Question |
| --- | --- |
| [`neuron-steering`](labs/neuron-steering/README.md) | Can we change a model's behaviour by editing activations, without retraining? |

## Rules

- Every experiment records what was predicted before the run, and what actually happened.
- A technique that only works on a demo sentence is not working.
- Numbers come from runs, never from a blog post.
- Nothing is copied into this repo; external sources are referenced by pointer.
