# Docs

These docs explain the code in this repository, with only the hardware
detail needed to use it.
Anything the code states (versions, options, defaults) is read from the
code itself; the docs point to where. Rules for writing them:
[CLAUDE.md](../CLAUDE.md#documentation-policy).

| Doc | What it explains |
| --- | --- |
| [volta.md](volta.md) | The Volta chip: what it can and can't do, and what the code does about it |
| [patch-header.md](patch-header.md) | How a change is made: plugin code vs. vLLM patches, kill switches, the patch workflow |
| [pins.md](pins.md) | Which versions are fixed, where, and how to move to a new vLLM release |
| [nix.md](nix.md) | Using the flake and its NixOS modules, model settings, GGUF models and the Qwen4 MTP file, the Qwen4 NVFP4 KV cache, Qwen4 CUDA graphs, kill switches, Inkling 2 rules, the GEMM tuning table, LMCache, the Flint weights, making the Glimmer NVFP4 checkpoint |
| [checks.md](checks.md) | Test tiers (unit, GPU) and where each runs; testing the code on a Volta GPU, including the GPU gate and the Inkling 2 gate |
| [release.md](release.md) | The `latest` branch and when it moves |
