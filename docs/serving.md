# Serving and developing llm-infer

[Local quickstart](../README.md#run-locally) · [Architecture](architecture.md) · [Benchmarks](benchmark.md)

## Device defaults and API

The server picks defaults based on the device and weight precision.

| Device | Weights | Attention | Decode | Prefix cache and speculation |
| --- | --- | --- | --- | --- |
| CPU (default) | fp16 | `torch_sdpa` | eager, with prompt-lookup speculation | on |
| CUDA with `--dtype bfloat16` | bf16 | FlashInfer | 8-step decode windows on piecewise and grouped CUDA graphs, fused RMSNorm and RoPE | off |

- On CPU, fp16 is about 12% faster than fp32, with byte-identical output on the 8-turn chat
  benchmark. `--dtype float32` gives the exact fp32 reference config.
- On CUDA, the fp32 default is the reference config. `--dtype bfloat16` (or `float16`) selects
  FlashInfer, which needs the `gpu` extra (`uv sync --extra serving --extra gpu`). Pass
  `--attention-backend torch_naive` to opt out.
- On CUDA bf16 or fp16, the fused kernels add about 40 s of compile time to a cold start.
  `--no-fused-elementwise` skips it.
- Every automatic choice has an explicit flag or a `--no-*` override.

Engine flags include `--block-size`, `--num-blocks`, `--decode-window-size` (decode steps per EOS host
sync, where 1 syncs every step), `--prefill-chunk-size`, `--preemption-policy`,
`--prompt-lookup-speculative`, and `--prefix-cache`. See
`uv run python -m llm_infer.serve --help`.

The server supports a small, stateless subset of the Responses API. It exposes `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`,
`GET /v1/models`, `GET /metrics`, and `/` for the chat UI. The UI has a throughput bench mode
that streams 8 or 16 concurrent prompts and compares concurrent against sequential wall time. Its
base-URL field can point at a remote deployment.

Set the OpenAI Python client’s `base_url` to `http://127.0.0.1:8000/v1` and use the model ID
from `GET /v1/models`. The client accepts a placeholder API key. The server ignores it.

## Modal deployment

The [Modal server](../scripts/modal_esme_serve.py) reads a staged bundle from a shared volume.
Its module docstring covers initial staging. The benchmark scripts locate the local bundle via `--bundle-path`, then `ESME_BUNDLE_PATH`, then the sibling
checkout `../esme-posttrain/exports/esme-214m-chat`.

`modal deploy scripts/modal_esme_serve.py` requires explicit approval because GPU time costs
money. The service scales to zero when idle and allows cross-origin requests from the local UI.
The API has no built-in authentication.

## Backends

- `esme`: Esme export bundles. It serves through the paged KV engine path and is checked against
  the full-recompute `PretrainBundleModel.logits()` reference. `dense` is an alias for the same
  loader.
- `qwen`: an independent HuggingFace reference backend for `Qwen/Qwen2.5-Coder-3B-Instruct` at
  revision `488639f1ff808d1d3d0ba301aef8c11461451ec5`, used to catch correctness regressions.

## Development

Use Python 3.13, `uv`, and Node 24. CI uses the same `make check` command.

```bash
make install
make check
```

[AGENTS.md](../AGENTS.md#commands) lists every check and command.

## Documentation

- [docs/writeup.md](writeup.md): two-page account of the experiments and what they decided.
- [docs/findings.md](findings.md): research log, one entry per experiment.
- [docs/architecture.md](architecture.md): runtime flows and module ownership.
- [docs/benchmark.md](benchmark.md): benchmark method and every row's reference status.
- [docs/scoping.md](scoping.md): scope, non-goals, and the reference policy.
- [docs/serving-eval.md](serving-eval.md): the HTTP serving evaluation harness.
- [docs/fixture-format.md](fixture-format.md): the golden fixture format.
- [visualizer/README.md](../visualizer/README.md): the KV trace replay UI, which replays traces from
  `InferenceEngine(trace=...)`.

## Related Repositories

`llm-infer` is one part of the Esme chain. The
[full-lifecycle retrospective](https://github.com/adamthuvesen/esme-pretrain/blob/main/docs/retrospective.md)
walks the whole chain, with every claim linked to a committed artifact.

- [`esme-pretrain`](https://github.com/adamthuvesen/esme-pretrain): trains `Esme-214M-Base` from
  scratch.
- [`esme-posttrain`](https://github.com/adamthuvesen/esme-posttrain): adapts the base checkpoint
  with SFT, DPO, and verifier-backed RLVR.
- [`llm-rlvr`](https://github.com/adamthuvesen/llm-rlvr): a reusable RLVR harness with text-to-SQL
  as the reference task.
- [`grpo-decomp`](https://github.com/adamthuvesen/grpo-decomp): measures where GRPO gains come
  from, separating reliability from new capability.

## References

- Kwon et al., [_Efficient Memory Management for Large Language Model Serving with PagedAttention_](https://arxiv.org/abs/2309.06180), 2023.
- Yu et al., [_Orca: A Distributed Serving System for Transformer-Based Generative Models_](https://www.usenix.org/conference/osdi22/presentation/yu), 2022.
- Agrawal et al., [_Efficient LLM Inference via Chunked Prefills_](https://dl.acm.org/doi/10.1145/3759441.3759444), 2025.
- Leviathan et al., [_Fast Inference from Transformers via Speculative Decoding_](https://arxiv.org/abs/2211.17192), 2023.
- Dao, [_FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning_](https://arxiv.org/abs/2307.08691), 2023.
- OpenTelemetry, [_Traces_](https://opentelemetry.io/docs/concepts/signals/traces/).
