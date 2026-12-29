# llm-infer

![License](https://img.shields.io/github/license/adamthuvesen/llm-infer) ![Python](https://img.shields.io/badge/python-3.13-blue)

An LLM inference engine built from scratch to measure how individual serving techniques
affect throughput on a 214M-parameter model.

On one A100, `llm-infer` reached **62–83% of vLLM’s throughput** serving `Esme-214M-Chat`
on the same host. This is a research project, not a production server.

## What it does

- **Paged KV cache** allocates blocks on demand and uses copy-on-write for shared blocks.
- **Continuous batching** admits new requests during decode, with ragged or chunked prefill.
- **Prefix caching** reuses shared prompt blocks across requests and follow-up chat turns.
- **Request preemption** frees KV blocks under pressure and resumes by recomputing from saved tokens.
- **CUDA graphs** replay decode in pieces or capture all layers together, including KV writes and FlashInfer attention.
- **Fused kernels** use `torch.compile` for RMSNorm and RoPE, cutting graphed decode step time by [37–44%](docs/findings.md#23-fused-elementwise-kernels-on-full-depth-graphs-predictions-registered-before-the-run).
- **Prompt-lookup speculative decoding** runs by default on CPU. It [slowed down CUDA](docs/findings.md#22-prompt-lookup-speculation-on-the-cuda-engine-predictions-registered-before-the-run), so it’s off there.
- **OpenAI-compatible serving** supports Chat Completions, Completions and a stateless subset of Responses.

## Throughput on one A100

`llm-infer` and vLLM 0.24.0 ran on the same A100 PCIe 80 GB with different PyTorch and CUDA versions.

- **Workload** — one 256-token prompt repeated across the batch, 128 new tokens per request, EOS ignored, prefix caching off.
- **Timing** — median output tokens per second over 10 runs after two warmups.
- **Correctness** — all eight results passed the fp32 reference check with numerical near-ties.

| Concurrent requests | `llm_infer` tok/s | vLLM tok/s | vLLM / `llm_infer` |
| ---: | ---: | ---: | ---: |
| 1 | 316.4 | 506.3 | 1.60x |
| 8 | 1,969.0 | 3,068.4 | 1.56x |
| 64 | 13,080.5 | 16,457.3 | 1.26x |
| 256 | 26,187.1 | 31,366.1 | 1.20x |

The gap was widest at one request. Fusing RMSNorm and RoPE raised throughput from
194.8 to 316.4 tok/s there, while vLLM reached 506.3 tok/s.

The benchmark captured graphs at every listed batch size. The HTTP server defaults to
a maximum graph size of 16 requests. Set `--decode-graph-buckets` for larger batches.

[Method and run record](docs/benchmark.md#against-vllm-same-host) · [Results by optimization](docs/benchmark.md#against-hf-the-ablation-ladder)

<details>
<summary>Separate comparison with Hugging Face generate()</summary>

On an A100-SXM4-80GB, chat prompts ran to EOS or 256 new tokens. The host CPU
limited Hugging Face throughput, so speedups vary by host.

The table reports medians over five runs for the engine and batched baseline, and three
for sequential generation.

| Concurrent requests | HF sequential tok/s | HF batched tok/s | `llm_infer` tok/s | vs HF batched |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 34.0 | 140.8 | 975.8 | **6.9x** |
| 64 | — | 1,142.3 | 7,361.2 | **6.4x** |
| 256 | — | 4,601.0 | 21,882.4 | **4.8x** |

</details>

## Run locally

Use Python 3.13 and [uv](https://docs.astral.sh/uv/) on Linux or Apple silicon macOS.
You’ll need an Esme export bundle from [esme-posttrain](https://github.com/adamthuvesen/esme-posttrain).
From the repository root, substitute your bundle directory below.

```bash
uv sync --extra serving
uv run python -m llm_infer.serve --backend esme --bundle /path/to/esme-214m-chat --open
```

The CPU server opens the chat UI at `http://127.0.0.1:8000/`. Keep it on loopback because
the API has no authentication.

For an OpenAI client, use `http://127.0.0.1:8000/v1` as the base URL and get the model ID
from `GET /v1/models`.

## Documentation

- [Architecture](docs/architecture.md) follows a request from scheduling through decode and KV release.
- [Serving and development](docs/serving.md) covers CPU and CUDA defaults, API endpoints and local checks.
- [Experiment summary](docs/writeup.md) explains what improved throughput and what failed. The [research log](docs/findings.md) has the individual runs.
- [Benchmarks](docs/benchmark.md) and [reference policy](docs/scoping.md) explain how results qualify. After [setup](docs/serving.md#development), run `make evidence-check` on CPU.
- [Serving evaluation](docs/serving-eval.md) measures the HTTP server. The [KV visualizer](visualizer/README.md) replays cache events.
- [Fixture format](docs/fixture-format.md) describes the golden files for correctness tests.
