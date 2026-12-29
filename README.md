# llm-infer

`llm-infer` is an LLM inference engine built from scratch to study what limits throughput
on a 214M-parameter model. Serving `Esme-214M-Chat`, it reached **62–83% of vLLM’s throughput**
on the same A100. This is a research project, not a production server.

Continuous batching lets new requests join as others finish. A paged KV cache lets
requests grow one block at a time and share common prefixes. On CUDA with bf16, the engine replays
graphs that include KV writes and FlashInfer attention, with fused RMSNorm and RoPE
kernels compiled by `torch.compile`.

## Throughput on one A100

Both engines ran on the same 80 GB PCIe GPU with the same 256-token prompt repeated
across each batch. Each request generated 128 tokens with EOS ignored and prefix caching
off. Rates are median output tokens per second over 10 runs after two warmups.

| Concurrent requests | `llm_infer` tok/s | vLLM tok/s | vLLM / `llm_infer` |
| ---: | ---: | ---: | ---: |
| 1 | 316.4 | 506.3 | 1.60x |
| 8 | 1,969.0 | 3,068.4 | 1.56x |
| 64 | 13,080.5 | 16,457.3 | 1.26x |
| 256 | 26,187.1 | 31,366.1 | 1.20x |

The widest gap is at one request. Fusing RMSNorm and RoPE raised throughput there from
194.8 to 316.4 tok/s, but vLLM 0.24.0 was still 1.60× faster. The two engines used different
PyTorch and CUDA versions. The benchmark captured graphs at every listed batch size.
The HTTP server’s largest default graph covers 16 requests. Set `--decode-graph-buckets`
for larger batches.

All eight results passed the fp32 reference check with numerical near-ties.
See the [method and run record](docs/benchmark.md#against-vllm-same-host) or run
`make evidence-check` after [setup](docs/serving.md#development) to verify the tables on CPU.

<details>
<summary>Separate comparison with Hugging Face generate()</summary>

On an A100-SXM4-80GB, chat prompts ran to EOS or 256 new tokens. The table shows medians
over five runs for the engine and batched baseline and three for sequential generation. The host CPU limited
Hugging Face throughput, so the speedup varies by host.

| Concurrent requests | HF sequential tok/s | HF batched tok/s | `llm_infer` tok/s | vs HF batched |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 34.0 | 140.8 | 975.8 | **6.9x** |
| 64 | — | 1,142.3 | 7,361.2 | **6.4x** |
| 256 | — | 4,601.0 | 21,882.4 | **4.8x** |

[Results by optimization](docs/benchmark.md#against-hf-the-ablation-ladder)

</details>

## Run locally

Use Python 3.13 and [uv](https://docs.astral.sh/uv/) on Linux or Apple silicon macOS.
You’ll need an Esme export bundle from [esme-posttrain](https://github.com/adamthuvesen/esme-posttrain).
From the repository root, substitute your bundle directory below.

```bash
uv sync --extra serving
uv run python -m llm_infer.serve --backend esme --bundle /path/to/esme-214m-chat --open
```

This starts the CPU server and opens the chat UI at `http://127.0.0.1:8000/`.
The OpenAI-compatible API uses `/v1`. Get the model ID from `GET /v1/models`.
Keep the server on loopback because it has no authentication.

[Serving and development](docs/serving.md) · [Architecture](docs/architecture.md) ·
[What the experiments found](docs/writeup.md)
