# Request path benchmark: before

- Command: `python eval/perf_benchmark.py --model local --questions 10 --levels "" --repo ../before-checkout --label before`
- Code measured: `354ebd782449e094d8c9352c3fab2c66f700201b`
- Chat model: Qwen2.5-1.5B-Instruct (Q4_K_M) on CPU through llama.cpp, one call at a time
- Hardware: Intel(R) Xeon(R) Processor, 4 logical CPUs
- Workload: POST /v1/ask in knowledge base mode, a new conversation per request, after one warm-up request.

## Stages (10 sequential requests)

| Stage | p50 ms | p95 ms |
|---|---|---|
| setup | 243.4 | 247.3 |
| gate | 12.0 | 13.0 |
| retrieval | 10.4 | 10.6 |
| generation | 5325.8 | 5614.8 |
| citations | 5185.0 | 5272.1 |
| total | 10749.0 | 11228.7 |

Model calls per answer: mean 6.00, min 6, max 6.
Generation and citations are time spent in model calls. Setup is the remainder, mostly session setup and HTTP overhead.
