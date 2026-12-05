# Hugging Face b32 decoder timing — stopped, development only

The operator stopped the MixSFT timing pilot at **09:30:25 UTC / 18:30:25 KST on 2026-12-05**, after its first math batch had run for over 12 minutes. The controller's matching terminal receipt (attempt `5635bca7f8ea4d56b65677777e88bf4b`) records exit 2, explicit scoped `STOP file`, no wrapper error, and 788 s wrapper elapsed. 18 nonfatal CUDA allocator OOM warnings signaled memory pressure but did not terminate the process. The stop conserved compute for planned training and a separate development-only decoder feasibility check. This is an **operator stop, not a terminal CUDA OOM**. [Decision](../../host-logs/controller/eval-test-decoder-timing-b32-mixsft/operator-stop-decision.json), [terminal receipt](../../host-logs/controller/eval-test-decoder-timing-b32-mixsft/receipt.json), [controller log](../../host-logs/decoder-cost-pilot-controller.log).

The timed input was the pinned [development subset](../../data/dev-decoder-cost-pilot-manifest.json) with four math questions and eight draws each, plus 32 IF questions with one draw each. The sealed test was not read or evaluated. The evaluator produced exactly one partial math batch. All four returned metadata files matched the byte counts in the receipt and their local SHA-256 hashes are recorded in the [evidence inventory](evidence-sha256.json).

| Measurement | Observation |
| --- | ---: |
| Math records | 32 |
| Math finish reasons | 10 EOS, 22 interrupted at stop |
| IF records | 0 of 32 |
| Generated math token IDs, including EOS and partial continuations | 178,815 |
| Generated length range, including censored requests | 2,870–6,415 tokens |
| Shared math-batch wall to stop | 748.9307 s |
| Aggregate observed token production to stop | 238.76 tokens/s |
| Peak CUDA allocation / reservation | 22,687.19 / 39,918 MiB |

Each math row repeats the same batch wall and peaks. The rate is total emitted tokens divided by that wall time **once**. It describes this interrupted batch on this A100 through the stop boundary. It does not estimate completed-request rate, the eventual batch duration, worst-case 8,192-token fit, or IF throughput. The 22 interrupted continuations are right-censored, and the 10 EOS rows are a selected subset that finished sooner. No accuracy estimate, full-test price, or decoder selection is justified by these data.

Retain the partial responses unchanged. Do not relaunch the HF b16 fallback at this point. A separate vLLM development-only feasibility pilot must be assessed on its own merits before any decoder change or final-cost inference.
