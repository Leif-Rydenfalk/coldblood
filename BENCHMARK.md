# Apple M1 · 26 December 2026

Blood 0.0.23, native dev test harness, OpenCL 1.2, 256 × 256 FP32 square
matrices. Each sample covers 20 products after warm-up. The harness rotates
five implementations across 15 rounds and checks every output against 65,536
exact small-integer results. GPU timings include submission and completion.
Allocation, compilation, upload, readback and verification are outside the timer.

| Implementation | Median ms per 20 |
| --- | ---: |
| Scalar GPU work item | 5.731 |
| 16 × 16 workgroup tile | 5.492 |
| 4 × 4 register block | 2.935 |
| 8 × 4 register block | 2.669 |
| Blood blas.cblas via Apple Accelerate | 3.296 |

The 8 × 4 median was 19% lower than Accelerate in this run. The GPU batches
ranged from 1.98 to 29.23 ms. An earlier five-round comparison had Accelerate
ahead of the 4 × 4 kernel, 1.94 vs 2.29 ms. Measure on the target device.
This benchmark establishes neither end-to-end speedup nor CUDA performance.

Blood's [gpu](https://github.com/anomalyco/blood/tree/v0.0.23/pkg/gpu)
offers allocation-budgeted host primitives and a simulator. Its
[shader](https://github.com/anomalyco/blood/tree/v0.0.23/pkg/shader)
package includes CPU interpretation and shader translation. The comparison
uses [blas.cblas](https://github.com/anomalyco/blood/tree/v0.0.23/pkg/blas/cblas)
because it executes a matching optimized matrix workload.
