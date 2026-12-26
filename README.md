# Cold Blood

GPU compute for Blood. Dispatch custom OpenCL C kernels on a native GPU, or
compile a Blood module to WebAssembly and submit WGSL compute passes through a
host-supplied WebGPU device. The backends have separate ABIs and shader languages.
This is an experimental compute library. It does not expose a graphics pipeline,
translate arbitrary Blood functions, or implement the full upstream gpu.Gpu service.

## Native

Tested with Blood 0.0.23 on Apple M1 with OpenCL 1.2. Linux needs the OpenCL
headers, loader and a GPU driver. Linux builds have not been verified. The test
suite also needs Accelerate on macOS or LP64 OpenBLAS on Linux.

```blood
Dep { name: "coldblood", source: .Git { url: "https://github.com/Leif-Rydenfalk/coldblood.git", branch: "main" }, allow_ffi: true }
```

Add the dependency to your package, run `blood pkg lock` and commit the lock.
Review native sources before granting FFI. Provide `coldblood.Gpu` at a trusted
root. See [fusion.blood](fusion.blood) for a complete dispatch with readback
and [shader_tests.blood](shader_tests.blood) for a rectangular image kernel.

- Open a queue with `Gpu.open(0)`. Nonzero handles belong to one queue. Zero
  means creation failed. Check `Gpu.status(q)` and `Gpu.log(q, mut bytes)`
  immediately after failed compilation. Status-returning calls use zero for
  success. The runtime has 16 queue slots and 4096 object slots per queue.
- Compile a program once, create kernels, bind buffers and scalar arguments.
  Byte counts and offsets are bytes even for typed transfers. Use `bind` for
  buffers, `local` for workgroup memory and `value` only for matching POD bytes.
  Kernel signatures, bounds and workgroup assumptions are the author's responsibility.
  Run trusted code only. The driver cannot sandbox shader code.
- Record work using `linear` or `dispatch`. Each seven-word record holds a kernel
  handle, three global sizes and three local sizes. Set all local sizes to zero
  for driver selection. Otherwise each must divide its global size. Trailing
  singleton dimensions are elided. Records refer to the current kernel bindings
  at submit time. Use distinct kernels for distinct argument sets in one batch.
- `Gpu.submit` enqueues an ordered batch with a repetition count. Reuse device
  buffers across batches. A driver error may leave a submitted prefix in flight.
  Transfers involving host slices block. Device copies and fills enqueue.
  Synchronize with readback or `finish`. Release unused objects and close each
  queue. Bound buffers stay alive until rebound or kernel release. Synchronize
  callers when modifying and submitting the same kernel.

## Building blocks

`fuse([.Multiply(1), .Add(2), .Relu], 3)` emits one FP32 kernel named
`fused` for three contiguous input planes, one output buffer and a u32 lane
count. The output is max(0, x0 × x1 + x2). Other operations include square,
SiLU and tanh. Invalid plane indices return an empty string.

`matrix(n)` specializes two FP32 square matrix multiplication kernels for
positive multiples of eight up to 65528. Pass distinct row-major buffers and
use the exact global shapes in [matrix.blood](matrix.blood).

[Cold Physics](https://github.com/Leif-Rydenfalk/cold-physics) provides
grid-based SPH and contact kernels. [Cold Rings](https://github.com/Leif-Rydenfalk/cold-rings)
provides a compute rasterizer. Both are pinned test dependencies. See
[integration_tests.blood](integration_tests.blood) for bindings and parity checks.

## Wasm and WebGPU

```sh
cd web
blood build coldblood.web --target wasm32-unknown-unknown --emit cdylib --release -o cold.wasm
COLD_WASM=./cold.wasm node --test host.test.mjs
```

Use a Clang with the wasm32 backend and wasm-ld. Blood accepts BLOOD_CC and
BLOOD_WASM_LD. Serve the module and JavaScript files from the same directory
over HTTPS or localhost. In a WebGPU-capable browser module run

```js
import {transform} from './run.mjs'
const adapter = await navigator.gpu.requestAdapter()
if (!adapter) throw new Error('No WebGPU adapter')
const device = await adapter.requestDevice()
try {
  const module = await WebAssembly.compile(await (await fetch('./cold.wasm')).arrayBuffer())
  const output = await transform(device, module, new Float32Array([1, 2, 3]))
  console.log(output) // 3, 5, 7
} finally {
  device.destroy()
}
```

For custom passes, use `connect(device, getMemory)` from host.mjs. Bind storage
buffers in group zero, entry point main. Dispatch counts are workgroups.
Use four-byte aligned transfers. Keep destination allocations live until
`await finish()` resolves. Close the bridge to destroy retained buffers.
The JS tests use a mock device, including the test that instantiates real Wasm.
Hardware WebGPU execution is unverified.

## Evidence

Run `BLOOD_NO_VERDICT_CACHE=1 blood test --dev --show-output` to print the
native timings. [Benchmark notes](BENCHMARK.md) cover the comparison with Blood
BLAS and what it measures. MIT license.

## Ray queries

[Native kernels](rays.blood) and [WebGPU](web/trace.wgsl) share a packed
FP32 layout. Both use compute shaders and require no hardware ray extension.
They find the nearest surface by scanning a caller-selected range. No scene
acceleration structure is built. Keep inputs finite and in local coordinates.

- A ray occupies 12 floats. Pack origin xyz and minimum t, direction xyz and
  maximum t, then the first and exclusive last object index followed by the
  first and exclusive last index to ignore. Use 0,0 to suppress no objects.
  Use a unit direction for distances, or a displacement with t in [0,1)
  for bounded shadow rays. Zero-length rays miss.
- A primitive occupies three four-float words A, B and C. A.xyz contains a
  sphere center, first vertex, plane point or box minimum. A.w selects a
  positive sphere radius, -1 for a two-sided triangle (B.xyz and C.xyz are
  its other vertices), -2 for a plane (B.xyz normal) or -3 for an axis-aligned
  box (B.xyz maximum). Zero unused lanes. Limit indices to 2^24 objects.
- Each result holds a unit geometric normal xyz and t, then the point xyz
  and a one-based object ID. A miss returns zero ID and the original maximum t.
  Coincident hits favor the first primitive. Offset secondary rays away from
  the surface to avoid self-intersection.
- Compile `coldblood.ray_source()`, bind rays, geometry and output at slots
  0–2 on `cb_trace`, and pass u32 ray and object counts at slots 3 and 4.
  Output capacity must cover all rays. See [native tests](rays_tests.blood).
- On the web use `const trace = await tracer(device, wgslSource)` from
  [trace.mjs](web/trace.mjs), then `await trace(rayArray, sceneArray)` with
  Float32Array inputs. This requires a WebGPU adapter. WGSL passed Naga
  translation to SPIR-V. Runtime parity on WebGPU is still unverified.
