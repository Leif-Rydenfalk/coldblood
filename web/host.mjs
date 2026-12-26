// foreman/win-8582.2 · wasm32 imports for a host-owned WebGPU device.
// Kernels use @compute @group(0) storage bindings and the main entry point.
// Sizes and offsets are bytes. Device copies require four-byte alignment.
// Call finish() after each synchronous Blood phase, before reusing, freeing
// or inspecting read destinations. WebGPU validation errors reject finish().
const MAP_READ = 1, COPY_SRC = 4, COPY_DST = 8, STORAGE = 128;

function word(value) {
  // WebAssembly exposes i32 arguments as signed JS numbers.
  if (!Number.isInteger(value) || value < -0x80000000 || value > 0xffffffff)
    throw new RangeError('Expected a wasm32 word');
  return value >>> 0;
}

export function connect(device, getMemory) {
  const { queue, limits } = device;
  const handles = new Map(), reads = [];
  let next = 1, busy = false, closed = false, checks = [];
  const loss = { error: null };
  device.lost.then(info => { loss.error = new Error(info.message || 'WebGPU device lost'); });

  function memory(ptr, size) {
    return new Uint8Array(getMemory().buffer, ptr, size);
  }

  function register(item) {
    const id = next++;
    handles.set(id, item);
    return id;
  }

  function find(id, kind) {
    const item = handles.get(word(id));
    if (item?.kind !== kind) throw new RangeError('Invalid handle');
    return item;
  }

  function transfer(id, offset, ptr, size) {
    const b = find(id, 'buffer');
    if ((offset | size) & 3 || !size || offset + size > b.size)
      throw new RangeError('Invalid buffer range');
    return { buffer: b.buffer, bytes: memory(ptr, size) };
  }

  // Scope just the synchronous operation to avoid absorbing errors from other
  // clients of this device. Observe promise rejections before yielding to JS.
  function command(fn, failure = -1) {
    return (...args) => {
      if (closed || busy || loss.error || next > 0xffffffff) return failure;
      let depth = 0;
      try {
        for (const type of ['out-of-memory', 'internal', 'validation']) {
          device.pushErrorScope(type);
          ++depth;
        }
        return fn(...args.map(word));
      } catch {
        return failure;
      } finally {
        while (depth-- > 0)
          checks.push(device.popErrorScope().catch(error => error));
      }
    };
  }

  const env = {
    cb_buffer: command(size => {
      if (!size || size % 4 || size > limits.maxBufferSize ||
          size > limits.maxStorageBufferBindingSize) return 0;
      const buffer = device.createBuffer({ size, usage: STORAGE | COPY_SRC | COPY_DST });
      return register({ kind: 'buffer', buffer, size });
    }, 0),

    cb_kernel: command((ptr, size) => {
      if (!size) return 0;
      const code = new TextDecoder('utf-8', { fatal: true }).decode(memory(ptr, size));
      const module = device.createShaderModule({ code });
      const pipeline = device.createComputePipeline({
        layout: 'auto', compute: { module, entryPoint: 'main' }
      });
      return register({ kind: 'kernel', pipeline, bindings: new Map() });
    }, 0),

    cb_bind: command((id, index, buffer) => {
      const kernel = find(id, 'kernel');
      if (index >= limits.maxBindingsPerBindGroup) return -1;
      kernel.bindings.set(index, find(buffer, 'buffer').buffer);
      kernel.group = null;
      return 0;
    }),

    cb_write: command((id, offset, ptr, size) => {
      const { buffer, bytes } = transfer(id, offset, ptr, size);
      queue.writeBuffer(buffer, offset, bytes);
      return 0;
    }),

    cb_dispatch: command((id, x, y, z) => {
      const k = find(id, 'kernel');
      if (!x || !y || !z || Math.max(x, y, z) > limits.maxComputeWorkgroupsPerDimension)
        return -1;
      if (k.bindings.size && !k.group) {
        const entries = Array.from(k.bindings, ([binding, buffer]) => ({
          binding, resource: { buffer }
        }));
        k.group = device.createBindGroup({ layout: k.pipeline.getBindGroupLayout(0), entries });
      }
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(k.pipeline);
      if (k.group) pass.setBindGroup(0, k.group);
      pass.dispatchWorkgroups(x, y, z);
      pass.end();
      queue.submit([encoder.finish()]);
      return 0;
    }),

    cb_read: command((id, offset, ptr, size) => {
      const { buffer } = transfer(id, offset, ptr, size);
      const staging = device.createBuffer({ size, usage: MAP_READ | COPY_DST });
      try {
        // Snapshot now, so a subsequent write cannot change this read.
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, offset, staging, 0, size);
        queue.submit([encoder.finish()]);
        reads.push({ staging, ptr, size });
      } catch (error) {
        staging.destroy();
        throw error;
      }
      return 0;
    })
  };

  function discard() {
    for (const { staging } of reads) staging.destroy();
    reads.length = 0;
    checks = [];
  }

  async function finish() {
    if (closed || busy) throw new Error('Queue is closed or already finishing');
    busy = true;
    try {
      const [errors] = await Promise.all([
        Promise.all(checks), queue.onSubmittedWorkDone(),
        ...reads.map(({ staging }) => staging.mapAsync(MAP_READ))
      ]);
      if (closed) throw new Error('Queue closed during finish');
      if (loss.error) throw loss.error;
      const error = errors.find(Boolean);
      if (error) throw new Error(error.message || 'WebGPU operation failed');
      // Wasm may grow memory between imports. Resolve fresh views in issue order.
      for (const { staging, ptr, size } of reads) {
        memory(ptr, size).set(new Uint8Array(staging.getMappedRange()));
        staging.unmap();
      }
    } finally {
      discard();
      busy = false;
    }
  }

  function close() {
    if (closed) return;
    closed = true;
    for (const item of handles.values()) item.buffer?.destroy();
    handles.clear();
    discard();
  }

  return { env, finish, close };
}
