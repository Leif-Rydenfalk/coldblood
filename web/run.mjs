// foreman/win-8582 · A complete one-shot compute pass using a caller-owned GPUDevice.
import {connect} from './host.mjs';

export async function transform(device, module, input) {
  if (!(input instanceof Float32Array) || !input.length || input.byteLength > 16776960)
    throw new RangeError('Expected 1 to 4194240 floats');
  let ex;
  const host = connect(device, () => ex.memory);
  const size = input.byteLength;
  let ptr = 0;
  try {
    ex = new WebAssembly.Instance(module, {env: host.env}).exports;
    ex.__wasm_call_ctors?.();
    ptr = ex.blood_alloc(size, 16) >>> 0;
    if (!ptr) throw new Error('Wasm allocation failed');
    new Float32Array(ex.memory.buffer, ptr, input.length).set(input);
    const status = ex.transform(ptr, size, ptr);
    if (status) throw new Error(`Blood dispatch failed (${status})`);
    await host.finish();
    return new Float32Array(ex.memory.buffer, ptr, size / 4).slice();
  } finally {
    host.close();
    if (ptr) ex.blood_free(ptr, size);
  }
}
