// foreman/win-8582.2 · node --test web/host.test.mjs, no GPU required.
import test from 'node:test';
import assert from 'node:assert/strict';
import { connect } from './host.mjs';

const wgsl = `
@group(0) @binding(0) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  dst[id.x] += 1u;
}`;

function fixture(transform = false) {
  const wasm = new WebAssembly.Memory({ initial: 1 });
  const shader = new TextEncoder().encode(wgsl);
  new Uint8Array(wasm.buffer).set(shader, 12);
  const scopes = [], buffers = [], calls = [];
  let lose;
  const device = {
    limits: { maxBufferSize: 1024, maxStorageBufferBindingSize: 512,
              maxBindingsPerBindGroup: 64, maxComputeWorkgroupsPerDimension: 128 },
    lost: new Promise(resolve => { lose = resolve; }),
    pushErrorScope(type) { scopes.push({ type }); },
    async popErrorScope() { return scopes.pop().error ?? null; },
    createBuffer({ size, usage }) {
      const buf = {
        data: new ArrayBuffer(size), usage,
        async mapAsync(mode) {
          assert.equal(mode, 1);
          assert.equal(usage, 9);
          this.mapped = true;
        },
        getMappedRange() { assert.ok(this.mapped); return this.data; },
        unmap() { this.mapped = false; },
        destroy() { this.destroyed = true; }
      };
      buffers.push(buf);
      return buf;
    },
    createShaderModule({ code }) {
      if (transform ? !code.includes('values[id.x] * 2.0 + 1.0') : code !== wgsl) scopes.at(-1).error = { message: 'invalid shader' };
      return { code };
    },
    createComputePipeline({ compute }) {
      return { compute, getBindGroupLayout: index => index };
    },
    createBindGroup({ layout, entries }) {
      calls.push(['bind', layout]);
      return new Map(entries.map(e => [e.binding, e.resource.buffer]));
    },
    createCommandEncoder() {
      let run;
      return {
        copyBufferToBuffer(src, from, dst, to, n) {
          run = () => new Uint8Array(dst.data).set(new Uint8Array(src.data, from, n), to);
        },
        beginComputePass() {
          let group, pipeline;
          return {
            setPipeline(p) { pipeline = p; },
            setBindGroup(index, g) { group = g; },
            dispatchWorkgroups(x, y, z) {
              calls.push([pipeline.compute.entryPoint, x, y, z]);
              run = () => {
                if (transform) {
                  const a = new Float32Array(group.get(0).data);
                  for (let i=0; i<Math.min(a.length, x*64); i++) a[i] = 2*a[i]+1;
                  return;
                }
                const dst = new Uint32Array(group.get(0).data);
                for (let i = 0; i < x; i++) ++dst[i];
              };
            },
            end() {}
          };
        },
        finish() { return run; }
      };
    },
    queue: {
      writeBuffer(buffer, offset, bytes) { new Uint8Array(buffer.data).set(bytes, offset); },
      submit(commands) { for (const run of commands) run(); },
      async onSubmittedWorkDone() {}
    }
  };
  const host = connect(device, () => wasm);
  const kernel = () => host.env.cb_kernel(12, shader.length);
  return { ...host, device, wasm, kernel, buffers, calls, scopes, lose };
}

test('reads capture submission order and survive memory growth', async () => {
  const { env, wasm, kernel, finish, close, buffers, calls, scopes } = fixture();
  const b = env.cb_buffer(12), k = kernel();
  assert.ok(b > 0 && k > 0 && k !== b);
  new Uint32Array(wasm.buffer, 512, 3).set([20, 42, 87]);
  assert.equal(env.cb_write(b, 0, 512, 12), 0);
  assert.equal(env.cb_bind(k, 0, b), 0);
  assert.equal(env.cb_read(b, 4, 600, 8), 0);
  assert.equal(env.cb_dispatch(k, 3, 1, 1), 0);
  assert.equal(env.cb_read(b, 0, 608, 12), 0);
  assert.equal(env.cb_write(b, 0, 512, 12), 0);
  assert.equal(new Uint32Array(wasm.buffer, 600, 1)[0], 0);
  wasm.grow(1);
  await finish();
  assert.deepEqual([...new Uint32Array(wasm.buffer, 600, 5)], [42, 87, 21, 43, 88]);
  assert.deepEqual(calls, [['bind', 0], ['main', 3, 1, 1]]);
  assert.equal(buffers[0].usage, 140);
  assert.ok(buffers.slice(1).every(b => b.destroyed && !b.mapped));
  assert.equal(scopes.length, 0);
  close();
  assert.ok(buffers.every(b => b.destroyed));
});

test('reuse a bind group until the kernel is rebound', async () => {
  const { env, kernel, finish, calls, wasm, close } = fixture();
  const k = kernel(), a = env.cb_buffer(4), b = env.cb_buffer(4);
  assert.equal(env.cb_bind(k, 0, a), 0);
  assert.equal(env.cb_dispatch(k, 1, 1, 1), 0);
  await finish();
  assert.equal(env.cb_dispatch(k, 1, 1, 1), 0);
  assert.equal(env.cb_bind(k, 0, b), 0);
  assert.equal(env.cb_dispatch(k, 1, 1, 1), 0);
  assert.equal(env.cb_read(a, 0, 512, 4), 0);
  assert.equal(env.cb_read(b, 0, 516, 4), 0);
  await finish();
  assert.deepEqual([...new Uint32Array(wasm.buffer, 512, 2)], [2, 1]);
  assert.equal(calls.filter(([op]) => op === 'bind').length, 2);
  close();
});

test('reject invalid handles, alignment, memory ranges and device limits', async () => {
  const { env, kernel, finish, close, buffers, wasm } = fixture();
  const b = env.cb_buffer(8), k = kernel();
  for (const n of [0, -4, 7, 516, 2 ** 32, NaN]) assert.equal(env.cb_buffer(n), 0);
  assert.equal(env.cb_kernel(65535, 2), 0);
  new Uint8Array(wasm.buffer)[0] = 255;
  assert.equal(env.cb_kernel(0, 1), 0);
  assert.equal(env.cb_bind(b, 0, k), -1);
  assert.equal(env.cb_bind(k, 64, b), -1);
  assert.equal(env.cb_bind(k, 0, 0), -1);
  for (const n of [0, -1, 129]) assert.equal(env.cb_dispatch(k, 1, n, 1), -1);
  for (const op of [env.cb_read, env.cb_write]) {
    assert.equal(op(k, 0, 0, 4), -1);
    assert.equal(op(b, 1, 0, 4), -1);
    assert.equal(op(b, 4, 0, 8), -1);
    assert.equal(op(b, 0, -4, 4), -1);
    assert.equal(op(b, 0, 65533, 4), -1);
    assert.equal(op(b, 0, 0, 3), -1);
  }
  assert.equal(buffers.length, 1);
  await finish();
  close();
});

test('validation failure rejects finish and discards deferred destinations', async () => {
  const { env, finish, wasm, buffers, close } = fixture();
  env.cb_kernel(12, 4);
  const b = env.cb_buffer(4);
  new Uint8Array(wasm.buffer)[512] = 78;
  assert.equal(env.cb_read(b, 0, 512, 4), 0);
  await assert.rejects(finish(), /invalid shader/);
  assert.equal(new Uint8Array(wasm.buffer)[512], 78);
  assert.ok(buffers[1].destroyed);
  await finish();
  close();
});

test('closing during a finish cancels reads, prevents reuse and is idempotent', async () => {
  const { env, finish, close, buffers } = fixture();
  const b = env.cb_buffer(4);
  assert.equal(env.cb_read(b, 0, 512, 4), 0);
  const done = finish();
  assert.equal(env.cb_buffer(4), 0);
  await assert.rejects(finish(), /already finishing/);
  close();
  close();
  await assert.rejects(done, /closed/);
  assert.equal(env.cb_buffer(4), 0);
  assert.equal(env.cb_read(b, 0, 512, 4), -1);
  assert.ok(buffers.every(b => b.destroyed));
});

test('device loss propagates to finish', async () => {
  const { env, lose, finish, close } = fixture();
  lose({ message: 'adapter lost' });
  await assert.rejects(finish(), /adapter lost/);
  assert.equal(env.cb_buffer(4), 0);
  close();
});

test('compiled Blood module crosses a workgroup boundary', {skip: !process.env.COLD_WASM}, async () => {
  const {readFile} = await import('node:fs/promises');
  const {transform} = await import('./run.mjs');
  const {device, calls, buffers} = fixture(true);
  const module = await WebAssembly.compile(await readFile(process.env.COLD_WASM));
  const input = Float32Array.from({length: 97}, (_,i) => i-50);
  const output = await transform(device, module, input);
  assert.deepEqual(output, input.map(x => x*2+1));
  assert.deepEqual(calls.at(-1), ['main', 2, 1, 1]);
  assert.ok(buffers.every(b => b.destroyed));
});
