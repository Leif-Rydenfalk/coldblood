// foreman/win-8582 · Hardware ray queries using any WebGPU compute adapter.
// Supply the source from trace.wgsl. Compile once per device.
export async function tracer(device, code) {
  const module = device.createShaderModule({code})
  const pipeline = await device.createComputePipelineAsync({
    layout: 'auto', compute: {module, entryPoint: 'main'}
  })
  return async function trace(rays, scene) {
    for (const array of [rays, scene]) {
      if (!(array instanceof Float32Array) || array.length % 12 || !array.length ||
          array.byteLength > Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize))
        throw new RangeError('Expected nonempty 12-float records within device limits')
    }
    const count = rays.length / 12
    const groups = Math.ceil(count / 64)
    if (groups > device.limits.maxComputeWorkgroupsPerDimension || scene.length / 12 > 16777216)
      throw new RangeError('Split this batch before dispatch')
    const buffers = []
    function make(size, usage) {
      const buf = device.createBuffer({size, usage})
      buffers.push(buf)
      return buf
    }
    const bytes = 32 * count
    let validation
    try {
      device.pushErrorScope('validation')
      let download
      try {
        const input = make(rays.byteLength, 128 | 8)
        const geometry = make(scene.byteLength, 128 | 8)
        const output = make(bytes, 128 | 4)
        download = make(bytes, 1 | 8)
        device.queue.writeBuffer(input, 0, rays)
        device.queue.writeBuffer(geometry, 0, scene)
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [input, geometry, output].map((buffer, binding) => ({binding, resource: {buffer}}))
        })
        const encoder = device.createCommandEncoder()
        const pass = encoder.beginComputePass()
        pass.setPipeline(pipeline)
        pass.setBindGroup(0, bindGroup)
        pass.dispatchWorkgroups(groups)
        pass.end()
        encoder.copyBufferToBuffer(output, 0, download, 0, bytes)
        device.queue.submit([encoder.finish()])
      } finally {
        validation = device.popErrorScope().catch(e => e)
      }
      const [error] = await Promise.all([validation, download.mapAsync(1)])
      if (error) throw new Error(error.message)
      const result = new Float32Array(download.getMappedRange()).slice()
      download.unmap()
      return result
    } finally {
      for (const b of buffers) b.destroy()
    }
  }
}
