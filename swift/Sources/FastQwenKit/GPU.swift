import Foundation
import Metal

/// Metal device, queue, compiled kernels and small encoding helpers.
public final class GPU {
  public let device: MTLDevice
  public let queue: MTLCommandQueue
  let library: MTLLibrary
  private var psos: [String: MTLComputePipelineState] = [:]

  public init() throws {
    guard let d = MTLCreateSystemDefaultDevice() else { throw FQError.msg("no Metal device") }
    device = d
    guard let q = d.makeCommandQueue() else { throw FQError.msg("no command queue") }
    queue = q
    let opts = MTLCompileOptions()
    opts.mathMode = .fast
    opts.languageVersion = .version3_1
    library = try d.makeLibrary(source: metalSource, options: opts)
    for name in library.functionNames {
      let fn = library.makeFunction(name: name)!
      psos[name] = try d.makeComputePipelineState(function: fn)
    }
    // The FP8 re-quantiser must round exactly like the CPU engine (ties-to-even on exact products), so it is
    // compiled with IEEE math; fast-math's approximate reciprocal flips ties (e.g. 84 -> 88 instead of 80).
    let safe = MTLCompileOptions()
    safe.mathMode = .safe
    safe.languageVersion = .version3_1
    let safeLib = try d.makeLibrary(source: metalSource, options: safe)
    psos["quant_fp8_block"] = try d.makeComputePipelineState(function: safeLib.makeFunction(name: "quant_fp8_block")!)
  }

  func pso(_ name: String) -> MTLComputePipelineState {
    guard let p = psos[name] else { fatalError("missing kernel \(name)") }
    return p
  }

  public func buffer(_ bytes: Int) -> MTLBuffer {
    return device.makeBuffer(length: max(bytes, 16), options: [.storageModeShared])!
  }

  static let serial = ProcessInfo.processInfo.environment["FQ_SERIAL"] != nil
  func encoder(_ cb: MTLCommandBuffer) -> Enc {
    let e = GPU.serial ? cb.makeComputeCommandEncoder()! : cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    return Enc(e: e, gpu: self)
  }
}

/// Concurrent-dispatch encoder: a buffer barrier precedes every dispatch (serial semantics) except inside a
/// group, where independent dispatches (e.g. projections reading the same input) may overlap on the GPU.
final class GroupState { var inGroup = false, needBarrier = false }
struct Enc {
  let e: MTLComputeCommandEncoder
  let gpu: GPU
  let gs = GroupState()

  func group() { gs.inGroup = true; gs.needBarrier = true }
  func end() { gs.inGroup = false }
  @inline(__always) func sync() {
    if !gs.inGroup || gs.needBarrier { e.memoryBarrier(scope: .buffers); gs.needBarrier = false }
  }

  @inline(__always) func buf(_ b: MTLBuffer, _ off: Int = 0, _ i: Int) { e.setBuffer(b, offset: off, index: i) }
  @inline(__always) func u32(_ v: Int, _ i: Int) { var x = UInt32(v); e.setBytes(&x, length: 4, index: i) }
  @inline(__always) func f32(_ v: Float, _ i: Int) { var x = v; e.setBytes(&x, length: 4, index: i) }
  @inline(__always) func bytes<T>(_ v: T, _ i: Int) { var x = v; e.setBytes(&x, length: MemoryLayout<T>.stride, index: i) }
  @inline(__always) func run(_ name: String, groups: Int, threads: Int) {
    sync()
    e.setComputePipelineState(gpu.pso(name))
    e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
  }
  @inline(__always) func run2(_ name: String, gx: Int, gy: Int, threads: Int) {
    sync()
    e.setComputePipelineState(gpu.pso(name))
    e.dispatchThreadgroups(MTLSize(width: gx, height: gy, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
  }
  /// 1-D elementwise launch over n threads
  @inline(__always) func elems(_ name: String, _ n: Int) {
    run(name, groups: (n + 255) / 256, threads: 256)
  }
}
