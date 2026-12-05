import Foundation
import Metal

public enum DType: String { case BF16, F16, F32, F8_E4M3, I64, I32, U8 }

/// A tensor living inside a memory-mapped shard. `buffer` wraps the whole shard (no copy), `offset` locates the data.
public struct TensorRef {
  public let dtype: DType
  public let shape: [Int]
  public let file: Int
  public let offset: Int
  public let ptr: UnsafeRawPointer
  public let nbytes: Int
  public var numel: Int { shape.reduce(1, *) }
}

/// Memory-maps every *.safetensors shard and exposes each one to the GPU as a single no-copy MTLBuffer
/// (unified memory: the GPU reads weights straight out of the page cache).
public final class SafeTensors {
  public private(set) var tensors: [String: TensorRef] = [:]
  /// GPU views are created lazily, only for shards holding GPU-used tensors (the n-gram table is CPU-only).
  public private(set) var fileBuffers: [MTLBuffer] = []
  private var lazyBufs: [MTLBuffer?] = []
  private var maps: [(UnsafeMutableRawPointer, Int)] = []
  private let device: MTLDevice
  private var paths: [String] = []

  public func buffer(_ t: TensorRef) -> MTLBuffer {
    if let b = lazyBufs[t.file] { return b }
    let (base, mapped) = maps[t.file]
    guard let b = device.makeBuffer(bytesNoCopy: base, length: mapped, options: [.storageModeShared], deallocator: nil)
    else { fatalError("makeBuffer(bytesNoCopy) failed for \(paths[t.file]) (\(mapped) bytes)") }
    lazyBufs[t.file] = b
    fileBuffers.append(b)
    return b
  }

  public init(dir: String, device: MTLDevice) throws {
    self.device = device
    let fm = FileManager.default
    let names = try fm.contentsOfDirectory(atPath: dir)
      .filter { $0.hasSuffix(".safetensors") && !$0.hasPrefix(".") }.sorted()
    guard !names.isEmpty else { throw FQError.msg("no .safetensors in \(dir)") }
    let page = Int(getpagesize())
    for n in names {
      let path = dir + "/" + n
      let fd = open(path, O_RDONLY)
      guard fd >= 0 else { throw FQError.msg("open \(path)") }
      var st = stat()
      fstat(fd, &st)
      let size = Int(st.st_size)
      let mapped = (size + page - 1) / page * page
      guard let base = mmap(nil, mapped, PROT_READ, MAP_SHARED, fd, 0), base != MAP_FAILED else {
        throw FQError.msg("mmap \(path)")
      }
      close(fd)
      maps.append((base, mapped))
      lazyBufs.append(nil)
      paths.append(path)
      let fileIndex = maps.count - 1
      let hlen = Int(base.load(as: UInt64.self))
      let hdata = Data(bytesNoCopy: base + 8, count: hlen, deallocator: .none)
      guard let header = try JSONSerialization.jsonObject(with: hdata) as? [String: Any] else {
        throw FQError.msg("bad header \(path)")
      }
      for (k, v) in header where k != "__metadata__" {
        guard let d = v as? [String: Any], let dt = d["dtype"] as? String, let shape = d["shape"] as? [Int],
          let offs = d["data_offsets"] as? [Int], let dtype = DType(rawValue: dt)
        else { continue }
        let off = 8 + hlen + offs[0]
        tensors[k] = TensorRef(dtype: dtype, shape: shape, file: fileIndex, offset: off,
                               ptr: UnsafeRawPointer(base + off), nbytes: offs[1] - offs[0])
      }
    }
  }

  deinit { for (p, n) in maps { munmap(p, n) } }

  public func has(_ name: String) -> Bool { tensors[name] != nil }
  public func get(_ name: String) throws -> TensorRef {
    guard let t = tensors[name] else { throw FQError.msg("missing tensor \(name)") }
    return t
  }
  /// Tensor as Float32 array (small vectors: norms, biases...).
  public func floats(_ name: String, add: Float = 0) throws -> [Float] {
    let t = try get(name)
    var out = [Float](repeating: 0, count: t.numel)
    switch t.dtype {
    case .BF16:
      let p = t.ptr.assumingMemoryBound(to: UInt16.self)
      for i in 0..<t.numel { out[i] = Float(bitPattern: UInt32(p[i]) << 16) + add }
    case .F32:
      let p = t.ptr.assumingMemoryBound(to: Float.self)
      for i in 0..<t.numel { out[i] = p[i] + add }
    case .F16:
      let p = t.ptr.assumingMemoryBound(to: Float16.self)
      for i in 0..<t.numel { out[i] = Float(p[i]) + add }
    default: throw FQError.msg("floats(): unsupported dtype for \(name)")
    }
    return out
  }
  public func int64s(_ name: String) throws -> [Int64] {
    let t = try get(name)
    guard t.dtype == .I64 else { throw FQError.msg("\(name) not I64") }
    let p = t.ptr.assumingMemoryBound(to: Int64.self)
    return (0..<t.numel).map { p[$0] }
  }
}

public enum FQError: Error, CustomStringConvertible {
  case msg(String)
  public var description: String { if case .msg(let s) = self { return s }; return "" }
}
