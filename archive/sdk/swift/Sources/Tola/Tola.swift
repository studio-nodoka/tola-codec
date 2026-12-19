import CTola
import Foundation

public struct TolaError: Error, CustomStringConvertible {
    public let description: String
}

public enum Compression: UInt8 {
    case other = 0
    case adaptiveStereo = 1
    case extendedStereo = 2
    case adaptiveMultichannel = 3
    case adaptiveDSD = 4
}

public struct RecordingInfo {
    public let frames: UInt64
    public let rate: UInt32
    public let channels: Int
    public let channelMask: UInt32
    public let width: UInt8
    public let validBits: UInt16
    public let floatPCM: Bool
    public let packedDSD: Bool
    public let compression: Compression
}

/// All presets select Adaptive Multichannel for packed 24-bit PCM with 3–16 channels.
public enum Preset {
    case standard, fast, archive

    fileprivate var flags: UInt32 {
        switch self {
        case .standard: return UInt32(TOLA_STANDARD)
        case .fast: return UInt32(TOLA_FAST)
        case .archive: return UInt32(TOLA_ARCHIVE)
        }
    }
}

public enum Tola {
    public static let sdkVersion = TOLA_SDK_VERSION

    private static func validate(_ paths: String...) throws {
        guard tola_abi_version() == TOLA_ABI_VERSION else {
            throw TolaError(description: "Incompatible TOLA ABI")
        }
        guard paths.allSatisfy({ !$0.utf8.contains(0) }) else {
            throw TolaError(description: "Path contains NUL")
        }
    }

    private static func lastError() -> TolaError {
        TolaError(description: String(cString: tola_last_error()))
    }

    public static func encode(_ source: String, to output: String, preset: Preset = .standard,
                              workers: UInt32 = 0) throws {
        try validate(source, output)
        guard tola_encode_file(source, output, preset.flags, workers) == 0 else {
            throw lastError()
        }
    }

    public static func encodeAdaptiveDSD(_ source: String, to output: String, workers: UInt32 = 0,
                                         verify: Bool = false) throws {
        try validate(source, output)
        let flags = UInt32(TOLA_ENCODE_ADAPTIVE_DSD) | (verify ? UInt32(TOLA_VERIFY) : 0)
        guard tola_encode_file(source, output, flags, workers) == 0 else { throw lastError() }
    }

    public static func restore(_ source: String, to output: String, workers: UInt32 = 0) throws {
        try validate(source, output)
        guard tola_restore_file(source, output, workers) == 0 else { throw lastError() }
    }

    private static func withRecording<T>(_ path: String, _ body: (OpaquePointer) throws -> T) throws -> T {
        try validate(path)
        guard let handle = tola_open_utf8(path) else { throw lastError() }
        defer { tola_close(handle) }
        return try body(handle)
    }

    public static func info(_ path: String) throws -> RecordingInfo {
        try withRecording(path) { handle in
            var raw = TolaInfo()
            guard tola_get_info(handle, &raw) == 0 else { throw lastError() }
            return RecordingInfo(frames: raw.frames, rate: raw.rate,
                                 channels: Int(raw.channels), channelMask: raw.mask,
                                 width: raw.width, validBits: raw.valid_bits,
                                 floatPCM: raw.float_pcm != 0, packedDSD: raw.packed_dsd != 0,
                                 compression: Compression(rawValue: raw.compression) ?? .other)
        }
    }

    public static func dsdSamples(_ path: String) throws -> UInt64 {
        try withRecording(path) { handle in
            var samples: UInt64 = 0
            guard tola_get_dsd_samples(handle, &samples) == 0 else { throw lastError() }
            return samples
        }
    }

    public static func verifyAdaptiveDSD(_ path: String) throws {
        try withRecording(path) { handle in
            guard tola_verify_adaptive_dsd(handle) == 0 else { throw lastError() }
        }
    }

    /// Read MSB-first interleaved DSD. Offsets and lengths are bytes per channel.
    public static func readDSD(_ path: String, first: UInt64, count: UInt64) throws -> Data {
        try read(path, first: first, count: count, dsd: true)
    }

    public static func readFrames(_ path: String, first: UInt64, count: UInt64) throws -> Data {
        try read(path, first: first, count: count, dsd: false)
    }

    private static func read(_ path: String, first: UInt64, count: UInt64, dsd: Bool) throws -> Data {
        try withRecording(path) { handle in
            var result = Data()
            let status = withUnsafeMutablePointer(to: &result) { output in
                let reader = dsd ? tola_read_dsd : tola_read_range
                return reader(handle, first, count, { ctx, bytes, size in
                    guard let ctx, let bytes else { return -1 }
                    ctx.assumingMemoryBound(to: Data.self).pointee.append(bytes, count: size)
                    return 0
                }, output)
            }
            guard status == 0 else { throw lastError() }
            return result
        }
    }
}
