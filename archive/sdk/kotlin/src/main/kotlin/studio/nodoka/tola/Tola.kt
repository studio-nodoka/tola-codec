package studio.nodoka.tola

import com.sun.jna.Callback
import com.sun.jna.Library
import com.sun.jna.Native
import com.sun.jna.Pointer
import com.sun.jna.Structure
import java.io.ByteArrayOutputStream

internal fun interface Pcm : Callback {
    fun invoke(context: Pointer?, data: Pointer, size: Long): Int
}

@Structure.FieldOrder("frames", "rate", "mask", "comments", "records", "validBits",
                      "channels", "width", "floatPcm", "profile", "packedDsd", "compression")
internal class RawInfo : Structure() {
    @JvmField var frames = 0L
    @JvmField var rate = 0
    @JvmField var mask = 0
    @JvmField var comments = 0
    @JvmField var records = 0
    @JvmField var validBits: Short = 0
    @JvmField var channels: Short = 0
    @JvmField var width: Byte = 0
    @JvmField var floatPcm: Byte = 0
    @JvmField var profile: Byte = 0
    @JvmField var packedDsd: Byte = 0
    @JvmField var compression: Byte = 0
}

internal interface NativeCodec : Library {
    fun tola_abi_version(): Int
    fun tola_last_error(): Pointer
    fun tola_open_utf8(path: String): Pointer?
    fun tola_close(handle: Pointer)
    fun tola_get_info(handle: Pointer, info: RawInfo): Int
    fun tola_get_dsd_samples(handle: Pointer, samples: com.sun.jna.ptr.LongByReference): Int
    fun tola_verify_adaptive_dsd(handle: Pointer): Int
    fun tola_read_dsd(handle: Pointer, first: Long, count: Long, callback: Pcm, context: Pointer?): Int
    fun tola_read_range(handle: Pointer, first: Long, count: Long, callback: Pcm, context: Pointer?): Int
    fun tola_encode_file(source: String, output: String, flags: Int, workers: Int): Int
    fun tola_restore_file(source: String, output: String, workers: Int): Int
}

enum class Compression(internal val id: Int) {
    OTHER(0), ADAPTIVE_STEREO(1), EXTENDED_STEREO(2), ADAPTIVE_MULTICHANNEL(3), ADAPTIVE_DSD(4)
}

data class RecordingInfo(val frames: Long, val rate: Long, val channels: Int, val width: Int,
                         val validBits: Int, val floatPcm: Boolean, val packedDsd: Boolean,
                         val channelMask: Long, val compression: Compression)

/** All presets select Adaptive Multichannel for packed 24-bit PCM with 3–16 channels. */
enum class Preset(internal val flags: Int) { STANDARD(0), FAST(8), ARCHIVE(1) }

class TolaException(message: String) : RuntimeException(message)

class Tola(library: String = System.getenv("TOLA_LIBRARY") ?: "tola") {
    private val api = Native.load(library, NativeCodec::class.java,
        mapOf(Library.OPTION_STRING_ENCODING to "UTF-8"))

    init {
        require(Native.SIZE_T_SIZE == 8) { "TOLA Kotlin requires a 64-bit JVM" }
        require(api.tola_abi_version() == 3) { "Incompatible TOLA ABI" }
    }

    private fun path(value: String): String {
        require('\u0000' !in value) { "Path contains NUL" }
        return value
    }

    private fun error() = TolaException(api.tola_last_error().getString(0, "UTF-8"))

    private fun checkStatus(status: Int) {
        if (status != 0) throw error()
    }

    @JvmOverloads
    fun encode(source: String, output: String, preset: Preset = Preset.STANDARD, workers: Int = 0) {
        require(workers >= 0) { "workers must be nonnegative" }
        checkStatus(api.tola_encode_file(path(source), path(output), preset.flags, workers))
    }

    @JvmOverloads
    fun restore(source: String, output: String, workers: Int = 0) {
        require(workers >= 0) { "workers must be nonnegative" }
        checkStatus(api.tola_restore_file(path(source), path(output), workers))
    }

    private fun <T> withRecording(file: String, body: (Pointer) -> T): T {
        val handle = api.tola_open_utf8(path(file)) ?: throw error()
        return try { body(handle) } finally { api.tola_close(handle) }
    }

    fun info(file: String) = withRecording(file) { handle ->
        val raw = RawInfo()
        checkStatus(api.tola_get_info(handle, raw))
        RecordingInfo(raw.frames, raw.rate.toUInt().toLong(),
            raw.channels.toInt(),
            raw.width.toUByte().toInt(), raw.validBits.toUShort().toInt(),
            raw.floatPcm != 0.toByte(), raw.packedDsd != 0.toByte(), raw.mask.toUInt().toLong(),
            Compression.entries.firstOrNull { it.id == raw.compression.toInt() } ?: Compression.OTHER)
    }

    @JvmOverloads
    fun encodeAdaptiveDsd(source: String, output: String, workers: Int = 0, verify: Boolean = false) {
        require(workers >= 0) { "workers must be nonnegative" }
        val flags = 16 or (if (verify) 4 else 0)
        checkStatus(api.tola_encode_file(path(source), path(output), flags, workers))
    }

    fun dsdSamples(file: String): Long = withRecording(file) { handle ->
        val samples = com.sun.jna.ptr.LongByReference()
        checkStatus(api.tola_get_dsd_samples(handle, samples))
        samples.value
    }

    fun verifyAdaptiveDsd(file: String) = withRecording(file) { handle ->
        checkStatus(api.tola_verify_adaptive_dsd(handle))
    }

    /** MSB-first interleaved DSD. Offsets and counts are bytes per channel. */
    fun readDsd(file: String, first: Long, count: Long) = read(file, first, count, true)
    fun readFrames(file: String, first: Long, count: Long) = read(file, first, count, false)

    private fun read(file: String, first: Long, count: Long, dsd: Boolean): ByteArray {
        require(first >= 0 && count >= 0) { "Negative frame offset or count" }
        return withRecording(file) { handle ->
            val result = ByteArrayOutputStream()
            var failure: Throwable? = null
            val append = Pcm { _, data, size ->
                try {
                    result.write(data.getByteArray(0, Math.toIntExact(size)))
                    0
                } catch (e: Throwable) {
                    failure = e
                    -1
                }
            }
            val status = if (dsd) api.tola_read_dsd(handle, first, count, append, null)
                         else api.tola_read_range(handle, first, count, append, null)
            failure?.let { throw it }
            checkStatus(status)
            result.toByteArray()
        }
    }
}
