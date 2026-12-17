#ifndef STUDIO_NODOKA_TOLA_HPP
#define STUDIO_NODOKA_TOLA_HPP
#include "tola.h"
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tola {
inline void check(int32_t status) {
    if (status != 0) throw std::runtime_error(tola_last_error());
}
inline void require_abi() {
    if (tola_abi_version() != TOLA_ABI_VERSION)
        throw std::runtime_error("Incompatible TOLA ABI");
}
inline const char* path_utf8(const std::string& path) {
    if (path.find('\0') != std::string::npos)
        throw std::invalid_argument("Path contains NUL");
    return path.c_str();
}
enum class Compression : uint8_t {
    Other = TOLA_COMPRESSION_OTHER,
    AdaptiveStereo = TOLA_ADAPTIVE_STEREO,
    ExtendedStereo = TOLA_EXTENDED_STEREO,
    AdaptiveMultichannel = TOLA_ADAPTIVE_MULTICHANNEL
};
/// All presets select Adaptive Multichannel for packed 24-bit PCM with 3–16 channels.
enum class Preset : uint32_t { Standard = TOLA_STANDARD, Fast = TOLA_FAST, Archive = TOLA_ARCHIVE };
inline void encode(const std::string& source, const std::string& output,
                   Preset preset = Preset::Standard, uint32_t workers = 0) {
    require_abi();
    check(tola_encode_file(path_utf8(source), path_utf8(output), static_cast<uint32_t>(preset), workers));
}
inline void restore(const std::string& source, const std::string& output, uint32_t workers = 0) {
    require_abi();
    check(tola_restore_file(path_utf8(source), path_utf8(output), workers));
}

class Recording {
    std::unique_ptr<TolaRecording, decltype(&tola_close)> handle_{nullptr, tola_close};
public:
    explicit Recording(const std::string& path) {
        require_abi();
        handle_.reset(tola_open_utf8(path_utf8(path)));
        if (!handle_) throw std::runtime_error(tola_last_error());
    }
    Compression compression() const {
        return static_cast<Compression>(info().compression);
    }
    TolaInfo info() const {
        TolaInfo result{};
        check(tola_get_info(handle_.get(), &result));
        return result;
    }
    std::vector<uint8_t> read_frames(uint64_t first, uint64_t count) {
        struct Output {
            std::vector<uint8_t> bytes;
            std::exception_ptr error;
        } out;
        auto append = [](void* ctx, const uint8_t* data, size_t size) noexcept -> int32_t {
            auto& out = *static_cast<Output*>(ctx);
            try {
                out.bytes.insert(out.bytes.end(), data, data + size);
                return 0;
            } catch (...) {
                out.error = std::current_exception();
                return -1;
            }
        };
        auto status = tola_read_range(handle_.get(), first, count, append, &out);
        if (out.error) std::rethrow_exception(out.error);
        check(status);
        return std::move(out.bytes);
    }
};
}
#endif
