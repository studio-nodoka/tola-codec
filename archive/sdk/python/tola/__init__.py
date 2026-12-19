"""File bindings for the TOLA C SDK, including automatic compression selection."""

import ctypes as c
import os
import sys
from dataclasses import dataclass
from enum import Enum


class Compression(Enum):
    OTHER = 0
    ADAPTIVE_STEREO = 1
    EXTENDED_STEREO = 2
    ADAPTIVE_MULTICHANNEL = 3
    ADAPTIVE_DSD = 4


class Preset(Enum):
    STANDARD = 0
    FAST = 8
    ARCHIVE = 1


class TolaError(RuntimeError):
    pass


@dataclass(frozen=True)
class Info:
    frames: int
    rate: int
    channels: int
    width: int
    valid_bits: int
    float_pcm: bool
    packed_dsd: bool
    channel_mask: int
    compression: Compression


class _Info(c.Structure):
    _fields_ = [
        ("frames", c.c_uint64),
        *((name, c.c_uint32) for name in ("rate", "mask", "comments", "records")),
        ("valid_bits", c.c_uint16),
        ("channels", c.c_uint16),
        *(
            (name, c.c_uint8)
            for name in (
                "width",
                "float_pcm",
                "profile",
                "packed_dsd",
                "compression",
            )
        ),
    ]


_Pcm = c.CFUNCTYPE(c.c_int32, c.c_void_p, c.c_void_p, c.c_size_t)


def _path(path):
    value = os.fsdecode(path).encode("utf-8")
    if b"\0" in value:
        raise ValueError("Path contains NUL")
    return value


def _workers(value):
    if type(value) is not int:
        raise TypeError("workers must be an integer")
    if not 0 <= value <= 0xFFFFFFFF:
        raise ValueError("workers must fit an unsigned 32-bit integer")
    return value


class Codec:
    def __init__(self, library=None):
        default = {"win32": "tola.dll", "darwin": "libtola.dylib"}.get(
            sys.platform, "libtola.so"
        )
        self._lib = c.CDLL(
            os.fspath(library or os.environ.get("TOLA_LIBRARY") or default)
        )
        signatures = {
            "tola_abi_version": (c.c_uint32, []),
            "tola_last_error": (c.c_char_p, []),
            "tola_encode_file": (
                c.c_int32,
                [c.c_char_p, c.c_char_p, c.c_uint32, c.c_uint32],
            ),
            "tola_restore_file": (c.c_int32, [c.c_char_p, c.c_char_p, c.c_uint32]),
            "tola_open_utf8": (c.c_void_p, [c.c_char_p]),
            "tola_close": (None, [c.c_void_p]),
            "tola_get_info": (c.c_int32, [c.c_void_p, c.POINTER(_Info)]),
            "tola_get_dsd_samples": (c.c_int32, [c.c_void_p, c.POINTER(c.c_uint64)]),
            "tola_verify_adaptive_dsd": (c.c_int32, [c.c_void_p]),
            "tola_read_dsd": (
                c.c_int32,
                [c.c_void_p, c.c_uint64, c.c_uint64, _Pcm, c.c_void_p],
            ),
            "tola_read_range": (
                c.c_int32,
                [c.c_void_p, c.c_uint64, c.c_uint64, _Pcm, c.c_void_p],
            ),
        }
        for name, (result, arguments) in signatures.items():
            function = getattr(self._lib, name)
            function.restype, function.argtypes = result, arguments
        if self._lib.tola_abi_version() != 3:
            raise TolaError("Incompatible TOLA ABI")

    def _check(self, status):
        if status:
            raise TolaError(self._lib.tola_last_error().decode("utf-8"))

    def encode(self, source, output, *, preset=Preset.STANDARD, workers=0):
        """Limit the encoder to the requested worker count. Zero selects it automatically."""
        if not isinstance(preset, Preset):
            raise TypeError("preset must be a tola.Preset")
        self._check(self._lib.tola_encode_file(_path(source), _path(output), preset.value, _workers(workers)))

    def encode_adaptive_dsd(self, source, output, *, workers=0, verify=False):
        """Encode a stereo LSB-first DSF with the Adaptive DSD method."""
        if type(workers) is not int or not 0 <= workers <= 0xFFFFFFFF:
            raise ValueError("workers must fit an unsigned 32-bit integer")
        flags = 16 | (4 if verify else 0)
        self._check(self._lib.tola_encode_file(_path(source), _path(output), flags, workers))

    def restore(self, source, output, *, workers=0):
        """Restore the source with the same worker limits as encode."""
        self._check(self._lib.tola_restore_file(_path(source), _path(output), _workers(workers)))

    def _open(self, path):
        handle = self._lib.tola_open_utf8(_path(path))
        self._check(not handle)
        return handle

    def info(self, path):
        handle = self._open(path)
        try:
            data = _Info()
            self._check(self._lib.tola_get_info(handle, c.byref(data)))
            return Info(
                data.frames,
                data.rate,
                data.channels,
                data.width,
                data.valid_bits,
                bool(data.float_pcm),
                bool(data.packed_dsd),
                data.mask,
                Compression(data.compression),
            )
        finally:
            self._lib.tola_close(handle)

    def dsd_samples(self, path):
        """Return the exact count of one-bit samples per channel."""
        handle = self._open(path)
        try:
            samples = c.c_uint64()
            self._check(self._lib.tola_get_dsd_samples(handle, c.byref(samples)))
            return samples.value
        finally:
            self._lib.tola_close(handle)

    def verify_adaptive_dsd(self, path):
        handle = self._open(path)
        try:
            self._check(self._lib.tola_verify_adaptive_dsd(handle))
        finally:
            self._lib.tola_close(handle)

    def read_dsd(self, path, first, count):
        """Read interleaved MSB-first DSD. Both arguments count bytes per channel."""
        return self._read(self._lib.tola_read_dsd, path, first, count)

    def read_frames(self, path, first, count):
        return self._read(self._lib.tola_read_range, path, first, count)

    def _read(self, reader, path, first, count):
        if not (0 <= first < 2**64 and 0 <= count < 2**64):
            raise ValueError("Frame offsets and counts must fit uint64")
        chunks = []
        failure = None

        @_Pcm
        def append(_context, data, size):
            nonlocal failure
            try:
                chunks.append(c.string_at(data, size))
                return 0
            except BaseException as error:  # noqa: BLE001 - propagate after the C callback returns
                failure = error
                return -1

        handle = self._open(path)
        try:
            status = reader(handle, first, count, append, None)
            if failure is not None:
                raise failure
            self._check(status)
            return b"".join(chunks)
        finally:
            self._lib.tola_close(handle)
