"""Build the x64 VLC 3 TOLA module and assemble its two DLLs in a local folder."""

import argparse
import shutil
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--vlc",
        type=Path,
        required=True,
        help="directory with the x64 VLC 3 libvlccore.dll",
    )
    p.add_argument(
        "--headers",
        type=Path,
        required=True,
        help="VLC 3 include directory containing vlc_plugin.h",
    )
    p.add_argument("--sdk", type=Path, required=True, help="built x64 TOLA DLL")
    p.add_argument("--zig", default="zig")
    p.add_argument("output", type=Path, help="local package directory")
    args = p.parse_args()
    archive = Path(__file__).resolve().parents[1]
    modules = args.output / "plugins/demux"
    modules.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            args.zig,
            "cc",
            "-target",
            "x86_64-windows-gnu",
            "-shared",
            "-O2",
            "-D__PLUGIN__",
            '-DMODULE_STRING="tola"',
            "-DMODULE_NAME=tola",
            "-I" + str(archive / "include"),
            "-I" + str(args.headers),
            archive / "vlc/tola.c",
            args.vlc / "libvlccore.dll",
            "-o",
            modules / "libtola_plugin.dll",
        ],
        check=True,
    )
    shutil.copy2(args.sdk, modules / "tola.dll")
    shutil.copy2(archive / "vlc/README.md", args.output / "README.md")


if __name__ == "__main__":
    main()
