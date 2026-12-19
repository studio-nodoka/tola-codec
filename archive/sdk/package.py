"""Build a relocatable native C SDK ZIP for the active Rust host toolchain."""

import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="directory for the finished ZIP")
    args = parser.parse_args()
    rust = subprocess.check_output(["rustc", "-vV"], text=True)
    host = next(
        line.removeprefix("host: ")
        for line in rust.splitlines()
        if line.startswith("host: ")
    )
    if host.endswith("windows-msvc"):
        libraries = {"tola.dll": "bin/tola.dll", "tola.dll.lib": "lib/tola.lib"}
    elif "linux" in host:
        libraries = {"libtola.so": "lib/libtola.so"}
    elif host.endswith("apple-darwin"):
        libraries = {"libtola.dylib": "lib/libtola.dylib"}
    else:
        parser.error(f"unsupported SDK host: {host}")

    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--format-version=1"], cwd=ARCHIVE
        )
    )
    package = next(p for p in metadata["packages"] if p["name"] == "tola-archive")
    version = package["version"]
    if f'#define TOLA_SDK_VERSION "{version}"' not in (
        ARCHIVE / "include/tola.h"
    ).read_text(encoding="utf-8").splitlines():
        parser.error(f"tola.h must match native SDK version {version}")
    for binding in ("python/pyproject.toml", "kotlin/build.gradle.kts"):
        if f'version = "{version}"' not in (HERE / binding).read_text(encoding="utf-8").splitlines():
            parser.error(f"{binding} must match native SDK version {version}")
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "--lib", "--target", host],
        cwd=ARCHIVE,
        check=True,
    )
    build = Path(metadata["target_directory"]) / host / "release"
    args.destination.mkdir(parents=True, exist_ok=True)
    path = args.destination / f"tola-c-sdk-{version}-{host}.zip"
    files = {build / source: dest for source, dest in libraries.items()}
    files[ARCHIVE.parent / "LICENSE"] = "LICENSE"
    files[ARCHIVE / "include/tola.h"] = "include/tola.h"
    files[HERE / "TOLAConfig.cmake"] = "lib/cmake/TOLA/TOLAConfig.cmake"
    files[HERE / "README.md"] = "README.md"
    for name in ["CMakeLists.txt", "tola_example.c"]:
        files[HERE / "example" / name] = f"example/{name}"
    files[HERE / "include/tola.hpp"] = "include/tola.hpp"
    files[HERE / "BINDINGS.md"] = "BINDINGS.md"
    for binding, patterns in {
        "python": ["pyproject.toml", "tola/*.py"],
        "swift": ["Package.swift", "Sources/**/*"],
        "kotlin": ["*.gradle.kts", "src/main/kotlin/**/*.kt"],
    }.items():
        for pattern in patterns:
            for source in (HERE / binding).glob(pattern):
                if source.is_file():
                    files[source] = source.relative_to(HERE).as_posix()
    with TemporaryDirectory(dir=args.destination) as staging:
        temporary = Path(staging) / path.name
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as sdk:
            sdk.write(ARCHIVE.parent / "LICENSE", "python/LICENSE")
            pc = (HERE / "tola.pc.in").read_text().replace("@VERSION@", version)
            sdk.writestr("lib/pkgconfig/tola.pc", pc)
            for source, destination in files.items():
                sdk.write(source, destination)
        temporary.replace(path)
    print(path.resolve())


if __name__ == "__main__":
    main()
