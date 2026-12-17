// The three packages compile the same Rust modules with distinct packet profiles.
use std::env;

fn main() {
    println!("cargo:rerun-if-changed=../build.rs");
    for flag in ["tola_file", "tola_archive", "tola_live", "tola_native"] {
        println!("cargo:rustc-check-cfg=cfg({flag})");
    }
    let flag = match env!("CARGO_PKG_NAME") {
        "tola-kernel-file" => "tola_file",
        "tola-kernel-archive" => "tola_archive",
        "tola-kernel-live" => "tola_live",
        _ => unreachable!(),
    };
    println!("cargo:rustc-cfg={flag}");

    // A generic x86-64 binary uses runtime dispatch. Other targets use the scalar path.
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    if env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "x86_64"
        && ["popcnt", "avx2", "avx512f", "avx512vl", "avx512bw", "avx512vbmi2"]
            .iter().all(|want| features.split(',').any(|item| item == *want))
    {
        println!("cargo:rustc-cfg=tola_native");
    }
}
