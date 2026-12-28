//! R3: proof-carrying build artifacts. `helix build` writes a verification
//! manifest next to the binary; `helix verify --manifest` re-derives it from
//! the source and compares it, and rejects a tampered manifest.

use std::path::PathBuf;
use std::process::Command;

fn examples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

fn helix() -> Command {
    Command::new(env!("CARGO_BIN_EXE_helix"))
}

#[test]
fn build_writes_manifest_and_verify_re_derives_it() {
    let dir = examples_dir();
    let out_dir = std::env::temp_dir().join(format!("helix-r3-{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).expect("temp dir");
    let file = dir.join("dot.hx");
    let bin = out_dir.join("dot");
    let build = helix()
        .arg("build")
        .arg(&file)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("helix build");
    assert!(
        build.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let manifest_path = out_dir.join("dot.manifest.json");
    let manifest = std::fs::read_to_string(&manifest_path).expect("manifest written next to binary");
    assert!(manifest.contains("\"manifest_version\": 1"));
    assert!(manifest.contains("\"source_sha256\": \""));
    assert!(manifest.contains("\"discharge_key\": \""));
    assert!(manifest.contains("\"rung\": \"VERIFIED\""));
    assert!(manifest.contains("\"elided\": true"));
    assert!(manifest.contains("\"kind\": \"unsat\""));
    assert!(manifest.contains("\"lean_lemma\": \"vm_refines_eval_bounded\""));
    assert!(manifest.contains("\"bounds_discharged\": 2"));

    let ok = helix()
        .arg("verify")
        .arg(&file)
        .arg("--manifest")
        .arg(&manifest_path)
        .output()
        .expect("helix verify");
    assert!(
        ok.status.success(),
        "verify rejected a fresh manifest: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(String::from_utf8_lossy(&ok.stdout).contains("matches the re-derived verification"));

    // Tamper with the manifest: flip one elided flag. verify must reject it.
    let tampered = manifest.replace("\"elided\": true", "\"elided\": false");
    assert_ne!(tampered, manifest);
    let bad_path = out_dir.join("tampered.manifest.json");
    std::fs::write(&bad_path, &tampered).expect("write tampered manifest");
    let bad = helix()
        .arg("verify")
        .arg(&file)
        .arg("--manifest")
        .arg(&bad_path)
        .output()
        .expect("helix verify");
    assert!(!bad.status.success(), "verify accepted a tampered manifest");
    assert!(String::from_utf8_lossy(&bad.stderr).contains("does NOT match"));

    let _ = std::fs::remove_dir_all(&out_dir);
}
