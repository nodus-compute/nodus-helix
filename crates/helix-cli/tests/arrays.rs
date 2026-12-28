//! D1/D4: the CLI handles array programs — build writes a native executable
//! and a verification manifest covering array bounds sites, verify
//! re-derives the manifest, and the executable matches `helix run`.

use std::process::Command;

fn helix() -> Command {
    Command::new(env!("CARGO_BIN_EXE_helix"))
}

const ARR_DOT: &str = "\
@requires(len(a) == n and len(b) == n and n >= 0)
@ensures(result == sum(i, 0, n, a[i] * b[i]))
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

n = 8
xs = zeros(n)
ys = zeros(n)
i = 0
while i < n:
    xs[i] = i * 1.0
    ys[i] = 2.0
    i = i + 1
print(dot(xs, ys, n))
";

#[test]
fn build_verify_and_run_array_program() {
    let dir = std::env::temp_dir().join(format!("helix-d1-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("arr_dot.hx");
    std::fs::write(&file, ARR_DOT).expect("write");
    let bin = dir.join("arr_dot");

    let build = helix().arg("build").arg(&file).arg("-o").arg(&bin).output().expect("build");
    assert!(build.status.success(), "build failed:\n{}", String::from_utf8_lossy(&build.stderr));
    let manifest_path = dir.join("arr_dot.manifest.json");
    let manifest = std::fs::read_to_string(&manifest_path).expect("manifest");
    assert!(manifest.contains("\"bounds_discharged\": 2"), "array bounds sites in manifest:\n{manifest}");
    assert!(manifest.contains("\"rung\": \"VERIFIED\""));

    let verify = helix()
        .arg("verify")
        .arg(&file)
        .arg("--manifest")
        .arg(&manifest_path)
        .output()
        .expect("verify");
    assert!(verify.status.success(), "verify failed:\n{}", String::from_utf8_lossy(&verify.stderr));
    assert!(String::from_utf8_lossy(&verify.stdout).contains("matches the re-derived verification"));

    let native = Command::new(&bin).output().expect("run native");
    assert!(native.status.success());
    let eval = helix().arg("run").arg(&file).output().expect("run");
    assert_eq!(native.stdout, eval.stdout, "native executable output differs from helix run");

    let _ = std::fs::remove_dir_all(&dir);
}
