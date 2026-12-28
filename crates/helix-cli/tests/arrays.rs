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

const ARR_KERNELS: &str = "\
@requires(len(xs) == n and n >= 0)
@ensures(len(result) == n)
def relu(xs, n):
    out = zeros(n)
    i = 0
    while i < n:
        if xs[i] > 0.0:
            out[i] = xs[i]
        else:
            out[i] = 0.0
        i = i + 1
    return out

@requires(len(xs) == n and n >= 1)
def softmax(xs, n):
    m = xs[0]
    i = 1
    while i < n:
        if xs[i] > m:
            m = xs[i]
        i = i + 1
    s = 0.0
    i = 0
    while i < n:
        s = s + exp(xs[i] - m)
        i = i + 1
    out = zeros(n)
    i = 0
    while i < n:
        out[i] = exp(xs[i] - m) / s
        i = i + 1
    return out

@requires(n >= 0)
@requires(len(A) == n and len(B) == n)
@requires(forall(r, 0, n, len(A[r]) == n and len(B[r]) == n))
def matmul(A, B, n):
    result = []
    r = 0
    while r < n:
        row = zeros(n)
        c = 0
        while c < n:
            cell = 0.0
            k = 0
            while k < n:
                cell = cell + A[r][k] * B[k][c]
                k = k + 1
            row[c] = cell
            c = c + 1
        result = result + [row]
        r = r + 1
    return result

n = 4
xs = zeros(n)
i = 0
while i < n:
    xs[i] = ((i * 7) % 13) * 0.5 - 3.0
    i = i + 1
print(relu(xs, n))
print(softmax(xs, n))
A = []
r = 0
while r < n:
    row = zeros(n)
    c = 0
    while c < n:
        row[c] = ((r * n + c) % 7) * 0.5
        c = c + 1
    A = A + [row]
    r = r + 1
print(matmul(A, A, n))
";

#[test]
fn build_verify_and_run_array_kernels() {
    let dir = std::env::temp_dir().join(format!("helix-d5-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("arr_kernels.hx");
    std::fs::write(&file, ARR_KERNELS).expect("write");
    let bin = dir.join("arr_kernels");

    let build = helix()
        .env("HELIX_AOT_DIR", dir.join("aot"))
        .arg("build")
        .arg(&file)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("build");
    assert!(build.status.success(), "build failed:\n{}", String::from_utf8_lossy(&build.stderr));
    let manifest_path = dir.join("arr_kernels.manifest.json");
    let manifest = std::fs::read_to_string(&manifest_path).expect("manifest");
    // relu 2 + softmax 5 + matmul 4 = 11 array index sites discharged.
    assert!(manifest.contains("\"bounds_discharged\": 11"), "array bounds sites in manifest:\n{manifest}");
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

const ARR_SOFTMAX: &str = "\
@requires(len(xs) == n and n >= 1)
def softmax(xs, n):
    m = xs[0]
    i = 1
    while i < n:
        if xs[i] > m:
            m = xs[i]
        i = i + 1
    s = 0.0
    i = 0
    while i < n:
        s = s + exp(xs[i] - m)
        i = i + 1
    out = zeros(n)
    i = 0
    while i < n:
        out[i] = exp(xs[i] - m) / s
        i = i + 1
    return out

n = 64
xs = zeros(n)
i = 0
while i < n:
    xs[i] = ((i * 13) % 29) * 0.1 - 1.4
    i = i + 1
p = softmax(xs, n)
i = 0
while i < n:
    print(p[i])
    i = i + 1
";

#[test]
fn vec_exp_softmax_is_tolerance_gated() {
    // E3: the vector exp path is opt-in (HELIX_VEC_EXP=1) and tolerance-
    // only; the default path stays byte-identical to the VM reference.
    let dir = std::env::temp_dir().join(format!("helix-e3-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("softmax_vec.hx");
    std::fs::write(&file, ARR_SOFTMAX).expect("write");

    let base = helix().arg("run").arg("--vm").arg(&file).output().expect("base");
    assert!(base.status.success());
    let vec = helix()
        .env("HELIX_VEC_EXP", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("vec");
    assert!(vec.status.success());
    let eval = helix().arg("run").arg(&file).output().expect("eval");
    assert_eq!(base.stdout, eval.stdout, "default path must stay byte-identical");

    let parse = |bytes: &[u8]| -> Vec<f64> {
        String::from_utf8_lossy(bytes)
            .lines()
            .map(|l| l.trim().parse::<f64>().expect("float"))
            .collect()
    };
    let a = parse(&base.stdout);
    let b = parse(&vec.stdout);
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f64;
    for (x, y) in a.iter().zip(&b) {
        let denom = x.abs().max(y.abs()).max(1e-300);
        worst = worst.max((x - y).abs() / denom);
    }
    assert!(worst < 1e-12, "vec exp softmax max rel error {worst:.3e}");
    assert!(a != b, "vec exp path should differ in the last bits (tolerance-only)");
    let _ = std::fs::remove_dir_all(&dir);
}

const ARR_MATMUL_128: &str = "\
@requires(n >= 0)
@requires(len(A) == n and len(B) == n)
@requires(forall(r, 0, n, len(A[r]) == n and len(B[r]) == n))
def matmul(A, B, n):
    result = []
    r = 0
    while r < n:
        row = zeros(n)
        c = 0
        while c < n:
            cell = 0.0
            k = 0
            while k < n:
                cell = cell + A[r][k] * B[k][c]
                k = k + 1
            row[c] = cell
            c = c + 1
        result = result + [row]
        r = r + 1
    return result

n = 128
A = []
r = 0
while r < n:
    row = zeros(n)
    c = 0
    while c < n:
        row[c] = ((r * n + c) % 7) * 0.5
        c = c + 1
    A = A + [row]
    r = r + 1
B = []
r = 0
while r < n:
    row = zeros(n)
    c = 0
    while c < n:
        row[c] = ((r + c) % 5) * 0.25
        c = c + 1
    B = B + [row]
    r = r + 1
C = matmul(A, B, n)
print(C[0][0] + C[n - 1][n - 1])
print(C[63][17])
";

#[test]
fn threaded_matmul_is_bit_identical_to_serial() {
    // F2: the opt-in row-blocked threaded matmul (HELIX_MATMUL_THREADS=4)
    // must produce exactly the serial path's output (per-cell k order is
    // unchanged; parallelism is over rows only).
    let dir = std::env::temp_dir().join(format!("helix-f2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("matmul_threads.hx");
    std::fs::write(&file, ARR_MATMUL_128).expect("write");

    let serial = helix().arg("run").arg("--vm").arg(&file).output().expect("serial");
    assert!(serial.status.success());
    let threaded = helix()
        .env("HELIX_MATMUL_THREADS", "4")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("threaded");
    assert!(threaded.status.success());
    assert_eq!(serial.stdout, threaded.stdout, "threaded matmul must be bit-identical to serial");
    let eval = helix().arg("run").arg(&file).output().expect("eval");
    assert_eq!(serial.stdout, eval.stdout, "serial matmul must match the evaluator");
    let _ = std::fs::remove_dir_all(&dir);
}
