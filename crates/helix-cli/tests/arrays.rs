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
    // F2/I2: the row-blocked threaded matmul must produce exactly the serial
    // path's output at every thread count (per-cell k order is unchanged;
    // parallelism is over rows only). At n=128 the default auto-picks
    // threads; HELIX_MATMUL_THREADS overrides the count.
    let dir = std::env::temp_dir().join(format!("helix-f2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("matmul_threads.hx");
    std::fs::write(&file, ARR_MATMUL_128).expect("write");

    let eval = helix().arg("run").arg(&file).output().expect("eval");
    assert!(eval.status.success());
    let serial = helix()
        .env("HELIX_MATMUL_THREADS", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("serial");
    assert!(serial.status.success());
    assert_eq!(serial.stdout, eval.stdout, "serial matmul must match the evaluator");
    for th in ["2", "4", "8"] {
        let threaded = helix()
            .env("HELIX_MATMUL_THREADS", th)
            .arg("run")
            .arg("--vm")
            .arg(&file)
            .output()
            .expect("threaded");
        assert!(threaded.status.success());
        assert_eq!(
            serial.stdout, threaded.stdout,
            "threaded matmul (threads={th}) must be bit-identical to serial"
        );
    }
    // Default (auto-pick) at n=128 is threaded and bit-identical too.
    let auto = helix().arg("run").arg("--vm").arg(&file).output().expect("auto");
    assert!(auto.status.success());
    assert_eq!(serial.stdout, auto.stdout, "auto-picked matmul must be bit-identical to serial");
    // The debug label reports the auto-picked thread count and the override.
    let auto_dbg = helix()
        .env("HELIX_NATIVE_DEBUG", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("auto dbg");
    let auto_err = String::from_utf8_lossy(&auto_dbg.stderr);
    let cores = std::thread::available_parallelism().map(|c| c.get()).unwrap_or(1).clamp(1, 8);
    let want = format!("native: matmul n=128 threads={cores} blocks=");
    assert!(
        auto_err.contains(&want),
        "auto-pick label missing (wanted {want:?}):\n{auto_err}"
    );
    let serial_dbg = helix()
        .env("HELIX_NATIVE_DEBUG", "1")
        .env("HELIX_MATMUL_THREADS", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("serial dbg");
    let serial_err = String::from_utf8_lossy(&serial_dbg.stderr);
    assert!(
        serial_err.contains("native: matmul n=128 serial"),
        "serial label missing:\n{serial_err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn matmul_pinning_is_scheduling_only() {
    // J2: performance-core preference is scheduling only — outputs are
    // unchanged with and without it, and the debug label reports the
    // pinning status (or that it is off via HELIX_NO_PIN).
    let dir = std::env::temp_dir().join(format!("helix-j2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("matmul_pin.hx");
    std::fs::write(&file, ARR_MATMUL_SMALL).expect("write");
    let pinned = helix().arg("run").arg("--vm").arg(&file).output().expect("pinned");
    assert!(pinned.status.success());
    let unpinned = helix()
        .env("HELIX_NO_PIN", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("unpinned");
    assert!(unpinned.status.success());
    assert_eq!(pinned.stdout, unpinned.stdout, "pinning must not change outputs");
    let dbg = helix()
        .env("HELIX_NATIVE_DEBUG", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("dbg");
    let err = String::from_utf8_lossy(&dbg.stderr);
    assert!(err.contains("native: matmul worker pinning:"), "pinning label missing:\n{err}");
    #[cfg(target_os = "macos")]
    assert!(err.contains("affinity_rc=") && err.contains("qos_rc="), "pinning status missing:\n{err}");
    let dbg_off = helix()
        .env("HELIX_NATIVE_DEBUG", "1")
        .env("HELIX_NO_PIN", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("dbg off");
    let err_off = String::from_utf8_lossy(&dbg_off.stderr);
    assert!(err_off.contains("off (HELIX_NO_PIN)"), "HELIX_NO_PIN label missing:\n{err_off}");
    let _ = std::fs::remove_dir_all(&dir);
}

const ARR_MATMUL_POOL: &str = "\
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

n = 64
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
C1 = matmul(A, B, n)
C2 = matmul(A, B, n)
print(C1[0][0])
print(C2[0][0])
C1[0][0] = 99.0
print(C2[0][0])
print(C1[0][0])
";

#[test]
fn matmul_row_pool_preserves_values_and_aliasing() {
    // J3: pooled row buffers must not change values and must not alias
    // between two live results (mutating one result's row leaves the other
    // unchanged); outputs match the evaluator with and without the pool.
    let dir = std::env::temp_dir().join(format!("helix-j3-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("matmul_pool.hx");
    std::fs::write(&file, ARR_MATMUL_POOL).expect("write");
    let eval = helix().arg("run").arg(&file).output().expect("eval");
    assert!(eval.status.success());
    let pooled = helix().arg("run").arg("--vm").arg(&file).output().expect("pooled");
    assert!(pooled.status.success());
    assert_eq!(pooled.stdout, eval.stdout, "pooled matmul must match the evaluator");
    let unpooled = helix()
        .env("HELIX_NO_ROW_POOL", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("unpooled");
    assert!(unpooled.status.success());
    assert_eq!(pooled.stdout, unpooled.stdout, "pool must not change outputs");
    let out = String::from_utf8_lossy(&pooled.stdout);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 4, "unexpected output: {out}");
    assert_eq!(lines[0], lines[1], "two live results must have equal values");
    assert_eq!(lines[2], lines[1], "mutating one result must not change the other");
    assert_eq!(lines[3], "99.0", "mutation must land on the first result");
    let _ = std::fs::remove_dir_all(&dir);
}

const ARR_MATMUL_FMA: &str = "\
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

n = 64
A = []
r = 0
while r < n:
    row = zeros(n)
    c = 0
    while c < n:
        row[c] = ((r * n + c) % 7) * 0.1 + 0.3
        c = c + 1
    A = A + [row]
    r = r + 1
B = []
r = 0
while r < n:
    row = zeros(n)
    c = 0
    while c < n:
        row[c] = ((r + c) % 5) * 0.1 + 0.7
        c = c + 1
    B = B + [row]
    r = r + 1
C = matmul(A, B, n)
r = 0
while r < n:
    c = 0
    while c < n:
        print(C[r][c])
        c = c + 1
    r = r + 1
";

#[test]
fn matmul_fma_is_tolerance_gated() {
    // J1: the FMA micro-kernel is opt-in (HELIX_MATMUL_FMA=1) and
    // tolerance-only (max relative error <= 1e-12 vs the exact scalar
    // loop); the default path stays byte-identical to the evaluator.
    let dir = std::env::temp_dir().join(format!("helix-j1-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("matmul_fma.hx");
    std::fs::write(&file, ARR_MATMUL_FMA).expect("write");

    let eval = helix().arg("run").arg(&file).output().expect("eval");
    assert!(eval.status.success());
    let base = helix().arg("run").arg("--vm").arg(&file).output().expect("base");
    assert!(base.status.success());
    assert_eq!(base.stdout, eval.stdout, "default matmul must stay byte-identical to the evaluator");
    let fma = helix()
        .env("HELIX_MATMUL_FMA", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("fma");
    assert!(fma.status.success());
    let parse = |bytes: &[u8]| -> Vec<f64> {
        String::from_utf8_lossy(bytes)
            .lines()
            .map(|l| l.trim().parse::<f64>().expect("float"))
            .collect()
    };
    let a = parse(&base.stdout);
    let b = parse(&fma.stdout);
    assert_eq!(a.len(), 4096);
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f64;
    let mut differ = 0usize;
    for (x, y) in a.iter().zip(&b) {
        if x != y {
            differ += 1;
        }
        let denom = x.abs().max(y.abs()).max(1e-300);
        worst = worst.max((x - y).abs() / denom);
    }
    assert!(worst < 1e-12, "FMA matmul max rel error {worst:.3e}");
    assert!(differ > 0, "FMA path should differ in the last bits on rounding inputs");
    // FMA is deterministic across thread counts (per-cell k order unchanged).
    let fma_t1 = helix()
        .env("HELIX_MATMUL_FMA", "1")
        .env("HELIX_MATMUL_THREADS", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("fma t1");
    assert!(fma_t1.status.success());
    assert_eq!(fma.stdout, fma_t1.stdout, "FMA matmul must be identical across thread counts");
    let _ = std::fs::remove_dir_all(&dir);
}

const ARR_MATMUL_K1: &str = "\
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

def run(n):
    A = []
    r = 0
    while r < n:
        row = zeros(n)
        c = 0
        while c < n:
            row[c] = ((r * n + c) % 7) * 0.1 + 0.3
            c = c + 1
        A = A + [row]
        r = r + 1
    B = []
    r = 0
    while r < n:
        row = zeros(n)
        c = 0
        while c < n:
            row[c] = ((r + c) % 5) * 0.1 + 0.7
            c = c + 1
        B = B + [row]
        r = r + 1
    C = matmul(A, B, n)
    r = 0
    while r < n:
        c = 0
        while c < n:
            print(C[r][c])
            c = c + 1
        r = r + 1

run(16)
run(128)
run(256)
";

#[test]
fn k1_matmul_fma_large_n_and_tails() {
    // K1: the 8x6 FMA blocking (24 accumulators, no spills) with 8x4/8x2
    // column tails and 8-row blocks must stay within the FMA tolerance at
    // n=16 (8x4 tail), n=128 (8x2 tail) and n=256 (8x4 tail), be
    // deterministic across thread counts, and leave the default exact path
    // untouched (bit-identical to the evaluator at n=64 is covered above).
    let dir = std::env::temp_dir().join(format!("helix-k1-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("matmul_k1.hx");
    std::fs::write(&file, ARR_MATMUL_K1).expect("write");
    let base = helix().arg("run").arg("--vm").arg(&file).output().expect("base");
    assert!(base.status.success(), "base failed: {}", String::from_utf8_lossy(&base.stderr));
    let fma = helix()
        .env("HELIX_MATMUL_FMA", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("fma");
    assert!(fma.status.success(), "fma failed: {}", String::from_utf8_lossy(&fma.stderr));
    let fma_t1 = helix()
        .env("HELIX_MATMUL_FMA", "1")
        .env("HELIX_MATMUL_THREADS", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("fma t1");
    assert!(fma_t1.status.success(), "fma t1 failed: {}", String::from_utf8_lossy(&fma_t1.stderr));
    assert_eq!(fma.stdout, fma_t1.stdout, "FMA matmul must be identical across thread counts");
    let parse = |bytes: &[u8]| -> Vec<f64> {
        String::from_utf8_lossy(bytes)
            .lines()
            .map(|l| l.trim().parse::<f64>().expect("float"))
            .collect()
    };
    let a = parse(&base.stdout);
    let b = parse(&fma.stdout);
    assert_eq!(a.len(), 16 * 16 + 128 * 128 + 256 * 256);
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f64;
    let mut differ = 0usize;
    for (x, y) in a.iter().zip(&b) {
        if x != y {
            differ += 1;
        }
        let denom = x.abs().max(y.abs()).max(1e-300);
        worst = worst.max((x - y).abs() / denom);
    }
    assert!(worst < 1e-12, "FMA matmul max rel error {worst:.3e}");
    assert!(differ > 0, "FMA path should differ in the last bits on rounding inputs");
    let _ = std::fs::remove_dir_all(&dir);
}

const ARR_MATMUL_SMALL: &str = "\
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

def run(n):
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
    return C[0][0] + C[n - 1][n - 1]

print(run(16))
print(run(32))
print(run(64))
print(run(128))
print(run(256))
";

#[test]
fn matmul_auto_pick_threshold_labels() {
    // I2: serial below n=32, up to 4 threads at n=32..63, up to 8 at n>=64.
    let dir = std::env::temp_dir().join(format!("helix-i2-thr-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("matmul_small.hx");
    std::fs::write(&file, ARR_MATMUL_SMALL).expect("write");
    let out = helix()
        .env("HELIX_NATIVE_DEBUG", "1")
        .arg("run")
        .arg("--vm")
        .arg(&file)
        .output()
        .expect("run");
    assert!(out.status.success(), "run failed: {}", String::from_utf8_lossy(&out.stderr));
    let err = String::from_utf8_lossy(&out.stderr);
    let cores = std::thread::available_parallelism().map(|c| c.get()).unwrap_or(1);
    assert!(err.contains("native: matmul n=16 serial"), "n=16 must stay serial:\n{err}");
    let want32 = format!("native: matmul n=32 threads={} blocks=4", cores.clamp(1, 4));
    assert!(err.contains(&want32), "n=32 auto-pick label missing (wanted {want32:?}):\n{err}");
    let want64 = format!("native: matmul n=64 threads={} blocks=8", cores.clamp(1, 4));
    assert!(err.contains(&want64), "n=64 auto-pick label missing (wanted {want64:?}):\n{err}");
    let want128 = format!("native: matmul n=128 threads={} blocks=16", cores.clamp(1, 8));
    assert!(err.contains(&want128), "n=128 auto-pick label missing (wanted {want128:?}):\n{err}");
    let want256 = format!("native: matmul n=256 threads={} blocks=32", cores.clamp(1, 8));
    assert!(err.contains(&want256), "n=256 auto-pick label missing (wanted {want256:?}):\n{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

const ARR_MATMUL_NAN: &str = "\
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

n = 64
inf = 1.0e308 * 10.0
nan = inf - inf
A = []
r = 0
while r < n:
    row = zeros(n)
    c = 0
    while c < n:
        if r == 0:
            row[c] = inf
        elif (r + c) % 7 == 0:
            row[c] = nan
        elif (r + c) % 7 == 1:
            row[c] = -inf
        elif (r + c) % 7 == 2:
            row[c] = 0.0
        else:
            row[c] = ((r * n + c) % 11) * 0.5 - 2.0
        c = c + 1
    A = A + [row]
    r = r + 1
B = []
r = 0
while r < n:
    row = zeros(n)
    c = 0
    while c < n:
        if c == 0:
            row[c] = 1.0
        elif (r * 3 + c) % 5 == 0:
            row[c] = nan
        elif (r * 3 + c) % 5 == 1:
            row[c] = inf
        elif (r * 3 + c) % 5 == 2:
            row[c] = -inf
        elif (r * 3 + c) % 5 == 3:
            row[c] = 0.0
        else:
            row[c] = ((r + c) % 13) * 0.25 - 1.0
        c = c + 1
    B = B + [row]
    r = r + 1
C = matmul(A, B, n)
print(C[0][0])
print(C[0][1])
print(C[1][0])
print(C[1][1])
print(C[63][63])
";

#[test]
fn matmul_nan_and_inf_match_evaluator() {
    // I2: the kernel canonicalizes output cells once instead of per
    // operation; NaN and inf cells must print exactly like the evaluator's
    // scalar loop (n=64 exercises the threaded path).
    let dir = std::env::temp_dir().join(format!("helix-i2-nan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("matmul_nan.hx");
    std::fs::write(&file, ARR_MATMUL_NAN).expect("write");
    let eval = helix().arg("run").arg(&file).output().expect("eval");
    assert!(eval.status.success(), "eval failed: {}", String::from_utf8_lossy(&eval.stderr));
    let native = helix().arg("run").arg("--vm").arg(&file).output().expect("native");
    assert!(native.status.success(), "native failed: {}", String::from_utf8_lossy(&native.stderr));
    assert_eq!(
        String::from_utf8_lossy(&eval.stdout),
        String::from_utf8_lossy(&native.stdout),
        "NaN/inf matmul output must match the evaluator"
    );
    let out = String::from_utf8_lossy(&native.stdout);
    assert!(out.contains("inf"), "expected an inf cell: {out}");
    assert!(out.contains("nan"), "expected a nan cell: {out}");
    let _ = std::fs::remove_dir_all(&dir);
}
