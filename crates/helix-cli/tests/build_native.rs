//! C1 acceptance: every example compiles with `helix build` to a native
//! executable whose output is byte-identical to `helix run` (the evaluator).

use std::path::PathBuf;
use std::process::Command;

fn examples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

fn helix() -> Command {
    Command::new(env!("CARGO_BIN_EXE_helix"))
}

#[test]
fn all_examples_build_to_native_executables_with_identical_output() {
    let dir = examples_dir();
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .expect("examples dir")
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("hx") {
                p.file_stem().and_then(|s| s.to_str()).map(|s| s.to_string())
            } else {
                None
            }
        })
        .collect();
    names.sort();
    assert_eq!(names.len(), 7, "expected the seven examples, got {names:?}");

    let out_dir = std::env::temp_dir().join(format!("helix-c1-{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).expect("temp dir");

    for name in &names {
        let file = dir.join(format!("{name}.hx"));
        let bin = out_dir.join(name);
        let build = helix()
            .arg("build")
            .arg(&file)
            .arg("-o")
            .arg(&bin)
            .output()
            .expect("run helix build");
        assert!(
            build.status.success(),
            "helix build failed for {name}:\n{}",
            String::from_utf8_lossy(&build.stderr)
        );
        let build_log = String::from_utf8_lossy(&build.stdout);
        assert!(
            build_log.contains("native executable"),
            "build output for {name} does not label the native executable:\n{build_log}"
        );

        let native = Command::new(&bin).output().expect("run native executable");
        assert!(
            native.status.success(),
            "native executable failed for {name}:\n{}",
            String::from_utf8_lossy(&native.stderr)
        );

        let eval = helix().arg("run").arg(&file).output().expect("run helix run");
        assert!(eval.status.success(), "helix run failed for {name}");
        assert_eq!(
            native.stdout, eval.stdout,
            "native output differs from the evaluator for {name}"
        );
    }
    let _ = std::fs::remove_dir_all(&out_dir);
}
