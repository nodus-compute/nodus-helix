#!/usr/bin/env python3
"""Cross-tool catch-rate runner (stage N4, superiority audit BR2/T3).

Runs mypy and pyright over the typed-Python transcription of the Helix
mutation corpus (tools/cross_tool/mutants/, exported by
`cargo test --release --test cross_tool -- --ignored`) and compares their
catch rate with the Helix harness's: how many of the same mutants does a
static type checker catch?

Usage: python3 tools/cross_tool/run.py [--mypy-cmd "uvx mypy"] [--pyright-cmd "uvx pyright"]
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run_mypy(files, cmd):
    out = subprocess.run(cmd.split() + ["--no-error-summary", "--no-pretty"] + files,
                         capture_output=True, text=True)
    caught = set()
    for line in out.stdout.splitlines():
        m = re.match(r"^(.+?):\d+: error:", line)
        if m:
            caught.add(os.path.basename(m.group(1)))
    return caught, out.stdout + out.stderr


def run_pyright(files, cmd):
    out = subprocess.run(cmd.split() + ["--outputjson"] + files, capture_output=True, text=True)
    caught = set()
    try:
        data = json.loads(out.stdout)
        for d in data.get("generalDiagnostics", []):
            if d.get("severity") == "error":
                caught.add(os.path.basename(d.get("file", "")))
    except json.JSONDecodeError:
        pass
    return caught, out.stdout + out.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mypy-cmd", default="uvx mypy")
    ap.add_argument("--pyright-cmd", default="uvx pyright")
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(HERE, "manifest.json")))
    files = [os.path.join(HERE, "mutants", e["file"]) for e in manifest]
    mypy_caught, mypy_log = run_mypy(files, args.mypy_cmd)
    pyright_caught, pyright_log = run_pyright(files, args.pyright_cmd)

    rows = []
    for e in manifest:
        f = e["file"]
        rows.append({
            **e,
            "helix_caught": e["expect"] not in ("pass", "slip"),
            "mypy_caught": f in mypy_caught,
            "pyright_caught": f in pyright_caught,
        })

    mutants = [r for r in rows if r["expect"] != "pass"]
    goods = [r for r in rows if r["expect"] == "pass"]
    n = len(mutants)
    helix = sum(r["helix_caught"] for r in mutants)
    mypy = sum(r["mypy_caught"] for r in mutants)
    pyright = sum(r["pyright_caught"] for r in mutants)
    good_clean_mypy = sum(not r["mypy_caught"] for r in goods)
    good_clean_pyright = sum(not r["pyright_caught"] for r in goods)

    by_class = {}
    for r in mutants:
        c = by_class.setdefault(r["class"], {"n": 0, "helix": 0, "mypy": 0, "pyright": 0})
        c["n"] += 1
        c["helix"] += r["helix_caught"]
        c["mypy"] += r["mypy_caught"]
        c["pyright"] += r["pyright_caught"]

    print(f"mutants: {n} (plus {len(goods)} correct kernels)")
    print(f"  Helix contracts/runtime floor caught: {helix}/{n}")
    print(f"  mypy caught:    {mypy}/{n}   (correct kernels clean: {good_clean_mypy}/{len(goods)})")
    print(f"  pyright caught: {pyright}/{n}   (correct kernels clean: {good_clean_pyright}/{len(goods)})")
    print(f"{'class':<24} {'n':>4} {'helix':>6} {'mypy':>6} {'pyright':>8}")
    for c, v in sorted(by_class.items()):
        print(f"{c:<24} {v['n']:>4} {v['helix']:>6} {v['mypy']:>6} {v['pyright']:>8}")

    result = {
        "mutants": n,
        "correct_kernels": len(goods),
        "helix_caught": helix,
        "mypy_caught": mypy,
        "pyright_caught": pyright,
        "correct_clean_mypy": good_clean_mypy,
        "correct_clean_pyright": good_clean_pyright,
        "by_class": by_class,
        "rows": rows,
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(HERE, "mypy.log"), "w") as f:
        f.write(mypy_log)
    with open(os.path.join(HERE, "pyright.log"), "w") as f:
        f.write(pyright_log)
    print(f"wrote {os.path.join(HERE, 'results.json')}")


if __name__ == "__main__":
    main()
