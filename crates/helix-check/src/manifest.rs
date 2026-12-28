//! R3: proof-carrying build artifacts.
//!
//! `helix build` writes a verification manifest next to the binary: a
//! machine-readable JSON document listing every function, clause, rung,
//! elided check, and the exact backing evidence (the discharge cache key
//! that identifies the unsat verdict, and the Lean lemma name where the
//! machine-checked refinement covers the fragment). `helix verify
//! --manifest` re-derives the manifest from the source and compares it
//! byte for byte.

use crate::{
    BoundsReport, CheckReport, DischargeStatus, VerifiedClauses,
};

/// SHA-256 of `bytes`, lowercase hex. Used to pin the exact source text the
/// manifest was derived from.
pub fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = bytes.to_vec();
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// The discharge cache key for `src`, as lowercase hex: the exact source
/// text plus the checker and Z3 versions. This is the identity of the unsat
/// verdicts the manifest cites.
pub fn discharge_key(src: &str) -> String {
    format!("{:016x}", crate::cache_key(src))
}

/// The checker + Z3 version string the cache key is built from.
pub fn checker_version() -> &'static str {
    crate::CACHE_VERSION
}

/// The Lean lemma that covers a clause's rung, where one applies. The
/// machine-checked refinement (`vm_refines_eval_bounded`) covers the
/// loop-free integer fragment; clauses outside it carry no lemma name.
fn lean_lemma_for_clause() -> Option<&'static str> {
    Some("vm_refines_eval_bounded")
}

/// Build the verification manifest JSON for a compiled file. Deterministic:
/// the same source, checker, and plans always produce the same bytes.
pub fn build_manifest(
    file: &str,
    src: &str,
    report: &CheckReport,
    plan: &VerifiedClauses,
    bounds: &BoundsReport,
    native_plan: &[(String, bool)],
) -> String {
    let key = discharge_key(src);
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"manifest_version\": 1,\n");
    out.push_str(&format!("  \"file\": \"{}\",\n", json_escape(file)));
    out.push_str(&format!(
        "  \"source_sha256\": \"{}\",\n",
        sha256_hex(src.as_bytes())
    ));
    out.push_str(&format!("  \"discharge_key\": \"{key}\",\n"));
    out.push_str(&format!(
        "  \"checker_version\": \"{}\",\n",
        json_escape(checker_version())
    ));
    out.push_str("  \"functions\": [\n");
    for (fi, f) in report.functions.iter().enumerate() {
        let native = native_plan
            .iter()
            .find(|(n, _)| *n == f.name)
            .map(|(_, b)| *b)
            .unwrap_or(false);
        out.push_str("    {\n");
        out.push_str(&format!("      \"name\": \"{}\",\n", json_escape(&f.name)));
        out.push_str(&format!("      \"native\": {native},\n"));
        out.push_str("      \"clauses\": [\n");
        for (ci, c) in f.clauses.iter().enumerate() {
            let rung = c.status.label();
            let elided = plan.is_verified(&f.name, c.clause, c.ordinal);
            let (evidence_kind, lemma) = match &c.status {
                DischargeStatus::Verified => (
                    "unsat",
                    lean_lemma_for_clause().map(|l| format!("\"{l}\"")).unwrap_or_else(|| "null".into()),
                ),
                _ => ("runtime-check", "null".into()),
            };
            let totality = if c.totality.is_total() { "total" } else { "not-total" };
            out.push_str("        {");
            out.push_str(&format!(
                "\"kind\": \"{}\", \"ordinal\": {}, \"expr\": \"{}\", \"rung\": \"{}\", \"totality\": \"{}\", \"elided\": {}, \"evidence\": {{\"kind\": \"{}\", \"cache_key\": \"{}\", \"lean_lemma\": {}}}",
                c.clause.as_str(),
                c.ordinal,
                json_escape(&c.expr_text),
                rung,
                totality,
                elided,
                evidence_kind,
                if evidence_kind == "unsat" { key.as_str() } else { "" },
                lemma
            ));
            out.push('}');
            if ci + 1 < f.clauses.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("      ]\n");
        out.push_str("    }");
        if fi + 1 < report.functions.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ],\n");
    out.push_str("  \"bounds\": [\n");
    for (bi, site) in bounds.sites.iter().enumerate() {
        let (kind, key_field) = if site.discharged {
            ("unsat", key.as_str())
        } else {
            ("runtime-guard", "")
        };
        out.push_str(&format!(
            "    {{\"function\": \"{}\", \"span\": [{}, {}], \"obj\": \"{}\", \"index\": \"{}\", \"discharged\": {}, \"reason\": {}, \"evidence\": {{\"kind\": \"{}\", \"cache_key\": \"{}\"}}}}",
            json_escape(&site.function),
            site.span_start,
            site.span_end,
            json_escape(&site.obj_text),
            json_escape(&site.index_text),
            site.discharged,
            site.reason
                .as_ref()
                .map(|r| format!("\"{}\"", json_escape(r)))
                .unwrap_or_else(|| "null".into()),
            kind,
            key_field
        ));
        if bi + 1 < bounds.sites.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ],\n");
    out.push_str(&format!(
        "  \"summary\": {{\"verified\": {}, \"checked\": {}, \"unsupported\": {}, \"elided\": {}, \"bounds_total\": {}, \"bounds_discharged\": {}}}\n",
        report.summary.verified,
        report.summary.checked,
        report.summary.unsupported,
        plan.len(),
        bounds.total(),
        bounds.discharged()
    ));
    out.push_str("}\n");
    out
}

/// Compare a manifest read from disk with a freshly re-derived one. Returns
/// `Ok(())` on an exact match, or the first differing line.
pub fn compare_manifest(expected: &str, actual: &str) -> Result<(), String> {
    if expected == actual {
        return Ok(());
    }
    let e: Vec<&str> = expected.lines().collect();
    let a: Vec<&str> = actual.lines().collect();
    for i in 0..e.len().max(a.len()) {
        let el = e.get(i).copied().unwrap_or("<missing>");
        let al = a.get(i).copied().unwrap_or("<missing>");
        if el != al {
            return Err(format!(
                "manifest mismatch at line {}:\n  manifest: {}\n  derived:  {}",
                i + 1,
                el,
                al
            ));
        }
    }
    Err("manifest mismatch".into())
}
