//! Static-discharge elision plan.
//!
//! A `VerifiedClauses` set names the contract clauses that a same-compile
//! Z3 discharge proved (VERIFIED), so the compiler may drop their runtime
//! checks. Only a VERIFIED verdict may enter this set: the plan is built
//! from the discharge report and re-checked against it by the honesty gate
//! in `helix-check` before any backend runs.

use crate::error::ClauseKind;
use std::collections::HashSet;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifiedClauses {
    clauses: HashSet<(String, ClauseKind, usize)>,
}

impl VerifiedClauses {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, function: &str, kind: ClauseKind, ordinal: usize) {
        self.clauses.insert((function.to_string(), kind, ordinal));
    }

    pub fn is_verified(&self, function: &str, kind: ClauseKind, ordinal: usize) -> bool {
        self.clauses.contains(&(function.to_string(), kind, ordinal))
    }

    pub fn len(&self) -> usize {
        self.clauses.len()
    }

    pub fn is_empty(&self) -> bool {
        self.clauses.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &(String, ClauseKind, usize)> {
        self.clauses.iter()
    }
}
