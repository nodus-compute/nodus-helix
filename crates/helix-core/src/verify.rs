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

/// Bounds-check elision plan (V2): spans of index expressions whose
/// `0 <= idx < len(obj)` obligation a same-compile discharge proved under
/// the function's `@requires` facts and path condition. The native
/// compiler skips the bounds guard at exactly these sites.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BoundsElision {
    spans: HashSet<(usize, usize)>,
}

impl BoundsElision {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, start: usize, end: usize) {
        self.spans.insert((start, end));
    }

    pub fn contains(&self, start: usize, end: usize) -> bool {
        self.spans.contains(&(start, end))
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.spans.iter()
    }
}

/// Integer-overflow elision plan (I1b): spans of counted integer
/// accumulator loops whose reassociated (vectorized) sum a same-compile
/// discharge proved overflow-free under the function's `@requires` facts
/// (`|acc0| + trip * max|g| <= i64::MAX`). Integer addition is exact when
/// no partial sum overflows, so the native compiler may run the loop with
/// several accumulators at exactly these sites; every other integer
/// reduction stays scalar.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OverflowElision {
    spans: HashSet<(usize, usize)>,
}

impl OverflowElision {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, start: usize, end: usize) {
        self.spans.insert((start, end));
    }

    pub fn contains(&self, start: usize, end: usize) -> bool {
        self.spans.contains(&(start, end))
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.spans.iter()
    }
}

/// K2: list elementwise raw-buffer plan. Spans of `out[i] = <expr>` assignments
/// in counted elementwise loops whose output list the same-compile freshness
/// analysis proved to be a fresh, unshared local list (never a parameter,
/// alias, or captured reference). Only these loops may run the raw-buffer
/// elementwise helper over list storage; every other list loop stays scalar.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListElementwiseElision {
    spans: HashSet<(usize, usize)>,
}

impl ListElementwiseElision {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, start: usize, end: usize) {
        self.spans.insert((start, end));
    }

    pub fn contains(&self, start: usize, end: usize) -> bool {
        self.spans.contains(&(start, end))
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.spans.iter()
    }
}
