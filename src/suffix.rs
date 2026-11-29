//! Suffix-lookup drafter (no weights, no GPU) — port of Strata 0.2.23's
//! `engine/src/spec/suffix_drafter.cpp`.
//!
//! Proposes the tokens that followed the longest earlier occurrence of the
//! sequence's current suffix: when the output quotes its input (edits,
//! refactors, repeated code) the continuation is usually exact. Index: every
//! trigram of the history (prompt + accepted output) maps to its 4 most recent
//! end positions in a fixed-size open-addressing table, so memory is bounded
//! (~20 bytes per history token) and appends are O(1). A proposal checks those
//! candidates, extends each match backwards up to `max_match`, and takes the
//! longest (most recent on ties). Matches shorter than `min_match` propose
//! nothing.

const WAYS: usize = 4;

fn mix(x: u64) -> u64 {
    let x = x ^ (x >> 33);
    let x = x.wrapping_mul(0xff51afd7ed558ccdu64);
    let x = x ^ (x >> 33);
    let x = x.wrapping_mul(0xc4ceb9fe1a85ec53u64);
    x ^ (x >> 33)
}

#[derive(Clone)]
struct Slot {
    key: u64,
    pos: [u32; WAYS],
    n: u8,
}

impl Slot {
    fn empty() -> Self {
        Slot { key: 0, pos: [0; WAYS], n: 0 }
    }
}

pub struct SuffixDrafter {
    min_match: usize,
    max_match: usize,
    hist: Vec<i32>,
    table: Vec<Slot>,
    mask: usize,
    last_match: usize,
}

impl SuffixDrafter {
    pub fn new(min_match: usize, max_match: usize, capacity_tokens: usize) -> Self {
        let min_match = min_match.max(3);
        let max_match = max_match.max(min_match);
        let mut cap = 1;
        while cap < capacity_tokens * 2 {
            cap <<= 1;
        }
        SuffixDrafter {
            min_match,
            max_match,
            hist: Vec::with_capacity(capacity_tokens.min(1 << 20)),
            table: vec![Slot::empty(); cap],
            mask: cap - 1,
            last_match: 0,
        }
    }

    pub fn reset(&mut self) {
        self.hist.clear();
        for s in self.table.iter_mut() {
            s.key = 0;
            s.pos = [0; WAYS];
            s.n = 0;
        }
        self.last_match = 0;
    }

    fn key_at(&self, end: usize) -> u64 {
        let a = (self.hist[end - 2] as u32) as u64;
        let b = (self.hist[end - 1] as u32) as u64;
        let c = (self.hist[end] as u32) as u64;
        mix(a.wrapping_mul(0x9E3779B97F4A7C15u64) ^ mix(b.wrapping_add(0x632BE59BD9B4E019u64)) ^ (c << 1)) | 1
    }

    fn find_slot(&mut self, key: u64, insert: bool) -> Option<usize> {
        let mut i = (key & self.mask as u64) as usize;
        for _ in 0..=self.mask {
            let s = &mut self.table[i];
            if s.key == key {
                return Some(i);
            }
            if s.key == 0 {
                if !insert {
                    return None;
                }
                s.key = key;
                return Some(i);
            }
            i = (i + 1) & self.mask;
        }
        None
    }

    pub fn append(&mut self, tokens: &[i32]) {
        for &tok in tokens {
            self.hist.push(tok);
            let end = self.hist.len() - 1;
            if end < 2 {
                continue;
            }
            if let Some(i) = self.find_slot(self.key_at(end), true) {
                let s = &mut self.table[i];
                for w in (1..WAYS).rev() {
                    s.pos[w] = s.pos[w - 1];
                }
                s.pos[0] = end as u32;
                if (s.n as usize) < WAYS {
                    s.n += 1;
                }
            }
        }
    }

    pub fn propose(&mut self, max_k: usize) -> Vec<i32> {
        self.last_match = 0;
        let n = self.hist.len();
        if n < 4 || max_k == 0 {
            return Vec::new();
        }
        let cur = n - 1;
        let si = self.find_slot(self.key_at(cur), false);
        if si.is_none() {
            return Vec::new();
        }
        let si = si.unwrap();
        let n_slots = self.table[si].n;
        let mut best_end = 0usize;
        let mut best_len = 0usize;
        for w in 0..n_slots as usize {
            let p = self.table[si].pos[w] as usize;
            if p >= cur {
                continue; // the current suffix itself
            }
            let mut len = 0usize;
            while len < self.max_match && len <= p && self.hist[p - len] == self.hist[cur - len] {
                len += 1;
            }
            if len > best_len {
                best_len = len;
                best_end = p;
            }
        }
        if best_len < self.min_match {
            return Vec::new();
        }
        self.last_match = best_len;
        let mut out = Vec::with_capacity(max_k);
        for q in best_end + 1..=cur {
            if out.len() >= max_k {
                break;
            }
            out.push(self.hist[q]);
        }
        out
    }

    /// --lookup-chain equivalent: as propose(), for a history followed by `extra`.
    /// The history itself is unchanged; the extra tokens are only part of the suffix being matched.
    pub fn propose_after(&mut self, extra: &[i32], max_k: usize) -> Vec<i32> {
        if extra.is_empty() {
            return self.propose(max_k);
        }
        let n0 = self.hist.len();
        self.hist.extend(extra.iter().copied());
        let k = self.propose(max_k);
        self.hist.truncate(n0);
        k
    }

    pub fn history(&self) -> &[i32] {
        &self.hist
    }

    pub fn size(&self) -> usize {
        self.hist.len()
    }

    pub fn last_match(&self) -> usize {
        self.last_match
    }
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new(3, 32, 1 << 19)
    }
}
