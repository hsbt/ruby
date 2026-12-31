//! Where in a string a match can be.
//!
//! The first search with a pattern finds out the bytes that a match starts
//! with, and the rarest ones that it has further on. The searches then look for
//! those, a block at a time in loops that LLVM turns into vector instructions,
//! and try to match only where they are.

use crate::ast::{ANCHOR_BEGIN_BUF, ANCHOR_BEGIN_POSITION, ANCHOR_END_BUF};
use crate::bytecode::*;
use crate::compile::Regex;
use crate::set::Set;
use crate::plan::{Class, First, KEEP, LEADS, NO_ANCHOR, NO_MAX, NO_WIDE, Op, Plan, Planner, TRAILS, WORDS, wide_fold_heads};

const SMALL: usize = 8;
const BLOCK: usize = 16;
const LARGE: usize = 64;
/// The ranges of a set, and those if there are many sets. LLVM does worse with
/// loops over an even number.
const RANGES: usize = 7;
const FEW: usize = 3;
/// Another range is worth it for bytes that are more common than this.
const RARE: u32 = 20;
/// The groups of a `Look`. More are joined.
const GROUPS: usize = 16;
/// The groups after they are.
const JOINED: usize = 6;
/// How far into a string of the pattern the rare bytes can be.
const WINDOW: usize = 64;
/// How many bytes to look at one by one where most can start a match.
const NEAR: usize = 12;
/// The longest text that is looked at byte by byte, for more than one range.
const BRIEF: usize = 48;
/// How many of the last bytes to look at.
const ENDS: usize = 4;
/// How many `Part`s are kept apart.
const PARTS: usize = 4;
/// A distance without a bound.
const FAR: usize = u32::MAX as usize;

/// How common each byte is in text, roughly, in ten thousandths.
const SHARES: [u16; 256] = {
    let mut shares = [0; 256];
    let mut c = 0;
    while c < 256 {
        shares[c] = match c as u8 {
            b' ' => 1500,
            b'e' => 800,
            b't' | b'a' | b'o' | b'i' | b'n' | b's' | b'r' => 500,
            b'l' | b'd' | b'c' | b'u' | b'm' | b'p' | b'f' | b'g' | b'h' => 250,
            b'\n' => 300,
            b'a'..=b'z' => 80,
            b'0'..=b'9' | b'_' | b'.' | b',' | b'"' | b'\'' | b'-' | b'/' | b':' | b'=' | b'(' | b')' => 100,
            b'A'..=b'Z' => 50,
            0xe3..=0xe9 => 300,
            0x80..=0xbf => 100,
            0xc0.. => 40,
            0x21..=0x7e => 40,
            _ => 5,
        };
        c += 1;
    }
    shares
};

/// How common the bytes before each one are together.
const SUMS: [u32; 257] = {
    let mut sums = [0; 257];
    let mut c = 0;
    while c < 256 {
        sums[c + 1] = sums[c] + SHARES[c] as u32;
        c += 1;
    }
    sums
};

/// How common the ASCII characters are together.
const ASCII: u32 = SUMS[128];

fn shares(set: Set) -> u32 {
    set.ranges().map(|(low, high)| SUMS[usize::from(high) + 1] - SUMS[usize::from(low)]).sum()
}

pub(crate) fn share(set: Set) -> f32 {
    (shares(set) as f32 / 10000.0).min(1.0)
}

/// The letters that characters which are not ASCII fold to, alone or before
/// others, and the first two bytes of those characters.
const FOLDS: [(&[u8], u8, u8); 8] = [
    (b"s", 0xc3, 0x9f),
    (b"i", 0xc4, 0xb0),
    (b"s", 0xc5, 0xbf),
    (b"j", 0xc7, 0xb0),
    (b"ahstwy", 0xe1, 0xba),
    (b"k", 0xe2, 0x84),
    (b"fs", 0xef, 0xac),
    (b"s", 0xf0, 0x9d),
];

/// The last letters of what a character that is not ASCII folds to.
const LASTS: &[u8] = b"fiklst";

/// The ASCII letters.
const LETTERS: Set = Set([0, 0x07ff_fffe_07ff_fffe, 0, 0]);

/// Both cases of `c`.
pub(crate) fn cases(c: u8) -> Set {
    Set::of(&[c.to_ascii_lowercase(), c.to_ascii_uppercase()])
}

/// The first and the second bytes of what is not ASCII and folds to `c` and maybe
/// more.
pub(crate) fn fold_heads(c: u8) -> (Set, Set) {
    let mut heads = (Set::default(), Set::default());
    for (letters, first, second) in FOLDS {
        if letters.contains(&c.to_ascii_lowercase()) {
            heads = (heads.0.or(Set::of(&[first])), heads.1.or(Set::of(&[second])));
        }
    }
    heads
}

/// A set of bytes, and maybe some rare ones besides, that is fast to look for.
#[derive(Clone, Copy, Debug)]
struct Half {
    /// It has the bytes that are in the ranges with these bits set.
    mask: u8,
    ranges: u8,
    /// The first bytes of the ranges, and how far from those the last are. The
    /// unused ones are like the first.
    low: [u8; RANGES],
    width: [u8; RANGES],
}

impl Half {
    /// `share` is how often what is in the set matters.
    fn new(set: Set, most: usize, share: f32) -> Half {
        let least = (RARE as f32 / share.max(0.0001)) as u32;
        let plain = Half::cover(set, most, least);
        if plain.0.ranges == 1 {
            return plain.0;
        }
        // With both cases of the letters, and what else differs by that bit.
        let both = Set(set.0.map(|bits| bits | bits << 32 | bits >> 32));
        let (folded, more) = Half::cover(Set(both.0.map(|bits| bits & !0 << 32)), most, least / 2);
        let more = 2 * more + shares(both.less(set));
        let cost = |ranges: u8, more: u32| u32::from(ranges) * least + more;
        if cost(folded.ranges, more) < cost(plain.0.ranges, plain.1) { Half { mask: 0x20, ..folded } } else { plain.0 }
    }

    /// The ranges of `set`, no more than `most`, with the bytes in between that
    /// are not more common than `least`, or the rarest if there are more. Also
    /// how common those are.
    fn cover(set: Set, most: usize, least: u32) -> (Half, u32) {
        let mut all = [(0, 0); 128];
        let mut n = 0;
        for range in set.ranges() {
            all[n] = range;
            n += 1;
        }
        let mut more = 0;
        let gap = |a: (u8, u8), b: (u8, u8)| SUMS[usize::from(b.0)] - SUMS[usize::from(a.1) + 1];
        while let Some((gap, i)) = all[..n].windows(2).enumerate().map(|(i, w)| (gap(w[0], w[1]), i)).min() {
            if n <= most && gap > least {
                break;
            }
            more += gap;
            all[i].1 = all[i + 1].1;
            all.copy_within(i + 2..n, i + 1);
            n -= 1;
        }
        let get = |i: usize| if i < n { all[i] } else { all[0] };
        let half = Half {
            mask: 0,
            ranges: n as u8,
            low: std::array::from_fn(|i| get(i).0),
            width: std::array::from_fn(|i| get(i).1 - get(i).0),
        };
        (half, more)
    }

    #[inline(always)]
    fn has<const R: usize>(&self, c: u8) -> bool {
        (0..R).fold(false, |any, i| any | ((c | self.mask).wrapping_sub(self.low[i]) <= self.width[i]))
    }

    /// All the bits of a byte are set where it is.
    #[inline(always)]
    fn hits<const N: usize, const R: usize>(&self, text: &[u8]) -> [u8; N] {
        let text: &[u8; N] = text.first_chunk().unwrap();
        let mut hits = [0; N];
        if R == 0 {
            for (hit, &c) in hits.iter_mut().zip(text) {
                *hit = if c == self.low[0] { !0 } else { 0 };
            }
        }
        for i in 0..R {
            for (hit, &c) in hits.iter_mut().zip(text) {
                *hit |= if (c | self.mask).wrapping_sub(self.low[i]) <= self.width[i] { !0 } else { 0 };
            }
        }
        hits
    }
}

/// Two bytes, the rarer one first, or one.
#[derive(Clone, Copy, Debug)]
struct Group {
    /// Where the first is, and the second, which is any byte in the same place
    /// if there is one only.
    at: u8,
    with: u8,
    /// The string can end where the last is.
    open: bool,
    first: Half,
    second: Half,
}

impl Group {
    #[inline(always)]
    fn is_at<const R: usize>(&self, sb: &[u8], i: usize) -> bool {
        self.first.has::<R>(sb[i + usize::from(self.at)]) && self.second.has::<R>(sb[i + usize::from(self.with)])
    }
}

/// What to look for: one of the groups.
#[derive(Clone, Debug)]
struct Look {
    groups: Box<[Group]>,
    /// Where the last byte that the groups read is.
    reach: u8,
    /// How far from the end of the string a place is at least.
    near: u8,
    /// The most ranges that a set has, or zero if they all have one byte.
    ranges: u8,
    /// How many of the groups have one range at most in each set. They come
    /// first.
    ones: u8,
    /// Any of the groups has two bytes.
    pair: bool,
    /// So few places have the first bytes that they are worth a look alone.
    rare: bool,
    /// So many places have one that the next is likely in a small block.
    dense: bool,
    /// The groups are all in the same places, and every half is one byte, with
    /// the same mask as those of the other groups.
    columns: bool,
    /// If not zero, the only group is the first and the last of so many bytes
    /// in a row that are all in its first set.
    run: u8,
    /// The string that starts there.
    text: Option<Text>,
    third: Option<Box<Third>>,
}

/// One more place where each of the groups of a `Look` with `columns` has a byte.
#[derive(Clone, Debug)]
struct Third {
    at: u8,
    mask: u8,
    bytes: Box<[u8]>,
}

/// A string of the program, in either case if `fold` is set.
#[derive(Clone, Copy, Debug)]
struct Text {
    at: u32,
    len: u16,
    fold: bool,
}

/// All the bits of a byte are set where a group is. `R` is the most ranges that
/// the groups have, though the first `ones` have one. It is only about the first
/// bytes unless `PAIR` is set.
#[inline(always)]
fn hits<const N: usize, const R: usize, const PAIR: bool>(groups: &[Group], ones: usize, sb: &[u8]) -> [u8; N] {
    let (mut all, mut groups) = ([0; N], groups);
    if R > 1 && ones > 0 {
        let (few, more) = groups.split_at(ones);
        (all, groups) = (hits::<N, 1, PAIR>(few, 0, sb), more);
    }
    for group in groups {
        let mut hits = group.first.hits::<N, R>(&sb[usize::from(group.at)..]);
        if PAIR {
            let second = group.second.hits::<N, R>(&sb[usize::from(group.with)..]);
            hits.iter_mut().zip(second).for_each(|(a, b)| *a &= b);
        }
        all.iter_mut().zip(hits).for_each(|(a, b)| *a |= b);
    }
    all
}

/// The same for the groups of a `Look` with `columns`, in half the time.
#[inline(always)]
fn hits_in_columns<const N: usize>(groups: &[Group], third: Option<&Third>, sb: &[u8]) -> [u8; N] {
    let mut all = [0; N];
    let Some(one) = groups.first() else { return all };
    let column = |at: u8, mask: u8| sb[usize::from(at)..].first_chunk::<N>().unwrap().map(|c| c | mask);
    let (a, b) = (column(one.at, one.first.mask), column(one.with, one.second.mask));
    if let Some(third) = third {
        let c = column(third.at, third.mask);
        for (group, &third) in groups.iter().zip(&third.bytes) {
            let (first, second) = (group.first.low[0], group.second.low[0]);
            for (((all, a), b), c) in all.iter_mut().zip(a).zip(b).zip(c) {
                *all |= if (a == first) & (b == second) & (c == third) { !0 } else { 0 };
            }
        }
        return all;
    }
    for group in groups {
        let (first, second) = (group.first.low[0], group.second.low[0]);
        for ((all, a), b) in all.iter_mut().zip(a).zip(b) {
            *all |= if (a == first) & (b == second) { !0 } else { 0 };
        }
    }
    all
}

/// Whether there are any. LLVM does worse with an integer that is not as large.
#[inline(always)]
fn any<const N: usize>(hits: [u8; N]) -> bool {
    hits.chunks_exact(16).fold(0, |any, hits| any | u128::from_ne_bytes(hits.try_into().unwrap())) != 0
}

/// One bit for each of `hits`. LLVM makes pairwise additions of the first form.
#[inline(always)]
pub(crate) fn bits<const N: usize>(hits: [u8; N]) -> u64 {
    if N == LARGE {
        let a: [u8; 64] = std::array::from_fn(|i| hits[i] & 1 << (i % 8));
        let b: [u8; 32] = std::array::from_fn(|i| a[2 * i] + a[2 * i + 1]);
        let c: [u8; 16] = std::array::from_fn(|i| b[2 * i] + b[2 * i + 1]);
        u64::from_le_bytes(std::array::from_fn(|i| c[2 * i] + c[2 * i + 1]))
    } else {
        hits.chunks_exact(8).rev().fold(0, |bits, hits| {
            let hits = u64::from_le_bytes(hits.try_into().unwrap()) & 0x8040_2010_0804_0201;
            bits << 8 | hits.wrapping_mul(0x0101_0101_0101_0101) >> 56
        })
    }
}

/// Where `n` bits of `bits` in a row are set from.
#[inline(always)]
fn starts_of_runs(mut bits: u128, n: usize) -> u64 {
    let mut known = 1;
    while 2 * known <= n {
        bits &= bits >> known;
        known *= 2;
    }
    (bits & bits >> (n - known)) as u64
}

#[test]
fn runs_start_where_all_bits_follow() {
    let mut bits = 1u128;
    for _ in 0..200 {
        bits = bits.wrapping_mul(0xda94_2042_e4dd_58b5).rotate_left(29) | bits >> 3;
        for n in 1..=64 {
            let all = (1u128 << n) - 1;
            let expected = (0..64).filter(|i| bits >> i & all == all).fold(0, |mask, i| mask | 1 << i);
            assert_eq!(starts_of_runs(bits, n), expected, "{bits:x} {n}");
        }
    }
}

/// The places from `base` to `until`, those that `mask` has a bit for.
#[derive(Clone, Copy, Default)]
struct Hits {
    base: usize,
    until: usize,
    mask: u64,
}

impl Hits {
    /// The first block of `N` places in `from..end`, which is as long at least,
    /// that has any. `mask` tells those of the block at a place.
    #[inline(always)]
    fn scan<const N: usize>(from: usize, end: usize, mask: impl Fn(usize) -> u64) -> Hits {
        let mut at = from;
        while at < end {
            let base = at.min(end - N);
            let mask = mask(base) & (!0 << (at - base));
            at = base + N;
            if mask != 0 {
                return Hits { base, until: at, mask };
            }
        }
        Hits { until: end, ..Hits::default() }
    }
}

impl Look {
    /// Whether a group is at `i`, where the string may end before the last byte.
    fn near_end(&self, sb: &[u8], i: usize) -> bool {
        self.groups.iter().any(|group| {
            let has = |half: &Half, at: u8, last: bool| match sb.get(i + usize::from(at)) {
                Some(&c) => half.has::<RANGES>(c),
                None => last && group.open,
            };
            has(&group.first, group.at, group.at > group.with) && has(&group.second, group.with, group.at <= group.with)
        })
    }

    #[inline]
    fn is_text(&self, prog: Reader, sb: &[u8], i: usize) -> bool {
        self.text.is_none_or(|Text { at, len, fold }| {
            let text = prog.bytes(at as usize, usize::from(len));
            sb.get(i..i + text.len()).is_some_and(|s| if fold { s.eq_ignore_ascii_case(text) } else { s == text })
        })
    }

    /// The first place from `from` on. `hits` keeps the next ones for the next
    /// call with a later `from`.
    #[inline]
    fn find(&self, prog: Reader, sb: &[u8], mut from: usize, hits: &mut Hits) -> Option<usize> {
        let end = sb.len().saturating_sub(self.reach.into());
        loop {
            if from < hits.until {
                let mask = hits.mask & (!0 << from.saturating_sub(hits.base));
                if mask != 0 {
                    let at = hits.base + mask.trailing_zeros() as usize;
                    if self.is_text(prog, sb, at) {
                        return Some(at);
                    }
                    from = at + 1;
                    continue;
                }
                from = hits.until;
            }
            if from >= end {
                break;
            }
            *hits = if end >= BLOCK { self.scan(sb, from, end) } else { self.scan_short(sb, from, end) };
        }
        // The groups that do not reach as far, or go past the end.
        let end = from.max(end)..sb.len().saturating_sub(self.near.into());
        if end.is_empty() { None } else { self.find_near_end(sb, end) }
    }

    #[inline(never)]
    fn find_near_end(&self, sb: &[u8], mut places: std::ops::Range<usize>) -> Option<usize> {
        places.find(|&i| self.near_end(sb, i))
    }

    /// The first places in `from..end`, which is short.
    fn scan_short(&self, sb: &[u8], from: usize, end: usize) -> Hits {
        if self.run > 0 {
            return match self.ranges {
                0 | 1 => self.scan_short_run::<1>(sb, from, end),
                2 | 3 => self.scan_short_run::<FEW>(sb, from, end),
                _ => self.scan_short_run::<RANGES>(sb, from, end),
            };
        }
        match (&*self.groups, self.ranges) {
            ([group], 0 | 1) => {
                let at = (from..end).find(|&i| group.is_at::<1>(sb, i));
                at.map_or(Hits { until: end, ..Hits::default() }, |i| Hits { base: i, until: i + 1, mask: 1 })
            }
            (_, 0 | 1) => self.scan_short_by::<1>(sb, from, end),
            (_, 2 | 3) => self.scan_short_by::<FEW>(sb, from, end),
            _ => self.scan_short_by::<RANGES>(sb, from, end),
        }
    }

    #[inline(never)]
    fn scan_short_by<const R: usize>(&self, sb: &[u8], from: usize, end: usize) -> Hits {
        if end < SMALL {
            let has = |i: usize| self.groups.iter().any(|group| group.is_at::<R>(sb, i));
            return Hits { base: 0, until: end, mask: (from..end).fold(0, |mask, i| mask | u64::from(has(i)) << i) };
        }
        Hits::scan::<SMALL>(from, end, |base| bits(hits::<SMALL, R, true>(&self.groups, self.ones.into(), &sb[base..])))
    }

    fn scan(&self, sb: &[u8], from: usize, end: usize) -> Hits {
        if self.columns {
            return self.scan_columns(sb, from, end);
        }
        if self.run > 0 {
            return match self.ranges {
                0 | 1 => self.scan_run::<1>(sb, from, end),
                2 | 3 => self.scan_run::<FEW>(sb, from, end),
                _ => self.scan_run::<RANGES>(sb, from, end),
            };
        }
        match (self.groups.len(), self.ranges, self.pair, self.rare) {
            (1, 0 | 1, false, _) => self.scan_by::<1, 1, false, false>(sb, from, end),
            (1, 2 | 3, false, _) => self.scan_by::<1, FEW, false, false>(sb, from, end),
            (1, _, false, _) => self.scan_by::<1, RANGES, false, false>(sb, from, end),
            (1, 0, true, true) => self.scan_by::<1, 0, true, true>(sb, from, end),
            (1, 0 | 1, true, false) => self.scan_by::<1, 1, true, false>(sb, from, end),
            (1, 1, true, true) => self.scan_by::<1, 1, true, true>(sb, from, end),
            (1, 2 | 3, true, false) => self.scan_by::<1, FEW, true, false>(sb, from, end),
            (1, 2 | 3, true, true) => self.scan_by::<1, FEW, true, true>(sb, from, end),
            (_, 0 | 1, _, false) => self.scan_by::<0, 1, true, false>(sb, from, end),
            (_, 0 | 1, _, true) => self.scan_by::<0, 1, true, true>(sb, from, end),
            (_, 2 | 3, _, false) => self.scan_by::<0, FEW, true, false>(sb, from, end),
            (_, 2 | 3, _, true) => self.scan_by::<0, FEW, true, true>(sb, from, end),
            _ => self.scan_by::<0, RANGES, true, false>(sb, from, end),
        }
    }

    /// The first block of places in `from..end`, which is `BLOCK` at least,
    /// that has some of the groups. `G` is how many there are, or zero for any.
    #[inline(never)]
    fn scan_by<const G: usize, const R: usize, const PAIR: bool, const RARE: bool>(
        &self, sb: &[u8], from: usize, end: usize,
    ) -> Hits {
        let copy: [Group; G] = std::array::from_fn(|i| self.groups[i]);
        let groups = if G > 0 { &copy } else { &*self.groups };
        let ones = if G > 0 { 0 } else { self.ones.into() };
        if end < LARGE {
            return Hits::scan::<BLOCK>(from, end, |base| bits(hits::<BLOCK, R, PAIR>(groups, ones, &sb[base..])));
        }
        let mut from = from;
        if self.dense && end - from >= BLOCK {
            let mask = bits(hits::<BLOCK, R, PAIR>(groups, ones, &sb[from..]));
            if mask != 0 {
                return Hits { base: from, until: from + BLOCK, mask };
            }
            from += BLOCK;
        }
        Hits::scan::<LARGE>(from, end, |base| {
            let text = &sb[base..];
            if RARE && !any(hits::<LARGE, R, false>(groups, ones, text)) {
                return 0;
            }
            let hits = hits::<LARGE, R, PAIR>(groups, ones, text);
            if any(hits) { bits(hits) } else { 0 }
        })
    }

    #[inline(never)]
    fn scan_short_run<const R: usize>(&self, sb: &[u8], from: usize, end: usize) -> Hits {
        let half = self.groups[0].first;
        let mut all = 0;
        if let Some(last) = sb.len().checked_sub(BLOCK) {
            for base in (0..sb.len()).step_by(BLOCK).map(|base| base.min(last)) {
                all |= u128::from(bits(half.hits::<BLOCK, R>(&sb[base..]))) << base;
            }
        } else {
            all = (from..sb.len()).fold(0, |all, i| all | u128::from(half.has::<R>(sb[i])) << i);
        }
        Hits { base: 0, until: end, mask: starts_of_runs(all, self.run.into()) & (!0 << from) }
    }

    #[inline(never)]
    fn scan_run<const R: usize>(&self, sb: &[u8], from: usize, end: usize) -> Hits {
        if end < LARGE { self.scan_run_by::<BLOCK, R>(sb, from, end) } else { self.scan_run_by::<LARGE, R>(sb, from, end) }
    }

    #[inline(always)]
    fn scan_run_by<const N: usize, const R: usize>(&self, sb: &[u8], from: usize, end: usize) -> Hits {
        let (half, last) = (self.groups[0].first, usize::from(self.run) - 1);
        // The bytes in between are not looked at if there are more than `N`.
        let between = if last > N { (1 << last) - (1 << N) } else { 0 };
        Hits::scan::<N>(from, end, |base| {
            let a = half.hits::<N, R>(&sb[base..]);
            let b = half.hits::<N, R>(&sb[base + last..]);
            if !any::<N>(std::array::from_fn(|i| a[i] & b[i])) {
                return 0;
            }
            starts_of_runs(u128::from(bits(a)) | u128::from(bits(b)) << last | between, last + 1) & (!0 >> (64 - N))
        })
    }

    #[inline(never)]
    fn scan_columns(&self, sb: &[u8], from: usize, end: usize) -> Hits {
        if end < LARGE {
            return Hits::scan::<BLOCK>(from, end, |base| bits(hits::<BLOCK, 1, true>(&self.groups, 0, &sb[base..])));
        }
        let third = self.third.as_deref();
        Hits::scan::<LARGE>(from, end, |base| {
            let hits = hits_in_columns::<LARGE>(&self.groups, third, &sb[base..]);
            if any(hits) { bits(hits) } else { 0 }
        })
    }

    /// How long it takes to look at a byte, where trying a start takes one.
    fn cost(&self) -> f32 {
        let n = self.groups.len() as f32;
        let more = n - f32::from(self.ones);
        match (self.ranges, self.pair, self.rare) {
            _ if self.third.is_some() => 0.0028 + 0.0007 * n,
            _ if self.columns => 0.0017 + 0.0005 * n,
            (0 | 1, false, _) => 0.0004,
            (_, false, _) => 0.0012,
            (0 | 1, true, true) => 0.0005 * n,
            (0 | 1, true, false) => 0.001 * n,
            (2 | 3, true, true) => 0.0005 * n + 0.0008 * more,
            (2 | 3, true, false) => 0.001 * n + 0.0017 * more,
            _ => 0.001 * n + 0.005 * more,
        }
    }

    fn memsize(&self) -> usize {
        size_of_val(&*self.groups) + self.third.as_ref().map_or(0, |third| size_of::<Third>() + third.bytes.len())
    }
}

/// The first four bytes, to look for in what is not worth a block. A way to
/// start has a bit in each byte of the numbers, the first one in the lowest.
#[derive(Clone, Debug)]
struct Brief {
    /// By the low and the high half of a byte.
    low: [u32; 16],
    high: [u32; 16],
    /// Those that the string can end before.
    end: u32,
}

impl Brief {
    /// `before` is set if the first of the bytes is the one before the start.
    fn new(parts: &[Head], before: bool) -> Brief {
        let mut brief = Brief { low: [0; 16], high: [0; 16], end: 0 };
        let mut parts: Vec<&Head> = parts.iter().collect();
        parts.sort_by_key(|part| part.bytes.first().map(|set| set.0));
        let each = (8 / parts.len()).max(1);
        for (n, part) in parts.iter().enumerate() {
            let bucket = if each > 1 { n * each } else { n * 8 / parts.len() };
            let head = usize::from(before);
            let row = |set: Set, high: usize| (set.0[high / 4] >> (high % 4 * 16)) as u16;
            let first = part.bytes.first().copied().unwrap_or(Set::ALL);
            // What is not the same for all the high halves needs more bits.
            let mut rows: Vec<u16> = vec![];
            let split: [usize; 16] = std::array::from_fn(|high| {
                let row = row(first, high);
                let i = rows.iter().position(|&r| r == row).unwrap_or_else(|| {
                    if row != 0 {
                        rows.push(row);
                    }
                    rows.len().saturating_sub(1)
                });
                i % each
            });
            for more in 0..each.min(rows.len().max(1)) {
                for place in 0..4 {
                    let bit = 1 << (8 * place + bucket + more);
                    let set = match place.checked_sub(head) {
                        None => part.before.unwrap_or(Set::ALL),
                        Some(i) => part.bytes.get(i).copied().unwrap_or(Set::ALL),
                    };
                    for high in (0..16).filter(|&high| place != head || split[high] == more) {
                        let row = row(set, high);
                        brief.high[high] |= if row != 0 { bit } else { 0 };
                        (0..16).filter(|low| row >> low & 1 != 0).for_each(|low| brief.low[low] |= bit);
                    }
                    let last = part.bytes.len() - usize::from(part.open && !part.bytes.is_empty());
                    // A character may have fewer bytes than others at `ALL`.
                    if place >= head + last || place > head && set == Set::ALL {
                        brief.end |= bit;
                    }
                }
            }
        }
        brief
    }

    #[inline]
    fn find(&self, sb: &[u8], from: usize) -> Option<usize> {
        let mut state = 0;
        for (i, &c) in sb.iter().enumerate().skip(from) {
            state = (state << 8 | 0xff) & self.low[usize::from(c & 15)] & self.high[usize::from(c >> 4)];
            if state >> 24 != 0 {
                return Some(i - 3);
            }
        }
        (0..3).find_map(|i| {
            state = state << 8 & self.end;
            (state >> 24 != 0).then(|| sb.len() + i - 3)
        })
    }
}

#[derive(Clone, Debug)]
struct Start {
    look: Look,
    /// The first byte is the one before the start.
    before: bool,
    /// Some start only at the beginning of the string.
    begin: bool,
    /// A match can start at the end of the string too.
    end: bool,
    /// How long the string is at least if it is better to look for what the
    /// match needs first.
    every: u32,
    /// The first bytes, if they are so common that the next one is near.
    near: Option<Box<Set>>,
    brief: Option<Box<Brief>>,
}

impl Start {
    /// Whether a match can start at zero though the look does not tell.
    #[inline]
    fn at_zero(&self, sb: &[u8]) -> bool {
        let mut groups = self.look.groups.iter();
        self.begin || self.before && groups.any(|group| {
            let (half, at) = if group.at == 0 { (&group.second, group.with) } else { (&group.first, group.at) };
            match at.checked_sub(1).map(|at| sb.get(usize::from(at))) {
                Some(Some(&c)) => half.has::<RANGES>(c),
                Some(None) => group.open,
                None => true,
            }
        })
    }
}

#[derive(Clone, Debug)]
struct Need {
    look: Look,
    /// How far from the start it is.
    min: u32,
    max: u32,
    /// The bytes that the match can have before it.
    prefix: Set,
}

/// For a match that ends with the string.
#[derive(Clone, Debug)]
struct Tail {
    /// The last bytes, from the end.
    ends: Box<[Set]>,
    parts: Box<[Part]>,
}

/// Some of the ways that a match can start.
#[derive(Clone, Debug)]
struct Part {
    /// It is at the beginning of the string.
    begin: bool,
    /// All the bytes that the match has.
    used: Set,
    /// How many it has at most.
    max: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct Filter {
    start: Option<Start>,
    need: Option<Need>,
    /// The need is so common that it is worth one look, and only when a match
    /// takes long to fail.
    common: bool,
    tail: Option<Box<Tail>>,
}

impl Filter {
    pub(crate) fn memsize(&self) -> usize {
        self.start.as_ref().map_or(0, |start| start.look.memsize())
            + self.start.as_ref().and_then(|start| start.near.as_deref()).map_or(0, size_of_val)
            + self.start.as_ref().and_then(|start| start.brief.as_deref()).map_or(0, size_of_val)
            + self.need.as_ref().map_or(0, |need| need.look.memsize())
            + self.tail.as_deref().map_or(0, |tail| size_of_val(tail) + size_of_val(&*tail.ends) + size_of_val(&*tail.parts))
    }
}

#[inline]
fn trailing(sb: &[u8], s: usize) -> bool {
    sb.get(s).is_some_and(|c| c & 0xc0 == 0x80)
}

/// Goes through the places where a match can start.
pub(crate) struct Finder<'a> {
    filter: &'a Filter,
    prog: Reader<'a>,
    sb: &'a [u8],
    utf8: bool,
    /// What the match needs is known to follow the starts before this.
    known: usize,
    /// What the match needs is there, if that was worth only one look.
    sure: bool,
    /// The next starts.
    hits: Hits,
}

impl<'a> Finder<'a> {
    /// For the places from `s` on.
    #[inline]
    pub(crate) fn new(reg: &'a Regex, filter: &'a Filter, sb: &'a [u8], s: usize) -> Self {
        // Trying the starts takes less than another search if there are few.
        let few = |start: &Start| sb.len() - s < start.every as usize && !(s == 0 && start.at_zero(sb));
        let known = if filter.need.is_some() && !filter.start.as_ref().is_some_and(few) { 0 } else { usize::MAX };
        Finder { filter, prog: Reader { p: &reg.program }, sb, utf8: reg.enc.is_utf8(), known, sure: false, hits: Hits::default() }
    }

    /// Whether it is not known yet that what the match needs is there.
    #[inline]
    pub(crate) fn unsure(&self) -> bool {
        self.known == usize::MAX && self.filter.need.is_some() && !self.sure
    }

    /// From now on makes sure of it. Whether a match can start at `s` or later.
    pub(crate) fn check(&mut self, s: usize) -> bool {
        self.sure = true;
        if self.filter.common {
            return self.possible(s);
        }
        self.known = 0;
        true
    }

    /// Whether what the match needs is after a start at `s`.
    pub(crate) fn possible(&self, s: usize) -> bool {
        self.filter.need.as_ref().is_none_or(|need| self.need(need, s).is_some())
    }

    /// Where the first match can start if it is not before `s`, for a match
    /// that ends with the string. None if there is none.
    pub(crate) fn tail_start(&self, s: usize) -> Option<usize> {
        let Some(tail) = &self.filter.tail else { return Some(s) };
        let text = self.sb.get(s..)?;
        if text.is_empty() && !tail.ends.is_empty() || !text.iter().rev().zip(&tail.ends).all(|(&c, set)| set.has(c)) {
            return None;
        }
        let first = |part: &Part| {
            let low = text.len().saturating_sub(part.max as usize);
            let other = if part.used == Set::ALL { None } else { text[low..].iter().rposition(|&c| !part.used.has(c)) };
            let at = s + other.map_or(low, |i| low + i + 1);
            (!part.begin || at == 0).then_some(at)
        };
        let mut at = if tail.parts.is_empty() { s } else { tail.parts.iter().filter_map(first).min()? };
        while self.utf8 && at > s && trailing(self.sb, at) {
            at += 1;
        }
        Some(at)
    }

    #[inline]
    fn need(&self, need: &Need, s: usize) -> Option<usize> {
        need.look.find(self.prog, self.sb, s + need.min as usize, &mut Hits::default())
    }

    /// The first place from `s` on where a match can start.
    #[inline]
    pub(crate) fn next(&mut self, mut s: usize) -> Option<usize> {
        loop {
            if s >= self.known {
                s = self.look_for_need(s)?;
            }
            let Some(start) = &self.filter.start else { return Some(s) };
            let at = self.next_start(start, s)?;
            if at < self.known {
                return Some(at);
            }
            s = at;
        }
    }

    fn look_for_need(&mut self, s: usize) -> Option<usize> {
        let need = self.filter.need.as_ref()?;
        let mut from = s;
        loop {
            let at = self.need(need, from)?;
            self.known = at - need.min as usize + 1;
            let mut low = if need.max == u32::MAX { s } else { at.saturating_sub(need.max as usize).max(s) };
            while self.utf8 && low > s && trailing(self.sb, low) {
                low -= 1;
            }
            if need.prefix != Set::ALL {
                low = self.sb[low..at].iter().rposition(|&c| !need.prefix.has(c)).map_or(low, |i| low + i + 1);
            }
            if low < self.known {
                return Some(low);
            }
            from = self.known;
        }
    }

    fn next_start(&mut self, start: &Start, mut s: usize) -> Option<usize> {
        loop {
            if s == 0 && start.at_zero(self.sb) {
                return Some(0);
            }
            if let Some(near) = start.near.as_deref().filter(|_| s >= self.hits.until) {
                let text = &self.sb[s.min(self.sb.len())..];
                match text.iter().take(NEAR).position(|&c| near.has(c)) {
                    Some(i) => return Some(s + i),
                    None => s += text.len().min(NEAR),
                }
            }
            s = s.max(start.before.into());
            let before = usize::from(start.before);
            let brief = start.brief.as_deref().filter(|_| self.sb.len() - s.min(self.sb.len()) <= BRIEF && s >= self.hits.until);
            let at = match brief {
                Some(brief) => brief.find(self.sb, s - before),
                None => start.look.find(self.prog, self.sb, s - before, &mut self.hits),
            };
            let at = at.map(|i| i + before);
            match at {
                Some(at) if self.utf8 && trailing(self.sb, at) => s = at + 1,
                None if start.end => return Some(self.sb.len()),
                _ => return at,
            }
        }
    }
}

/// A `Group` before the ranges of its bytes are known.
#[derive(Clone, Copy, PartialEq)]
struct Guess {
    at: usize,
    gap: usize,
    first: Set,
    second: Set,
    open: bool,
    /// Another byte, and where.
    third: Option<(usize, Set)>,
}

impl Guess {
    /// A byte at `at` and the one after it, if that tells anything.
    fn pair(at: usize, first: Set, second: First) -> Guess {
        let all = Set::ALL.less(second.bytes).less(TRAILS) == Set::default();
        Guess { at, gap: usize::from(!all), first, second: second.bytes, open: second.end, third: None }
    }

    /// The two rarest of `bytes`, of which the last can be past the end of the
    /// string if `open` is set. Only the rarest if the others tell little.
    fn rarest(bytes: &[Set], open: bool, single: bool) -> Option<Guess> {
        let bytes = &bytes[..bytes.len().min(WINDOW)];
        let mut shares: Vec<f32> = Vec::with_capacity(bytes.len());
        for (i, &set) in bytes.iter().enumerate() {
            let one = |set: Set| set == set.bytes().next().map_or(set, |c| if set.has(c | 0x20) { cases(c) } else { Set::of(&[c]) });
            shares.push(match i.checked_sub(1) {
                Some(before) if set == bytes[before] => shares[before],
                _ if single && !one(set) => 1.0,
                _ => share(set),
            });
        }
        let rarest = |but: usize| (0..bytes.len()).filter(|&i| i != but).min_by(|&i, &j| shares[i].total_cmp(&shares[j]));
        let a = rarest(usize::MAX)?;
        let Some(b) = rarest(a).filter(|&b| shares[b] < 0.8 || open && a + 1 == bytes.len()) else {
            return Some(Guess { at: a, gap: 0, first: bytes[a], second: Set::ALL, open: false, third: None });
        };
        let (a, b) = (a.min(b), a.max(b));
        Some(Guess { at: a, gap: b - a, first: bytes[a], second: bytes[b], open: open && b + 1 == bytes.len(), third: None })
    }

    /// How common it is. Letters come together, in words, and many lines start
    /// with a space.
    fn share(&self) -> f32 {
        let (first, second) = (share(self.first), share(self.second));
        let letters = [self.first, self.second].iter().all(|set| set.less(LETTERS) == Set::default());
        let third = self.third.map_or(1.0, |(_, set)| (4.0 * share(set)).min(1.0));
        third * match self.gap {
            0 => first,
            1 if self.first == Set::of(b"\n") && self.second.has(b' ') => first * (second + 0.3).min(1.0),
            gap if letters => (first * second * [5.0, 4.5, 3.5, 2.0][gap.min(4) - 1]).min(first).min(second),
            _ => first * second,
        }
    }
}

/// The rarest bytes of a part of the program.
struct Found {
    guesses: Vec<Guess>,
    text: Option<Text>,
    /// How far from the start of the part they are.
    min: usize,
    max: usize,
    /// The bytes before them.
    prefix: Set,
    share: f32,
}

/// The first three bytes of a character that is not ASCII, the last of which is
/// 0x80 if it has two.
fn utf8_bytes(c: u32) -> [u8; 3] {
    let trail = |n: u32| 0x80 | (c >> n & 63) as u8;
    match c {
        0..=0x7ff => [0xc0 | (c >> 6) as u8, trail(0), 0x80],
        0x800..=0xffff => [0xe0 | (c >> 12) as u8, trail(6), trail(0)],
        _ => [0xf0 | (c >> 18) as u8, trail(12), trail(6)],
    }
}

/// One of the ways that a match can start.
struct Head {
    /// The byte before it, if that is known.
    before: Option<Set>,
    bytes: Vec<Set>,
    /// The last of the bytes can be past the end of the string.
    open: bool,
    /// It can be at the end of the string.
    end: bool,
    text: Option<Text>,
}

impl Head {
    fn new(bytes: Vec<Set>) -> Head {
        Head { before: None, bytes, open: false, end: false, text: None }
    }

    /// The places of the guesses are one more than those in the match, as the
    /// byte before it is at zero. `single` leaves out what is not one letter or
    /// byte.
    fn own(&self, single: bool) -> Option<Guess> {
        let at = usize::from(self.before.is_none());
        let bytes: Vec<Set> = self.before.iter().chain(&self.bytes).copied().collect();
        Guess::rarest(&bytes, self.open, single).map(|g| Guess { at: g.at + at, ..g })
    }

    fn near(&self) -> Option<Guess> {
        let second = First { bytes: self.bytes.get(1).copied().unwrap_or(Set::ALL), end: self.open };
        Some(Guess::pair(1, *self.bytes.first()?, second))
    }

    fn line(&self) -> Option<Guess> {
        let second = First { bytes: self.bytes.first().copied().unwrap_or(Set::ALL), end: self.end };
        Some(Guess::pair(0, self.before?, second))
    }
}

fn look(guesses: &[Guess], text: Option<Text>) -> Look {
    let most = if guesses.len() == 1 { RANGES } else { FEW };
    let shares = |g: &Guess| (share(g.first), if g.gap == 0 { 1.0 } else { share(g.second) });
    let same = guesses.iter().all(|g| (g.at, g.gap) == (guesses[0].at, guesses[0].gap));
    let sum = guesses.iter().map(shares).fold((0.0, 0.0), |sum, (a, b)| (sum.0 + a, sum.1 + b));
    let groups = guesses.iter().map(|g| {
        let (a, b) = shares(g);
        let first = Half::new(g.first, most, b);
        let second = Half::new(if g.gap == 0 { Set::ALL } else { g.second }, most, a);
        let (at, with) = (g.at as u8, (g.at + g.gap) as u8);
        if if same { sum.0 <= sum.1 } else { a <= b } {
            Group { at, with, open: g.open, first, second }
        } else {
            Group { at: with, with: at, open: g.open, first: second, second: first }
        }
    });
    let mut groups: Box<[Group]> = groups.collect();
    let single = |half: &Half| half.ranges == 1 && half.width[0] == 0;
    let singles = groups.iter().all(|g| single(&g.first) && single(&g.second));
    let columns = same && singles && groups.len() > 1;
    if columns {
        let mask = |half: fn(&mut Group) -> &mut Half, groups: &mut [Group]| {
            let mask = groups.iter_mut().fold(0, |mask, g| mask | half(g).mask);
            for g in groups {
                let half = half(g);
                (half.mask, half.low) = (mask, half.low.map(|c| c | mask));
            }
        };
        mask(|g| &mut g.first, &mut groups);
        mask(|g| &mut g.second, &mut groups);
    }
    let third = guesses.first().and_then(|g| g.third).filter(|_| columns).and_then(|(at, _)| {
        let bytes: Option<Vec<Set>> = guesses.iter().map(|g| g.third.map(|third| third.1)).collect();
        let halves: Vec<Half> = bytes?.into_iter().map(|set| Half::new(set, FEW, 1.0)).collect();
        let mask = halves.iter().fold(0, |mask, half| mask | half.mask);
        let bytes = halves.iter().map(|half| half.low[0] | mask).collect();
        halves.iter().all(single).then(|| Box::new(Third { at: at as u8, mask, bytes }))
    });
    let one = |g: &Group| g.first.ranges.max(g.second.ranges) == 1;
    if !columns {
        groups.sort_by_key(|g| !one(g));
    }
    let halves = || groups.iter().flat_map(|g| [g.first, g.second]);
    Look {
        reach: groups.iter().map(|g| g.at.max(g.with)).chain(third.as_ref().map(|third| third.at)).max().unwrap_or(0),
        near: groups.iter().map(|g| if g.open { g.at.min(g.with) } else { g.at.max(g.with) }).min().unwrap_or(0),
        ranges: if singles && halves().all(|half| half.mask == 0) { 0 } else { halves().map(|half| half.ranges).max().unwrap_or(0) },
        ones: groups.iter().filter(|g| one(g)).count() as u8,
        pair: groups.iter().any(|g| g.at != g.with),
        rare: guesses.iter().map(shares).map(|(a, b)| if same && sum.0 > sum.1 || !same && a > b { b } else { a }).sum::<f32>() < 0.01,
        dense: guesses.iter().map(Guess::share).sum::<f32>() > 0.02,
        columns,
        run: 0,
        groups,
        text,
        third,
    }
}

fn add(a: usize, b: usize) -> usize {
    a.saturating_add(b).min(FAR)
}

impl Planner<'_> {
    pub(crate) fn filter(reg: &Regex, plan: &Plan) -> Filter {
        let mut planner = Planner::resume(reg, plan);
        let once = reg.anchor & (ANCHOR_BEGIN_BUF | ANCHOR_BEGIN_POSITION) != 0;
        let start = if once { None } else { planner.start() };
        let all = start.as_ref().map_or(1.0, |(_, share)| *share);
        let mut looks = vec![];
        let simple = !planner.ops.iter().any(|op| matches!(op, Op::Call(_))) && planner.pass_looks(&mut looks).is_some();
        let need = if simple { planner.need(&looks) } else { None };
        let tail = if simple && reg.anchor & ANCHOR_END_BUF != 0 { planner.tail() } else { None };
        // Whether to look for that first.
        let first = |need: &Need, share: f32| all > 0.003 && 0.7 * share + need.look.cost() < 0.6 * all;
        let rarely = |need: &Need, share: f32| once || first(need, share) || (share < 0.02 && need.max == u32::MAX);
        let slow = planner.ops.iter().any(|op| match *op {
            Op::Run { next, .. } | Op::Times { next, .. } => next != KEEP,
            Op::Lazy { .. } | Op::Skip { .. } | Op::Again { .. } => true,
            _ => false,
        });
        let need = need.filter(|(need, share)| rarely(need, *share) || slow && *share < 0.3);
        let common = need.as_ref().is_some_and(|(need, share)| !rarely(need, *share));
        let rare = need.as_ref().is_some_and(|(need, share)| first(need, *share));
        Filter {
            start: start.map(|(start, _)| Start { every: if rare { start.every } else { u32::MAX }, ..start }),
            need: need.map(|(need, _)| need),
            common,
            tail: tail.map(Box::new),
        }
    }

    /// The first bytes of the characters of `class` that are not ASCII.
    fn wide_heads(&self, class: &Class, out: &mut Vec<Head>) {
        if !self.utf8 || class.wide == NO_WIDE && class.bytes.and(Set::WIDE) == Set::default() {
            return;
        }
        let Some(ranges) = self.wide_ranges(class) else {
            out.push(Head::new(vec![LEADS, TRAILS]));
            return;
        };
        // The bytes `low..=high`.
        let bits = |low: u8, high: u8| {
            let of = |i: u8| {
                let (from, to) = (low.max(64 * i), high.min(64 * i + 63));
                if from > to { 0 } else { (!0 << (from & 63)) & (!0 >> (63 - (to & 63))) }
            };
            Set([of(0), of(1), of(2), of(3)])
        };
        let n = out.len();
        for (low, high) in ranges {
            let (low, high) = (utf8_bytes(low), utf8_bytes(high));
            for first in low[0]..=high[0] {
                let from = if first == low[0] { low[1] } else { 0x80 };
                let to = if first == high[0] { high[1] } else { 0xbf };
                let third = if first < 0xe0 {
                    Set::ALL
                } else if low[..2] == high[..2] {
                    bits(low[2], high[2])
                } else {
                    TRAILS
                };
                let new = [Set::of(&[first]), bits(from, to), third];
                match out[n..].iter_mut().find(|head| head.bytes[0] == new[0]) {
                    Some(head) => head.bytes.iter_mut().zip(new).for_each(|(a, b)| *a = a.or(b)),
                    None => out.push(Head::new(new.to_vec())),
                }
            }
        }
        if out.len() - n > 4 {
            let all = out.drain(n..).reduce(|mut all, head| {
                all.bytes.iter_mut().zip(head.bytes).for_each(|(a, b)| *a = a.or(b));
                all
            });
            out.extend(all);
        }
    }

    /// The first bytes of the characters of `class` that are not ASCII, unless
    /// it has too many ranges.
    pub(crate) fn wide_leads(&self, class: &Class) -> Option<Set> {
        let x = class.wide as usize;
        if class.wide >= WORDS {
            return None;
        }
        let few = match self.prog.u8(x) {
            OP_CCLASS_MB | OP_CCLASS_MB_NOT => self.prog.u32(x + 5) <= 64,
            OP_CCLASS_MIX | OP_CCLASS_MIX_NOT => self.prog.u32(x + 5 + SIZE_BITSET as usize) <= 64,
            _ => false,
        };
        let ranges = if few { self.wide_ranges(class)? } else { return None };
        Some(ranges.into_iter().fold(Set::default(), |set, (low, high)| {
            (utf8_bytes(low)[0]..=utf8_bytes(high)[0]).fold(set, |set, c| set.or(Set::of(&[c])))
        }))
    }

    /// The characters of `class` that are not ASCII, if it has a table of them.
    fn wide_ranges(&self, class: &Class) -> Option<Vec<(u32, u32)>> {
        if class.wide >= WORDS {
            return None;
        }
        let x = class.wide as usize;
        let (at, not) = match self.prog.u8(x) {
            OP_CCLASS_MB => (x + 1, false),
            OP_CCLASS_MIX => (x + 1 + SIZE_BITSET as usize, false),
            OP_CCLASS_MB_NOT => (x + 1, true),
            OP_CCLASS_MIX_NOT => (x + 1 + SIZE_BITSET as usize, true),
            _ => return None,
        };
        let mut next = 0x80;
        let mut out = vec![];
        for i in 0..self.prog.u32(at + 4) as usize {
            let (low, high) = (self.prog.u32(at + 8 + 8 * i).max(0x80), self.prog.u32(at + 12 + 8 * i).min(0x10ffff));
            if low > high {
                continue;
            }
            if !not {
                out.push((low, high));
            } else if next < low {
                out.push((next, low - 1));
            }
            next = high + 1;
        }
        if not && next <= 0x10ffff {
            out.push((next, 0x10ffff));
        }
        Some(out)
    }

    /// Adds the bytes from the operation at `i` on, as far as they are in the
    /// same places in all matches. Of the first operation, `taken` characters
    /// are there. Returns whether the string can end before the last one.
    fn follow_bytes(&mut self, mut i: usize, mut taken: usize, out: &mut Vec<Set>) -> bool {
        while out.len() < WINDOW {
            let op = self.ops[i];
            i += 1;
            let (class, min, max) = match op {
                Op::Open { .. } | Op::Close { .. } | Op::Keep | Op::Mark(_) | Op::Count(_) | Op::Enter(_) | Op::Leave(_) => continue,
                Op::Byte(c) if taken == 0 => {
                    out.push(Set::of(&[c]));
                    continue;
                }
                Op::Text { len, at } if taken == 0 => {
                    out.extend(self.text(at, len).iter().map(|&c| Set::of(&[c])));
                    continue;
                }
                Op::Fold { len, at, .. } if taken == 0 && self.text(at, len).iter().all(|&c| self.folds_alone(c)) => {
                    out.extend(self.text(at, len).iter().map(|&c| cases(c)));
                    continue;
                }
                Op::One(class) => (class, 1, 1),
                Op::Times { class, min, max, .. } => (class, usize::from(min), usize::from(max)),
                Op::Run { class, min, .. } => (class, usize::from(min), FAR),
                Op::Lazy { class, .. } => (class, 0, FAR),
                _ => {
                    let next = self.first(i - 1);
                    out.push(next.bytes);
                    return next.end;
                }
            };
            let leads = self.leads(class);
            if taken < min {
                let narrow = !self.utf8 || leads.and(LEADS) == Set::default();
                if !narrow {
                    out.push(leads);
                    return false;
                }
                out.extend(std::iter::repeat_n(leads, (min - taken).min(WINDOW)));
                taken = min;
            }
            if taken < max {
                let next = self.first(i);
                out.push(next.bytes.or(leads));
                return next.end;
            }
            taken = 0;
        }
        false
    }

    /// The bytes of the text at `at`.
    fn text(&self, at: u32, len: u16) -> &[u8] {
        self.prog.bytes(at as usize, usize::from(len))
    }

    /// The bytes that can be between `anchor` and one of `next`.
    fn before(&self, anchor: u16, next: Set) -> Option<Set> {
        match *self.ops.get(usize::from(anchor))? {
            Op::BeginLine => Some(Set::of(b"\n")),
            Op::Bound { class, not: false } => {
                let word = self.class(class).bytes;
                if next.less(word) == Set::default() {
                    Some(Set::ALL.less(word))
                } else if next.and(word.or(Set::WIDE)) == Set::default() {
                    Some(word.or(Set::WIDE))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Adds the ways that the operation at `i` can start.
    fn head(&mut self, i: usize, out: &mut Vec<Head>) {
        let op = self.ops[i];
        match op {
            Op::Byte(_) | Op::Text { .. } => {
                let mut bytes = vec![];
                let open = self.follow_bytes(i, 0, &mut bytes);
                let text = if let Op::Text { len, at } = op { Some(Text { at, len, fold: false }) } else { None };
                out.push(Head { open, text, ..Head::new(bytes) });
            }
            Op::Fold { len, at, .. } => {
                let s = self.text(at, len);
                let c = s[0];
                let plain = self.plain(s).first().map_or(0, |part| if part.start == 0 { part.end } else { 0 });
                if plain == s.len() {
                    let mut bytes = s.iter().map(|&c| cases(c)).collect();
                    let open = self.follow_bytes(i + 1, 0, &mut bytes);
                    out.push(Head { open, text: Some(Text { at, len, fold: true }), ..Head::new(bytes) });
                    return;
                }
                if plain > 1 {
                    let bytes = s[..plain].iter().map(|&c| cases(c)).collect();
                    out.push(Head { text: Some(Text { at, len: plain as u16, fold: true }), ..Head::new(bytes) });
                    return;
                }
                if self.utf8 {
                    let folds = FOLDS.iter().filter(|fold| fold.0.contains(&c.to_ascii_lowercase()));
                    out.extend(folds.map(|fold| Head::new(vec![Set::of(&[fold.1]), Set::of(&[fold.2])])));
                } else {
                    out.push(Head::new(vec![Set::WIDE, Set::ALL]));
                }
                let mut bytes = vec![cases(c)];
                let mut open = false;
                if let Some(&c) = s.get(1) {
                    bytes.push(cases(c).or(if self.utf8 { fold_heads(c).0 } else { Set::WIDE }));
                } else {
                    open = self.follow_bytes(i + 1, 0, &mut bytes);
                }
                out.push(Head { open, ..Head::new(bytes) });
            }
            Op::One(class) | Op::Run { class, .. } | Op::Times { class, .. } | Op::Lazy { class, .. } => {
                let class = *self.class(class);
                let bytes = if self.utf8 { class.bytes.less(Set::WIDE) } else { class.bytes };
                if bytes != Set::default() {
                    let mut bytes = vec![bytes];
                    let open = self.follow_bytes(i, 1, &mut bytes);
                    out.push(Head { open, ..Head::new(bytes) });
                }
                self.wide_heads(&class, out);
            }
            Op::WideFold { at, .. } => out.push(Head::new(vec![wide_fold_heads(self.prog.u8(at as usize))])),
            Op::EndLine | Op::LastLine => out.push(Head { open: true, end: true, ..Head::new(vec![Set::of(b"\n")]) }),
            Op::End => out.push(Head { end: true, ..Head::new(vec![]) }),
            _ => {}
        }
    }

    /// How a match starts, and how common that is.
    fn start(&mut self) -> Option<(Start, f32)> {
        let heads = self.heads();
        if heads.open {
            return None;
        }
        let mut parts: Vec<Head> = vec![];
        let (mut begin, mut end) = (false, false);
        for &(i, anchor) in &heads.list {
            let anchor = if heads.mixed { NO_ANCHOR } else { anchor };
            if self.ops.get(usize::from(anchor)) == Some(&Op::Begin) {
                begin = true;
                continue;
            }
            end |= self.ops[usize::from(i)] == Op::EndText;
            let n = parts.len();
            self.head(i.into(), &mut parts);
            for part in &mut parts[n..] {
                part.before = self.before(anchor, part.bytes.first().copied().unwrap_or(Set::ALL));
            }
        }
        if parts.len() > 2 * GROUPS {
            // Only what they start with, once each.
            let mut seen = std::collections::HashSet::new();
            parts.retain_mut(|part| {
                if part.bytes.len() > 4 {
                    part.bytes.truncate(4);
                    part.open = false;
                }
                part.text = None;
                let bytes: Vec<[u64; 4]> = part.before.iter().chain(&part.bytes).map(|set| set.0).collect();
                seen.insert((part.before.is_some(), part.open, part.end, bytes))
            });
        }
        // Each by its own rarest bytes, or by the first ones, or by the one
        // before and the first, or all by the same places.
        let own = |single| parts.iter().map(|part| part.own(single)).collect::<Option<Vec<Guess>>>();
        let near: Option<Vec<Guess>> = parts.iter().map(Head::near).collect();
        let line: Option<Vec<Guess>> = parts.iter().map(Head::line).collect();
        let mut all: Vec<Vec<Guess>> = vec![];
        for (guesses, most) in [(own(false), 0), (own(true), 0), (near.clone(), JOINED), (near, 1), (line, 1)] {
            let guesses = guesses.map(|guesses| join(guesses, most));
            all.extend(guesses.filter(|guesses| !all.contains(guesses)));
        }
        all.extend([false, true].into_iter().filter_map(|three| columns(&parts, three)));
        let text = match &*parts {
            [Head { text: Some(text), .. }] if text.len > 2 => Some(*text),
            _ => None,
        };
        let looks = all.into_iter().filter(|guesses| guesses.len() <= GROUPS).map(|mut guesses| {
            let before = guesses.iter().any(|g| g.at == 0);
            if !before {
                guesses.iter_mut().for_each(|g| (g.at, g.third) = (g.at - 1, g.third.map(|(at, set)| (at - 1, set))));
            }
            let look = look(&guesses, text.filter(|_| !before));
            if look.third.is_none() {
                guesses.iter_mut().for_each(|g| g.third = None);
            }
            let share = guesses.iter().map(Guess::share).sum::<f32>();
            (share + look.cost(), share, before, look)
        });
        let (_, share, before, mut look) = looks.min_by(|a, b| a.0.total_cmp(&b.0))?;
        if let ([part], [group], false) = (&*parts, &*look.groups, before) {
            let first = part.bytes.first().copied().unwrap_or(Set::ALL);
            let sure = part.bytes.len() - usize::from(part.open);
            let n = part.bytes[..sure].iter().take(LARGE).take_while(|&&set| set == first).count();
            // Not if most places have one, or few have even its first byte.
            let share = shares(first.less(Set::WIDE)) as f32 / ASCII as f32;
            let worth = share > 0.02 && share.powi(n as i32) < 0.3;
            if n > 2 && worth && usize::from(group.at.max(group.with)) < n {
                look = self::look(&[Guess { at: 0, gap: n - 1, first, second: first, open: false, third: None }], None);
                look.run = n as u8;
            }
        }
        let first = parts.iter().try_fold(Set::default(), |set, part| Some(set.or(*part.bytes.first()?)));
        let near = first.filter(|&first| look.run == 0 && share > 0.1 && !before && shares(first).min(10000) as f32 <= 12000.0 * share);
        end |= parts.iter().any(|part| part.end && !(before && part.before == Some(Set::of(b"\n"))));
        let few = look.run == 0 || first.is_some_and(|first| self::share(first) < 0.45);
        let brief = (few && (look.groups.len() > 1 || look.ranges > 1)).then(|| Box::new(Brief::new(&parts, before)));
        Some((Start { look, before, begin, end, every: (1.0 / share) as u32, near: near.map(Box::new), brief }, share))
    }

    /// The parts of `s`, a text in either case, that only ASCII characters fold
    /// to.
    fn plain(&self, s: &[u8]) -> Vec<std::ops::Range<usize>> {
        let enc = self.reg.enc;
        // The kelvin sign, the long s and the ligatures fold to some of these,
        // and letters like U+01F0 to others and a mark, which `s` may lack.
        let only = |i: usize| {
            enc.ascii_only()
                || enc.is_utf8()
                    && match s[i].to_ascii_lowercase() {
                        b'k' | b's' | b'f' => false,
                        b'i' | b'l' | b't' if i > 0 && matches!(s[i - 1].to_ascii_lowercase(), b's' | b'f') => false,
                        b'a' | b'h' | b'i' | b'j' | b't' | b'w' | b'y' => i + 1 < s.len(),
                        _ => true,
                    }
        };
        let mut parts: Vec<std::ops::Range<usize>> = vec![];
        for i in (0..s.len()).filter(|&i| only(i)) {
            match parts.last_mut() {
                Some(part) if part.end == i => part.end += 1,
                _ => parts.push(i..i + 1),
            }
        }
        parts
    }

    /// Takes the lookaheads and the lookbehinds out, as if they all matched.
    /// `looks` gets where the lookaheads were and what they start with.
    fn pass_looks(&mut self, looks: &mut Vec<(usize, First)>) -> Option<()> {
        let mut i = 0;
        while i < self.ops.len() {
            let to = match self.ops[i] {
                Op::Behind(n) => self.behind(i + 1, n)?,
                Op::Look | Op::Not(_) | Op::NotBehind { .. } => {
                    if self.ops[i] == Op::Look {
                        looks.push((i, self.first(i + 1)));
                    }
                    let mut depth = 1;
                    let mut end = i + 1;
                    while depth > 0 {
                        match self.ops[end] {
                            Op::Look | Op::Not(_) | Op::NotBehind { .. } => depth += 1,
                            Op::Back | Op::NotEnd => depth -= 1,
                            _ => {}
                        }
                        end += 1;
                    }
                    end
                }
                _ => {
                    i += 1;
                    continue;
                }
            };
            self.ops[i] = Op::Jump(to as u16);
            self.ops[i + 1..to].fill(Op::Fail);
            i = to;
        }
        Some(())
    }

    /// The last bytes of what the operation at `i` takes.
    fn lasts(&self, i: usize) -> Set {
        match self.ops[i] {
            Op::Byte(c) => Set::of(&[c]),
            Op::Text { len, at } => Set::of(&self.text(at, len)[usize::from(len) - 1..]),
            Op::Fold { len, at, .. } => {
                let c = self.text(at, len)[usize::from(len) - 1];
                cases(c).or(match self.utf8 {
                    true if LASTS.contains(&c.to_ascii_lowercase()) => TRAILS,
                    true => Set::default(),
                    false => Set::WIDE,
                })
            }
            Op::WideFold { len, at } => match self.text(at, len)[usize::from(len) - 1] {
                c if c.is_ascii() => cases(c).or(TRAILS),
                _ => TRAILS,
            },
            Op::Ref { .. } => Set::ALL,
            Op::One(class) | Op::Run { class, .. } | Op::Times { class, .. } | Op::Lazy { class, .. } => {
                match self.leads(class) {
                    leads if !self.utf8 => leads,
                    leads if leads.and(LEADS) == Set::default() => leads,
                    leads => leads.less(LEADS).or(TRAILS),
                }
            }
            _ => Set::default(),
        }
    }

    /// The bytes that the operation at `i` takes.
    fn takes(&self, i: usize) -> Set {
        match self.ops[i] {
            Op::Text { len, at } => Set::of(self.text(at, len)),
            Op::Fold { len, at, .. } | Op::WideFold { len, at } => {
                self.text(at, len).iter().filter(|c| c.is_ascii()).fold(Set::WIDE, |set, &c| set.or(cases(c)))
            }
            Op::One(class) | Op::Run { class, .. } | Op::Times { class, .. } | Op::Lazy { class, .. } => {
                let class = self.class(class);
                if class.wide == NO_WIDE { class.bytes } else { class.bytes.or(Set::WIDE) }
            }
            _ => self.lasts(i),
        }
    }

    /// How many bytes the operation at `i` takes at least and at most.
    fn width(&self, i: usize) -> (usize, usize) {
        let most = |class: u8| {
            let class = self.class(class);
            if self.utf8 && (class.wide != NO_WIDE || class.bytes.and(Set::WIDE) != Set::default()) { 4 } else { 1 }
        };
        match self.ops[i] {
            Op::Byte(_) => (1, 1),
            Op::Text { len, .. } => (len.into(), len.into()),
            // No character that is not ASCII takes fewer bytes than it folds to.
            Op::Fold { len, .. } => (len.into(), usize::from(len) * if self.utf8 { 3 } else { 1 }),
            Op::WideFold { len, .. } => (1, 4 * usize::from(len)),
            Op::One(class) => (1, most(class)),
            Op::Run { min, .. } => (min.into(), FAR),
            Op::Times { min, max: NO_MAX, .. } => (min.into(), FAR),
            Op::Times { class, min, max, .. } => (min.into(), usize::from(max) * most(class)),
            Op::Lazy { .. } | Op::Ref { .. } => (0, FAR),
            _ => (0, 0),
        }
    }

    /// How many bytes the operations from `from` on take at least and at most
    /// to get from `pc` to `to`.
    fn distance(&mut self, from: usize, pc: usize, to: usize) -> (usize, usize) {
        let mut least = vec![FAR; to - from + 1];
        let mut most = (from..to).fold(0, |most, i| add(most, self.width(i).1));
        least[pc - from] = 0;
        loop {
            let mut again = false;
            for i in from..to {
                let here = least[i - from];
                let mut op = self.ops[i];
                let jump = matches!(op, Op::Jump(_) | Op::Fail);
                if let Some(&mut next) = op.to() {
                    let next = usize::from(next);
                    if next <= i {
                        most = FAR;
                    }
                    if here < least[next - from] {
                        least[next - from] = here;
                        again |= next <= i;
                    }
                }
                let next = add(here, self.width(i).0);
                if !jump && next < least[i + 1 - from] {
                    least[i + 1 - from] = next;
                }
            }
            if !again {
                return (least[to - from], most);
            }
        }
    }

    /// The rarest bytes that every match has, and how common they are.
    fn need(&mut self, looks: &[(usize, First)]) -> Option<(Need, f32)> {
        let found = self.need_of(0, usize::MAX, looks, 0)?;
        let look = look(&found.guesses, found.text);
        let need = Need { look, min: found.min as u32, max: found.max as u32, prefix: found.prefix };
        (found.min < FAR).then_some((need, found.share))
    }

    /// The same for the operations from `pc` on to `to`. It goes past what is
    /// not in every match, `depth` branches down.
    fn need_of(&mut self, mut pc: usize, to: usize, looks: &[(usize, First)], depth: usize) -> Option<Found> {
        let (mut min, mut max, mut prefix) = (0, 0, Set::default());
        // The byte before, once there is one.
        let mut prev = Set::default();
        let mut best: Option<Found> = None;
        for _ in 0..2 * self.ops.len() {
            if pc >= to {
                break;
            }
            let op = self.ops[pc];
            let mut found = |guess: Guess, text: Option<Text>, min: usize, max: usize, prefix: Set, share: f32| {
                // What is at the start is looked for anyway.
                if best.as_ref().is_none_or(|best| share < best.share) && (max > 0 || depth > 0) {
                    best = Some(Found { guesses: vec![guess], text, min, max, prefix, share });
                }
            };
            let look = looks.iter().find(|look| look.0 == pc).map(|look| look.1);
            let takes = self.takes(pc);
            if look.is_some() || op.takes() || matches!(op, Op::EndLine | Op::LastLine) {
                let next = look.unwrap_or_else(|| self.first(pc));
                if min > 0 {
                    let guess = Guess::pair(0, prev, next);
                    // Every string has an end, but this tells where the match
                    // that ends there starts.
                    if !next.end || share(prev) < 0.5 || !prefix.has(b' ') {
                        found(guess, None, min - 1, if max == FAR { FAR } else { max - 1 }, prefix, guess.share());
                    }
                } else if !next.end {
                    let guess = Guess::pair(0, next.bytes, self.any());
                    found(guess, None, 0, max, prefix, guess.share());
                }
            }
            match op {
                Op::Text { len: len @ 2.., at } => {
                    let bytes: Vec<Set> = self.text(at, len).iter().map(|&c| Set::of(&[c])).collect();
                    if let Some(guess) = Guess::rarest(&bytes, false, false) {
                        found(guess, Some(Text { at, len, fold: false }), min, max, prefix, guess.share() / 4.0);
                    }
                }
                Op::Fold { len, at, .. } => {
                    let s = self.text(at, len);
                    if let Some(part) = self.plain(s).into_iter().max_by_key(|part| part.len()).filter(|part| part.len() > 1) {
                        let bytes: Vec<Set> = s[part.clone()].iter().map(|&c| cases(c)).collect();
                        let text = Text { at: at + part.start as u32, len: part.len() as u16, fold: true };
                        let far = add(max, part.start * if self.utf8 { 3 } else { 1 });
                        if let Some(guess) = Guess::rarest(&bytes, false, false) {
                            let prefix = if part.start > 0 { prefix.or(takes) } else { prefix };
                            found(guess, Some(text), min + part.start, far, prefix, guess.share() / 4.0);
                        }
                    }
                }
                Op::End | Op::Fail => break,
                Op::Jump(next) if depth > 0 && usize::from(next) <= pc => return None,
                Op::Jump(next) => {
                    pc = next.into();
                    continue;
                }
                _ => {}
            }
            // Every match gets to `next`, as no jump in between leaves the
            // operations from `from` on before it.
            let (mut from, mut next) = (pc, pc + 1);
            let mut i = from;
            while i < next {
                let mut op = self.ops[i];
                i += 1;
                if let Some(&mut to) = op.to() {
                    let to = usize::from(to);
                    next = next.max(to);
                    if to < from {
                        (from, i) = (to, to);
                    }
                }
            }
            if matches!(op, Op::Alt { .. }) && depth < 4 {
                let least = best.as_ref().map_or(f32::MAX, |best| best.share);
                if let Some(mut new) = self.need_of_any(pc, next, looks, depth + 1, least) {
                    new.min = add(new.min, min);
                    new.max = add(new.max, max);
                    new.prefix = new.prefix.or(prefix);
                    if new.max > 0 || depth > 0 {
                        best = Some(new);
                    }
                }
            }
            let (shortest, longest) = self.distance(from, pc, next);
            (min, max) = (add(min, shortest), add(max, longest));
            let lasts = self.last_bytes(from, next).0;
            prev = if shortest > 0 { lasts } else { prev.or(lasts) };
            prefix = (from..next).fold(prefix, |set, i| set.or(self.takes(i)));
            pc = next;
        }
        best
    }

    /// What each of the branches from `pc` on to `next` needs, if all do and it
    /// is less common than `least`.
    fn need_of_any(&mut self, mut pc: usize, next: usize, looks: &[(usize, First)], depth: usize, least: f32) -> Option<Found> {
        let mut all: Option<Found> = None;
        loop {
            let (branch, other) = match self.ops[pc] {
                Op::Switch(_) => {
                    pc += 1;
                    continue;
                }
                Op::Alt { to, .. } if usize::from(to) > pc => (pc + 1, Some(usize::from(to))),
                Op::Alt { .. } | Op::Skip { .. } => return None,
                _ => (pc, None),
            };
            let new = self.need_of(branch, next, looks, depth)?;
            let all = match &mut all {
                None => all.insert(new),
                Some(all) => {
                    all.guesses.extend(new.guesses);
                    all.text = None;
                    all.min = all.min.min(new.min);
                    all.max = all.max.max(new.max);
                    all.prefix = all.prefix.or(new.prefix);
                    // More groups take longer to look for.
                    all.share += new.share + 0.0015;
                    all
                }
            };
            if all.guesses.len() > JOINED || all.share >= least {
                return None;
            }
            match other {
                Some(other) if other < next => pc = other,
                Some(_) => return None,
                None => break,
            }
        }
        all
    }

    /// The last byte that the operations from `from` on take before they get to
    /// `to`, and whether they can do so without one.
    fn last_bytes(&self, from: usize, to: usize) -> (Set, bool) {
        // From where `to` can be reached without a byte.
        let mut ends = vec![false; to - from + 1];
        ends[to - from] = true;
        loop {
            let mut more = false;
            for i in (from..to).rev() {
                let ends_at = |i: usize| i.checked_sub(from).is_some_and(|i| ends.get(i) == Some(&true));
                let end = match self.ops[i] {
                    Op::Jump(next) => ends_at(next.into()),
                    Op::Alt { to: next, .. } | Op::Same { to: next, .. } | Op::Again { to: next, .. } => ends_at(i + 1) || ends_at(next.into()),
                    Op::Fail => false,
                    _ => ends_at(i + 1) && self.width(i).0 == 0,
                };
                more |= end && !ends[i - from];
                ends[i - from] |= end;
            }
            if !more {
                break;
            }
        }
        let last = (from..to).filter(|&i| ends[i + 1 - from]).fold(Set::default(), |set, i| set.or(self.lasts(i)));
        (last, ends[0])
    }

    /// How a match ends that ends with the string, and where it can start then.
    fn tail(&mut self) -> Option<Tail> {
        let (ends, parts) = (self.ends(), self.parts());
        (!ends.is_empty() || !parts.is_empty()).then(|| Tail { ends: ends.into(), parts: parts.into() })
    }

    /// Where the operation at `i` can go on.
    fn follows(&self, i: usize) -> impl Iterator<Item = usize> {
        let mut op = self.ops[i];
        let next = !matches!(op, Op::Jump(_) | Op::Fail | Op::End);
        next.then_some(i + 1).into_iter().chain(op.to().map(|&mut to| usize::from(to)))
    }

    /// The last bytes of every match, from the end, as far as they tell
    /// anything.
    fn ends(&self) -> Vec<Set> {
        // Before an operation, and the rest of one: how many bytes of a text are
        // left, or `AGAIN` for one more time.
        const AGAIN: usize = usize::MAX;
        let mut ends = vec![];
        let mut states = vec![(self.ops.len() - 1, 0)];
        while ends.len() < ENDS {
            let (mut bytes, mut before, mut i) = (Set::default(), vec![], 0);
            // Whether anything can be before the byte.
            let mut open = false;
            while let Some(&(pc, left)) = states.get(i) {
                i += 1;
                if left == 0 {
                    if pc == 0 {
                        return ends;
                    }
                    for from in (0..self.ops.len()).filter(|&from| self.follows(from).any(|to| to == pc)) {
                        let op = self.ops[from];
                        let left = match op {
                            Op::Text { len, .. } | Op::Fold { len, .. } => len.into(),
                            _ if op.takes() || matches!(op, Op::Ref { .. }) => AGAIN,
                            _ => 0,
                        };
                        let empty = matches!(op, Op::Run { min: 0, .. } | Op::Times { min: 0, .. } | Op::Lazy { .. });
                        for state in [Some((from, left)), empty.then_some((from, 0))].into_iter().flatten() {
                            if !states.contains(&state) {
                                states.push(state);
                            }
                        }
                    }
                    continue;
                }
                match self.ops[pc] {
                    Op::Text { at, len } => bytes = bytes.or(Set::of(&self.text(at, len)[left - 1..left])),
                    Op::Fold { at, len, .. } => {
                        let c = self.text(at, len)[left - 1];
                        bytes = bytes.or(cases(c));
                        if !self.reg.enc.ascii_only() && (!self.utf8 || LASTS.contains(&c.to_ascii_lowercase())) {
                            bytes = bytes.or(if self.utf8 { TRAILS } else { Set::WIDE });
                            open = true;
                        }
                    }
                    op => {
                        bytes = bytes.or(self.lasts(pc));
                        open |= !matches!(op, Op::Byte(_)) && !self.narrow(op);
                        if matches!(op, Op::Run { .. } | Op::Times { .. } | Op::Lazy { .. }) {
                            before.push((pc, AGAIN));
                        }
                    }
                }
                before.push((pc, if left == AGAIN { 0 } else { left - 1 }));
            }
            if bytes == Set::ALL {
                break;
            }
            ends.push(bytes);
            if open {
                break;
            }
            before.sort_unstable();
            before.dedup();
            states = before;
        }
        while ends.last().is_some_and(|&set| share(set) > 0.7) {
            ends.pop();
        }
        ends
    }

    /// Whether all the characters of the class of `op` take a byte.
    fn narrow(&self, op: Op) -> bool {
        match op {
            Op::One(class) | Op::Run { class, .. } | Op::Times { class, .. } | Op::Lazy { class, .. } => {
                let class = self.class(class);
                self.reg.enc.ascii_only() || self.utf8 && class.wide == NO_WIDE && class.bytes.and(Set::WIDE) == Set::default()
            }
            _ => false,
        }
    }

    /// The ways that a match can start, if that tells where.
    fn parts(&mut self) -> Vec<Part> {
        let heads = self.heads();
        if heads.open {
            return vec![];
        }
        let mut parts: Vec<Part> = vec![];
        for &(i, anchor) in &heads.list {
            let begin = !heads.mixed && self.ops.get(usize::from(anchor)) == Some(&Op::Begin);
            let mut seen = vec![false; self.ops.len()];
            let mut left = vec![usize::from(i)];
            let mut part = Part { begin, used: Set::default(), max: 0 };
            while let Some(i) = left.pop() {
                if std::mem::replace(&mut seen[i], true) {
                    continue;
                }
                part.used = part.used.or(self.takes(i));
                let again = self.follows(i).any(|to| to <= i);
                part.max = add(part.max as usize, if again { FAR } else { self.width(i).1 }) as u32;
                left.extend(self.follows(i));
            }
            // It takes long to look for what is rare.
            let others = shares(Set::ALL.less(part.used).less(Set::WIDE));
            if others * 100 < ASCII {
                part.used = Set::ALL;
            }
            let parts_full = parts.len() >= PARTS;
            let same = |other: &&mut Part| other.begin == begin && (parts_full || (other.used, other.max) == (part.used, part.max));
            match parts.iter_mut().find(same) {
                Some(other) => (other.used, other.max) = (other.used.or(part.used), other.max.max(part.max)),
                None => parts.push(part),
            }
        }
        if parts.iter().any(|part| !part.begin && part.used == Set::ALL && part.max as usize == FAR) { vec![] } else { parts }
    }
}

/// The two places in which `parts` have the rarest bytes, if they are only a few
/// there, or the three.
fn columns(parts: &[Head], three: bool) -> Option<Vec<Guess>> {
    let n = parts.iter().map(|part| part.bytes.len() - usize::from(part.open)).min()?.min(8);
    let few = |i: usize| parts.iter().all(|part| part.bytes[i].bytes().take(3).count() < 3);
    let places: Vec<usize> = (0..n).filter(|&i| few(i)).collect();
    let mut best: Option<(f32, Vec<Guess>)> = None;
    for &i in &places {
        for &j in places.iter().filter(|&&j| j > i) {
            for k in places.iter().filter(|&&k| k > j).map(|&k| Some(k)).chain([None]).filter(|k| k.is_some() == three) {
                let mut guesses: Vec<Guess> = vec![];
                for part in parts {
                    let (first, second) = (part.bytes[i], part.bytes[j]);
                    let third = k.map(|k| (k + 1, part.bytes[k]));
                    if !guesses.iter().any(|g| g.first == first && g.second == second && g.third == third) {
                        guesses.push(Guess { at: i + 1, gap: j - i, first, second, open: false, third });
                    }
                    if guesses.len() > GROUPS {
                        break;
                    }
                }
                if guesses.len() > GROUPS {
                    continue;
                }
                let cost = guesses.iter().map(|g| g.share() + 0.0005).sum();
                if best.as_ref().is_none_or(|best| cost < best.0) {
                    best = Some((cost, guesses));
                }
            }
        }
    }
    best.map(|best| best.1)
}

/// Groups that take in what `guesses` do, no more than `most` unless that is
/// zero.
fn join(mut guesses: Vec<Guess>, most: usize) -> Vec<Guess> {
    let mut out: Vec<Guess> = vec![];
    let join = |a: &Guess, b: &Guess| Guess {
        gap: a.gap.min(b.gap),
        first: a.first.or(b.first),
        second: a.second.or(b.second),
        open: a.open || b.open,
        ..*a
    };
    for g in guesses.drain(..) {
        let same = |h: &Guess| (h.at, h.gap, h.open) == (g.at, g.gap, g.open) && (h.first == g.first || h.second == g.second);
        match out.iter_mut().find(|h| same(h)) {
            Some(h) => *h = join(h, &g),
            None => out.push(g),
        }
        let most = if most == 0 { usize::MAX } else if most == 1 { 1 } else { 4 * most };
        while out.len() > most {
            join_closest(&mut out, join);
        }
    }
    while most > 0 && out.len() > most {
        join_closest(&mut out, join);
    }
    out
}

/// Joins the two that make the least more common.
fn join_closest(guesses: &mut Vec<Guess>, join: impl Fn(&Guess, &Guess) -> Guess) {
    let mut best = (0, 1, f32::MAX);
    for i in 0..guesses.len() {
        for j in i + 1..guesses.len() {
            let (a, b) = (&guesses[i], &guesses[j]);
            let more = join(a, b).share() - a.share() - b.share();
            if more < best.2 {
                best = (i, j, more);
            }
        }
    }
    let b = guesses.remove(best.1);
    guesses[best.0] = join(&guesses[best.0], &b);
}

#[test]
fn folds_to_ascii() {
    for code in 0x80..=0x10ffff {
        let Some(c) = char::from_u32(code) else { continue };
        let mut buf = [0; 4];
        let bytes = c.encode_utf8(&mut buf).as_bytes();
        let mut p = 0;
        let fold = crate::unicode::fold(bytes, &mut p);
        if fold[0].is_ascii() {
            let (first, second) = fold_heads(fold[0]);
            assert!(first.has(bytes[0]) && second.has(bytes[1]), "{c:?}");
            assert!(!fold.is_ascii() || LASTS.contains(fold.last().unwrap()), "{c:?}");
            assert!(!fold.is_ascii() || (fold.len()..=3 * fold.len()).contains(&bytes.len()), "{c:?}");
        }
    }
}
