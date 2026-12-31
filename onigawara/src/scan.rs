//! Searches for bytes, a block at a time in loops that LLVM turns into
//! vector instructions.

use crate::set::Set;

pub(crate) const BLOCK: usize = 16;

/// Where the first byte of `hits` that is not zero is.
#[inline(always)]
fn first(hits: [u8; BLOCK]) -> Option<usize> {
    let hits = u128::from_le_bytes(hits);
    (hits != 0).then(|| hits.trailing_zeros() as usize / 8)
}

/// Up to four ranges of bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Ranges {
    len: u8,
    low: [u8; 4],
    width: [u8; 4],
}

impl Ranges {
    /// The ranges of `set`, or none if it is empty or has more.
    pub(crate) fn of(set: Set) -> Ranges {
        // The first place from `c` on that is in the set, or is not.
        let next = |mut c: usize, present: bool| {
            while c < 256 {
                let word = if present { set.0[c / 64] } else { !set.0[c / 64] } >> (c % 64);
                if word != 0 {
                    return c + word.trailing_zeros() as usize;
                }
                c = (c / 64 + 1) * 64;
            }
            256
        };
        let mut ranges = [(0, 0); 4];
        let mut len = 0;
        let mut at = next(0, true);
        while at < 256 {
            let Some(range) = ranges.get_mut(len) else { return Ranges::default() };
            let end = next(at, false);
            *range = (at as u8, (end - 1) as u8);
            len += 1;
            at = next(end, true);
        }
        Ranges::new(&ranges[..len])
    }

    fn new(ranges: &[(u8, u8)]) -> Ranges {
        // The unused ones are like the first.
        let get = |i: usize| ranges.get(i).or(ranges.first()).copied().unwrap_or_default();
        Ranges {
            len: ranges.len() as u8,
            low: std::array::from_fn(|i| get(i).0),
            width: std::array::from_fn(|i| get(i).1 - get(i).0),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The first byte of `text` in the ranges.
    #[inline]
    pub(crate) fn find(&self, text: &[u8]) -> Option<usize> {
        match self.len {
            0 | 1 if self.width[0] == 0 => find_byte(text, self.low[0]),
            0 | 1 => self.find_by::<1, true>(text),
            2 => self.find_by::<2, true>(text),
            _ => self.find_by::<4, true>(text),
        }
    }

    /// The first byte of `text` that is not in the ranges.
    #[inline]
    pub(crate) fn find_other(&self, text: &[u8]) -> Option<usize> {
        match self.len {
            0 | 1 => self.find_by::<1, false>(text),
            2 => self.find_by::<2, false>(text),
            _ => self.find_by::<4, false>(text),
        }
    }

    /// The first byte of `block` that is in the ranges, or that is not.
    #[inline]
    pub(crate) fn find_near<const IN: bool>(&self, block: &[u8; BLOCK]) -> Option<usize> {
        match self.len {
            0 | 1 => first(self.hits::<1, IN>(block)),
            2 => first(self.hits::<2, IN>(block)),
            _ => first(self.hits::<4, IN>(block)),
        }
    }

    #[inline(always)]
    fn hits<const N: usize, const IN: bool>(&self, block: &[u8; BLOCK]) -> [u8; BLOCK] {
        let mut hits = [0; BLOCK];
        for (hit, &c) in hits.iter_mut().zip(block) {
            for i in 0..N {
                *hit |= u8::from(c.wrapping_sub(self.low[i]) <= self.width[i]);
            }
            *hit ^= u8::from(!IN);
        }
        hits
    }

    /// Which bytes of `block` are in the ranges, or are not.
    #[inline(always)]
    pub(crate) fn block(&self, block: &[u8; BLOCK], inside: bool) -> [u8; BLOCK] {
        self.hits::<4, true>(block).map(|hit| hit ^ u8::from(!inside))
    }

    /// Passes on where each run of the bytes that are in the ranges, or are
    /// not, starts and ends, from `from` on until `emit` returns false.
    #[inline]
    pub(crate) fn runs(&self, inside: bool, text: &[u8], from: usize, emit: impl FnMut(usize, usize) -> bool) {
        match self.len {
            0 | 1 => self.runs_by::<1>(inside, text, from, emit),
            2 => self.runs_by::<2>(inside, text, from, emit),
            _ => self.runs_by::<4>(inside, text, from, emit),
        }
    }

    #[inline(never)]
    fn runs_by<const N: usize>(&self, inside: bool, text: &[u8], from: usize, mut emit: impl FnMut(usize, usize) -> bool) {
        const WIDTH: usize = 64;
        let mut open = None;
        for base in (from..text.len()).step_by(WIDTH) {
            let rest = &text[base..];
            let mut end = [0; WIDTH];
            let (block, all) = match rest.first_chunk() {
                Some(block) => (block, !0),
                None => {
                    end[..rest.len()].copy_from_slice(rest);
                    (&end, !(!0 << rest.len()))
                }
            };
            let hits = block.map(|c| (0..N).fold(0, |hit, i| hit | u8::from(c.wrapping_sub(self.low[i]) <= self.width[i])) ^ u8::from(!inside));
            let mut mask: u64 = crate::filter::bits(hits.map(|hit| hit.wrapping_neg())) & all;
            loop {
                let beg = match open.take() {
                    Some(beg) => beg,
                    None if mask == 0 => break,
                    None => base + mask.trailing_zeros() as usize,
                };
                let first = beg.saturating_sub(base);
                let len = (!(mask >> first)).trailing_zeros() as usize;
                if first + len >= WIDTH {
                    open = Some(beg);
                    break;
                }
                if !emit(beg, base + first + len) {
                    return;
                }
                mask &= !0 << (first + len);
            }
        }
        if let Some(beg) = open {
            emit(beg, text.len());
        }
    }

    #[inline(always)]
    fn has<const N: usize>(&self, c: u8) -> bool {
        (0..N).any(|i| c.wrapping_sub(self.low[i]) <= self.width[i])
    }

    #[inline(never)]
    fn find_by<const N: usize, const IN: bool>(&self, text: &[u8]) -> Option<usize> {
        let hits = |block: &[u8; BLOCK]| first(self.hits::<N, IN>(block));
        let blocks = text.chunks_exact(BLOCK);
        let rest = blocks.remainder();
        for (i, block) in blocks.enumerate() {
            if let Some(at) = hits(block.try_into().unwrap()) {
                return Some(i * BLOCK + at);
            }
        }
        match text.last_chunk() {
            Some(block) if !rest.is_empty() => hits(block).map(|at| text.len() - BLOCK + at),
            _ => rest.iter().position(|&c| self.has::<N>(c) == IN).map(|at| text.len() - rest.len() + at),
        }
    }
}

/// The first `byte` in `text`.
#[inline(never)]
pub(crate) fn find_byte(text: &[u8], byte: u8) -> Option<usize> {
    let hits = |block: &[u8; BLOCK]| first(std::array::from_fn(|i| u8::from(block[i] == byte)));
    let mut at = 0;
    while let Some(block) = text[at..].first_chunk() {
        if let Some(i) = hits(block) {
            return Some(at + i);
        }
        at += BLOCK;
        // Once it is not near, look for a larger block that has one.
        while let Some(large) = text[at..].first_chunk::<{ 4 * BLOCK }>() {
            if large.iter().fold(false, |any, &c| any | (c == byte)) {
                break;
            }
            at += large.len();
        }
    }
    match text.last_chunk() {
        Some(block) if at < text.len() => hits(block).map(|i| text.len() - BLOCK + i),
        _ => text[at..].iter().position(|&c| c == byte).map(|i| at + i),
    }
}

#[test]
fn finds_like_position() {
    let mut set = Set::default();
    for (n, range) in [b'0'..=b'9', b'a'..=b'z', 0xc3..=0xff, b'_'..=b'_', 0..=0].into_iter().enumerate() {
        set = set.or(Set::from_fn(|c| range.contains(&c)));
        let ranges = Ranges::of(set);
        // The fifth is too many.
        assert_eq!(ranges.is_empty(), n == 4);
        for len in (0..100).filter(|_| n < 4) {
            for at in 0..=len {
                let mut text = vec![b'-'; len];
                text.iter_mut().skip(at).step_by(5).for_each(|c| *c = b'7');
                assert_eq!(ranges.find(&text), text.iter().position(|&c| c == b'7'));
                text.iter_mut().for_each(|c| *c = b'-' + b'7' - *c);
                assert_eq!(ranges.find_other(&text), text.iter().position(|&c| c == b'-'));
                text.iter_mut().for_each(|c| *c = b'-' + b'7' - *c);
                assert_eq!(find_byte(&text, b'7'), text.iter().position(|&c| c == b'7'));
            }
        }
    }
    assert!((0..=255).all(|c| Ranges::of(Set::ALL).find(&[c]) == Some(0)));
}

#[test]
fn runs_are_those_of_a_loop() {
    let set = Set::of(b"abcx");
    let mut seed = 1u32;
    for len in (0..300).chain([1000]) {
        let text: Vec<u8> = (0..len).map(|_| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            if len % 3 == 0 { b"ab -"[(seed >> 16) as usize % 4] } else if seed >> 16 & 63 == 0 { b' ' } else { b'x' }
        }).collect();
        for from in [0, 1, 63, 64, 65] {
            for inside in [true, false] {
                let mut found = vec![];
                Ranges::of(set).runs(inside, &text, from, |beg, end| {
                    found.push((beg, end));
                    true
                });
                let mut expected = vec![];
                let mut at = from;
                while at < text.len() {
                    let n = text[at..].iter().take_while(|&&c| set.has(c) == inside).count();
                    if n > 0 {
                        expected.push((at, at + n));
                    }
                    at += n + 1;
                }
                assert_eq!(found, expected, "{len} {from} {inside}");
            }
        }
    }
}
