//! What matches a pattern at one place of a string.
//!
//! The first search with a pattern turns its program into operations that know
//! what comes after them: a loop knows the bytes that what follows it can start
//! with, and so does each branch of an alternation. Most patterns then run
//! without backtracking. A match that takes long starts over and remembers where
//! it failed.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::bytecode::*;
use crate::cache_table::MatchCacheTable;
use crate::compile::Regex;
use crate::error::{ONIGERR_MATCH_STACK_LIMIT_OVER, ONIGERR_MEMORY};
use crate::filter::{Filter, NO_FILTER, cases, fold_heads};
use crate::enc::ONIGENC_MBC_CASE_FOLD_MAXLEN;
use crate::exec::{ONIG_REGION_NOTPOS, Pos, Region, char_op_len, char_step, in_code_range};
use crate::set::{Set, exact_len, target};
use crate::scan::Ranges;
use crate::syntax::*;

/// How much of `Regex::hot` a filter is worth. It takes longer to make than a
/// plan.
const FILTER_HEAT: u32 = 8000;

/// Steps before a match remembers its failures. A program with many alternatives
/// gets some for each.
pub(crate) const MAX_STEPS: usize = 1024;
/// The bytes that a loop reads in a step.
const STRIDE: usize = 8;
/// The same where blocks of bytes are looked at together.
const LONG_STRIDE: usize = 64;

/// The branches of an alternation that make a `Switch` pay.
const BRANCHES: usize = 5;

pub(crate) const NO_WIDE: u32 = u32::MAX;
/// The words of Unicode, or of the encoding.
pub(crate) const WORDS: u32 = u32::MAX - 1;
const ASCII_WORDS: u32 = u32::MAX - 2;
/// Any character, and any but a newline.
const ANYTHING: u32 = u32::MAX - 3;
const INLINE: u32 = u32::MAX - 4;

/// How a match tells characters apart: a byte is one, the string is valid
/// UTF-8, or the encoding knows.
const BYTES: u8 = 0;
const UTF8: u8 = 1;
const OTHER: u8 = 2;
pub(crate) const NO_MAX: u16 = u16::MAX;

/// Characters, or what a match can start with.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Class {
    /// In UTF-8 those from 0x80 on are all here if all the characters that are
    /// not ASCII are. What a match can start with has no trailing bytes.
    pub bytes: Set,
    /// The instruction that tells which of them are, or `WORDS`.
    pub wide: u32,
    /// `bytes`, or the others if `inside` is not set. None if they are too
    /// scattered, or if the class is not in a plan yet.
    ranges: Ranges,
    inside: bool,
    /// The match can start at the end of the string too.
    pub end: bool,
}

/// What a match can start with.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct First {
    pub bytes: Set,
    /// Or at the end of the string.
    pub end: bool,
}

impl PartialEq for Class {
    fn eq(&self, other: &Class) -> bool {
        (self.bytes, self.wide, self.end) == (other.bytes, other.wide, other.end)
    }
}

impl Class {
    fn new(bytes: Set, wide: u32, end: bool) -> Class {
        Class { bytes, wide, ranges: Ranges::default(), inside: false, end }
    }

    fn with_ranges(&self) -> Class {
        let (ranges, inside) = Ranges::either(self.bytes);
        Class { ranges, inside, ..*self }
    }

    /// The first byte of `text` from `at` on that is one of `bytes`.
    pub fn find(&self, text: &[u8], at: usize) -> Option<usize> {
        if self.ranges.is_empty() {
            return text[at..].iter().position(|&c| self.bytes.has(c)).map(|i| at + i);
        }
        Some(self.ranges.find(self.inside, text, at)).filter(|&i| i < text.len())
    }

    /// The last one from `from` on.
    pub fn rfind(&self, text: &[u8], from: usize) -> Option<usize> {
        if self.ranges.is_empty() {
            return text[from..].iter().rposition(|&c| self.bytes.has(c)).map(|i| from + i);
        }
        self.ranges.rfind(self.inside, text, from)
    }

    /// Whether what this is for can start at `s`.
    #[inline]
    pub fn starts(&self, sb: &[u8], s: usize) -> bool {
        sb.get(s).map_or(self.end, |&c| self.bytes.has(c))
    }
}

impl Class {
    #[inline]
    fn stride(&self) -> usize {
        if self.ranges.is_empty() || self.wide != NO_WIDE { STRIDE } else { LONG_STRIDE }
    }
}

/// The classes are numbers, below this.
pub(crate) const KEEP: u8 = u8::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Op {
    End,
    Byte(u8),
    Text { len: u16, at: u32 },
    Fold { one: bool, len: u16, at: u32 },
    /// The same for one with characters that are not ASCII.
    WideFold { len: U24, at: u32 },
    One(u8),
    /// The same for the instruction at this place of the program, if there are too
    /// many classes.
    Single(u32),
    /// X* or, with a `min` of 1, X+. It stops where `next` can start, or does
    /// not go back at all if that is `KEEP`. The byte after that is in `after`
    /// then, if it is not `KEEP`.
    Run { class: u8, min: u8, next: u8, after: u8 },
    Times { class: u8, next: u8, after: u8, min: u16, max: u16 },
    /// X*?, and the bytes that only X can take.
    Lazy { class: u8, next: u8, skip: u8 },
    /// Before the `Alt` of a loop over branches of which one is X: the bytes
    /// that only X can take, and those that `next`, at `to`, can take too.

    Skip { only: u8, shared: u8, next: u8, to: u32 },
    /// The same with a group around the branches, and the last one is left to
    /// them.
    SkipLast { only: u8, shared: u8, next: u8, to: u32 },
    /// Before the first `Alt` of many: goes to the first branch that can match,
    /// past the text that it starts with.
    Switch(u16),
    /// The next operation, or else `to`, and what they can start with.
    Alt { here: u8, there: u8, to: u32 },
    Jump(u32),
    Open { undo: bool, group: u16 },
    Close { undo: bool, group: u16 },
    /// An `Open` before a `Run` that does not go back and its `Close`. It does
    /// what they do, but for a match without a limit it is only the `Open`.
    Group { undo: bool, class: u8, min: u8, group: u16 },
    Atomic,
    Cut,
    Look,
    /// The end of a lookahead, which goes back to where it started.
    Back,
    /// A negative lookahead. The end of what must not match goes on at `to`
    /// only if it is not reached.
    Not(u32),
    NotEnd,
    /// Goes back `n` characters.
    Behind(u32),
    NotBehind { n: U24, to: u32 },
    Fail,
    Begin,
    BeginLine,
    BeginPosition,
    EndText,
    EndLine,
    LastLine,
    Bound { class: u8, not: bool },
    /// \K.
    Keep,
    /// What the group matched.
    Ref { fold: bool, group: u16 },
    /// The first of this many `Ref`s, which follow, that there is a match of.
    Refs(u16),
    /// Whether the group matched, or did not.
    Has { group: u16, not: bool },
    /// Where a loop over what can be empty starts, and its end, which goes to
    /// `to` if it was. With `groups` that is only if its groups did not change,
    /// for which see `is_exact` if that is not `Some(true)`, for a loop that has
    /// a limit.
    Mark { id: u16, groups: bool },
    Same { id: u16, groups: Option<bool>, to: u32 },
    /// Before the first time of a repeat, and after each. An `Alt` and a `Jump`
    /// follow that, of which the first one goes back if it is `lazy`, and the
    /// other if not. So does this if there were fewer times than `Plan::bounds`
    /// has for `of`, and it goes past both if there were as many as the most.
    Count(u16),
    Again { lazy: bool, id: u16, of: u32 },
    /// For recursive groups: a call, its end, and `Open` and `Close` that keep
    /// where the group started for each level.
    Call(u32),
    Return,
    Enter(u16),
    Leave(u16),
    /// What the loops around a call count, or where their last time started, as
    /// the call can be to one of them. They are numbered like in `Planner`.
    Save(u32),
    Load(u32),
    /// Around a call where what a group matched is kept for each level: whether
    /// this is before it.
    Deeper(bool),
    /// Keeps what the group matched for the `RefAt`s with this slot, but if it is
    /// `shared` with other groups, not if one in there was kept since the `Nest`
    /// before it started.
    Store { slot: u16, shared: bool, group: u16 },
    Nest,
    /// What was kept so many levels from this one.
    RefAt { fold: bool, slot: u16, level: i32 },
    /// (?~X): X, which can start with `head`, up to an `AbsentEnd`. `to` is the
    /// `Until` after that, which takes as many characters as it can without X
    /// in them, and stops where `next` can start, as a `Run` does.
    Absent { head: u8, to: u32 },
    AbsentEnd,
    Until { next: u8, after: u8 },
}

/// A number below `1 << 24`, like those of the operations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct U24([u8; 3]);

impl U24 {
    #[inline(always)]
    fn new(n: usize) -> U24 {
        let [a, b, c, ..] = (n as u32).to_le_bytes();
        U24([a, b, c])
    }
}

impl From<U24> for usize {
    #[inline(always)]
    fn from(U24([a, b, c]): U24) -> usize {
        u32::from_le_bytes([a, b, c, 0]) as usize
    }
}

const MAX_OPS: usize = 1 << 24;

/// How deep the calls to groups can be and the operations before the last one
/// if they get a copy each. The recursive ones cannot.
const MAX_CALLS: u32 = 8;
const MAX_COPIES: usize = 4096;
/// The most operations of a program that `execute` does not count one by one.
const SHORT: usize = 1024;
/// The repeats and the loops whose times can be empty that have room on the
/// stack. They are only the ones around each other.
const COUNTS: usize = 4;
const MARKS: usize = 8;
/// The first one of the latter for a `Save`.
const LEVELS: u32 = 1 << 16;
/// How many groups have room on the stack where there is no region.
const GROUPS: usize = 10;

impl Op {
    /// The other operation that this one may go to.
    pub fn to(&mut self) -> Option<&mut u32> {
        match self {
            Op::Jump(to) | Op::Alt { to, .. } | Op::Skip { to, .. } | Op::SkipLast { to, .. } | Op::Not(to) | Op::NotBehind { to, .. }
            | Op::Same { to, .. } | Op::Call(to) | Op::Absent { to, .. } => Some(to),
            _ => None,
        }
    }

    /// The classes that it has, or `KEEP`.
    fn classes(&mut self) -> impl Iterator<Item = &mut u8> {
        let classes = match self {
            Op::One(class) | Op::Bound { class, .. } => [Some(class), None, None],
            Op::Run { class, next, after, .. } | Op::Times { class, next, after, .. } => [Some(class), Some(next), Some(after)],
            Op::Lazy { class, next, skip } => [Some(class), Some(next), Some(skip)],
            Op::Skip { only, shared, next, .. } | Op::SkipLast { only, shared, next, .. } => [Some(only), Some(shared), Some(next)],
            Op::Alt { here, there, .. } => [Some(here), Some(there), None],
            Op::Absent { head, .. } => [Some(head), None, None],
            Op::Until { next, after } => [Some(next), Some(after), None],
            _ => [None, None, None],
        };
        classes.into_iter().flatten()
    }

    fn is_anchor(self) -> bool {
        matches!(
            self,
            Op::Begin | Op::BeginLine | Op::BeginPosition | Op::EndText | Op::EndLine | Op::LastLine | Op::Bound { .. }
        )
    }

    fn is_common(self) -> bool {
        self.is_anchor() || matches!(
            self,
            Op::End | Op::Byte(_) | Op::Text { .. } | Op::One(_) | Op::Run { .. } | Op::Times { .. } | Op::Lazy { .. } | Op::Skip { .. } | Op::SkipLast { .. }
                | Op::Switch(_) | Op::Alt { .. } | Op::Jump(_) | Op::Open { .. } | Op::Close { .. } | Op::Fail
        )
    }

    /// Whether only the match can tell what it takes, if anything.
    pub fn is_open(self) -> bool {
        matches!(self, Op::Ref { .. } | Op::RefAt { .. } | Op::Until { .. })
    }

    /// Whether it takes characters.
    pub fn takes(self) -> bool {
        matches!(
            self,
            Op::Byte(_) | Op::Text { .. } | Op::Fold { .. } | Op::WideFold { .. } | Op::One(_) | Op::Single(_) | Op::Run { .. } | Op::Times { .. } | Op::Lazy { .. }
        )
    }
}

/// The branches of a `Switch`.
#[derive(Clone, Debug)]
struct Table {
    /// The first of `heads` for each ASCII character, or `NO_HEAD`.
    first: [u16; 128],
    heads: Vec<Head>,
}

/// Where a branch of a `Switch` starts.
#[derive(Clone, Copy, Debug)]
struct Head {
    /// The text that it starts with: up to 8 bytes, and which of them count.
    /// The program has all of it. It is empty if the branch is not that simple.
    start: u64,
    mask: u64,
    at: u32,
    /// The operation after the text.
    to: u32,
    /// The `Alt` to go back to if it is there, but the rest does not match, or
    /// `NONE`.
    also: u32,
    len: u16,
    /// Whether to try the next one if the text is not there.
    more: bool,
}

const NONE: u32 = u32::MAX;
/// The same for the first one of them.
const NO_HEAD: u16 = u16::MAX;

/// Up to 8 bytes that `text` starts with.
#[inline]
fn start_of(text: &[u8]) -> u64 {
    match text.first_chunk() {
        Some(&chunk) => u64::from_le_bytes(chunk),
        None => text.iter().rev().fold(0, |start, &c| start << 8 | u64::from(c)),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Plan {
    ops: Box<[Op]>,
    pub classes: Box<[Class]>,
    tables: Box<[Table]>,
    /// The `Run` that starts the program, if any. A match cannot start inside
    /// a run that failed as a whole, as it would have the same places to go
    /// on from.
    lead: u32,
    /// There is a character before that, which the run could take too.
    second: bool,
    /// What else a match can start with where they were.
    between: Set,
    /// The class of what a match starts with, or `KEEP`.
    head: u8,
    /// The only operation if it is that simple, and whether it is in a group.
    pub whole: Option<(Op, bool)>,
    /// It needs to know what the groups matched.
    pub refers: bool,
    /// It has a `Call`.
    recurses: bool,
    /// See `Planner`.
    bounds: Box<[(u32, u32)]>,
    counts: u16,
    marks: u16,
    /// How many groups are kept for each level.
    slots: u32,
    /// `straight` can run it, without a stack.
    pub straight: bool,
    /// It is short, and has none of the operations that few programs have.
    few: bool,
    /// See `begins`.
    first: Flag,
    filter: std::sync::OnceLock<Box<Filter>>,
    memo: std::sync::OnceLock<Option<Box<Memo>>>,
}

/// What a search learns for the next one.
#[derive(Debug, Default)]
struct Flag(AtomicBool);

impl Clone for Flag {
    fn clone(&self) -> Self {
        Flag::default()
    }
}

const _: () = assert!(size_of::<Op>() == 8 && size_of::<Entry>() == 12 && size_of::<Head>() == 32);

pub(crate) enum Outcome {
    Match(usize),
    Mismatch,
    GiveUp,
    /// The search ends with this error.
    Stop(isize),
}

/// Which failures to remember in a match that takes long. From an operation
/// and a place in the string on it always goes the same way, unless what
/// follows depends on the groups. A match can only take as long as it does by
/// getting to the same ones again and again.
/// The operations that go on to each of a plan.
struct Ways {
    /// Where those of each start in `list`.
    starts: Vec<u32>,
    list: Vec<u32>,
    seen: Vec<u32>,
    round: u32,
    found: Vec<u32>,
    /// How many more can be found.
    fuel: usize,
}

impl Ways {
    fn new<I: Iterator<Item = usize>>(n: usize, follows: impl Fn(usize) -> I) -> Self {
        let mut starts = vec![0; n + 1];
        (0..n).flat_map(&follows).for_each(|to| starts[to] += 1);
        let mut sum = 0;
        for start in &mut starts {
            sum += *start;
            *start = sum;
        }
        let mut list = vec![0; sum as usize];
        for i in 0..n {
            for to in follows(i) {
                starts[to] -= 1;
                list[starts[to] as usize] = i as u32;
            }
        }
        Ways { starts, list, seen: vec![0; n], round: 0, found: vec![], fuel: MAX_POINTS }
    }

    /// Those from where `to` can be got to, but not through what is `not`.
    fn reach(&mut self, to: impl Iterator<Item = usize>, not: impl Fn(usize) -> bool) -> Option<&[u32]> {
        self.round += 1;
        self.found.clear();
        for i in to {
            self.seen[i] = self.round;
            self.found.push(i as u32);
        }
        let mut next = 0;
        while let Some(&i) = self.found.get(next) {
            next += 1;
            for &way in &self.list[self.starts[i as usize] as usize..self.starts[i as usize + 1] as usize] {
                if self.seen[way as usize] != self.round && !not(way as usize) {
                    self.seen[way as usize] = self.round;
                    self.found.push(way);
                }
            }
        }
        self.fuel = self.fuel.checked_sub(next)?;
        Some(&self.found)
    }
}

#[derive(Clone, Debug)]
struct Memo {
    points: Box<[Point]>,
    times: Box<[Times]>,
    empties: Box<[Empty]>,
    /// How many numbers the points take.
    len: usize,
    /// There is a `Ref` or a `Has`.
    refers: bool,
}

/// The number of an operation, or zero.
#[derive(Clone, Copy, Debug, Default)]
struct Point {
    number: u32,
    /// The `Again`s that it is in, in `Memo::times`.
    times: (u32, u32),
    /// The `Mark`s that it is in, in `Memo::empties`, and what to add for each
    /// that took nothing in this time yet.
    empties: (u32, u32),
    each: u32,
    /// One of them has `groups`.
    groups: bool,
    /// What to add if it got to the end of the lookaround or the atomic group
    /// that it is in, which is at `end`, or zero if that is not remembered.
    good: u32,
    end: u32,
}

/// What to add to the number of a point for each time of an `Again`, up to
/// `most`.
#[derive(Clone, Copy, Debug)]
struct Times {
    id: u16,
    most: u32,
    each: u32,
}

/// A `Mark` around a point. If it took nothing yet, those in it did not either.
#[derive(Clone, Copy, Debug)]
struct Empty {
    id: u16,
    /// That is not remembered if the match is exact, as the groups that it gets
    /// on with depend on those that it came with.
    groups: bool,
    /// Nor if it is not.
    limited: bool,
}

/// Whether to try all that the groups can be after empty times of a loop, with
/// this many failures so far. To leave it at once finds the same match, and the
/// groups are the same but for rare cases.
fn is_exact(fails: usize, sb: &[u8]) -> bool {
    fails <= (1 << 15) + 64 * sb.len()
}

/// Whether `op` is a loop over a class. It takes a range of places at once: if
/// there is no match from one of them on, there is none from the later ones in
/// the same characters.
fn is_loop(op: Op) -> bool {
    matches!(op, Op::Run { .. } | Op::Times { max: NO_MAX, .. } | Op::Lazy { .. } | Op::Skip { .. } | Op::SkipLast { .. })
}

/// What a match without a limit needs.
pub(crate) struct Long<'a, 't, P = u32> {
    /// The failures, once there are so many that it is worth it.
    pub table: &'a mut Option<MatchCacheTable<'t>>,
    pub fails: &'a mut usize,
    /// The steps since the last call of `advance`, more than `STEPS` at first.
    pub steps: &'a mut usize,
    /// Counts the steps, and tells whether to stop.
    pub advance: &'a mut dyn FnMut(usize) -> Result<(), isize>,
    pub stack: &'a mut Vec<Entry<P>>,
    /// How many entries the stack can have.
    pub most: usize,
    /// The operation to start at, if that is in an absent operator.
    pub from: usize,
    /// How deep the calls around that are, and what they kept for a `RefAt`.
    pub level: usize,
    pub kept: &'a [P],
    /// The nearest end found for what is in the operator.
    pub near: usize,
}

/// How a match keeps a place in the string. 32 bits are enough for all but a
/// very long one.
pub(crate) trait Offset: Copy + PartialEq {
    /// No place, which is what `ONIG_REGION_NOTPOS` becomes.
    const NONE: Self;
    /// The longest string that it is for.
    const MAX: usize;

    fn new(at: usize) -> Self;
    fn at(self) -> usize;
    /// What it was in a region.
    fn pos(self) -> Pos;
}

impl Offset for u32 {
    const NONE: u32 = u32::MAX;
    const MAX: usize = i32::MAX as usize;

    #[inline(always)]
    fn new(at: usize) -> u32 {
        at as u32
    }

    #[inline(always)]
    fn at(self) -> usize {
        self as usize
    }

    #[inline(always)]
    fn pos(self) -> Pos {
        self as i32 as Pos
    }
}

impl Offset for usize {
    const NONE: usize = usize::MAX;
    const MAX: usize = isize::MAX as usize;

    #[inline(always)]
    fn new(at: usize) -> usize {
        at
    }

    #[inline(always)]
    fn at(self) -> usize {
        self
    }

    #[inline(always)]
    fn pos(self) -> Pos {
        self as Pos
    }
}

impl<'a, 't, P: Offset> Long<'a, 't, P> {
    pub fn new(
        table: &'a mut Option<MatchCacheTable<'t>>, fails: &'a mut usize, steps: &'a mut usize,
        advance: &'a mut dyn FnMut(usize) -> Result<(), isize>, stack: &'a mut Vec<Entry<P>>, most: usize,
    ) -> Self {
        Long { table, fails, steps, advance, stack, most, from: 0, level: 0, kept: &[], near: 0 }
    }
}

/// What an operation can push.
const ROOM: usize = 6;

/// Makes room in the stack. To start again with a larger one would not do, as
/// the failures up to then can depend on what was still to try.
#[cold]
fn grow<P: Offset>(stack: &mut Vec<Entry<P>>, most: usize) -> Result<(), isize> {
    let more = (4 * stack.len()).clamp(32, most.max(32)).saturating_sub(stack.len());
    if more < ROOM {
        return Err(ONIGERR_MATCH_STACK_LIMIT_OVER as isize);
    }
    stack.try_reserve_exact(more).map_err(|_| ONIGERR_MEMORY as isize)?;
    stack.resize(stack.len() + more, Entry::Atomic);
    Ok(())
}

/// Where the calls return to and the groups started. Few take no allocation.
struct Frames<P> {
    few: [P; 16],
    len: usize,
    more: Vec<P>,
}

impl<P: Offset> Frames<P> {
    fn new() -> Self {
        Frames { few: [P::NONE; 16], len: 0, more: vec![] }
    }

    #[inline]
    fn push(&mut self, frame: P) {
        match self.few.get_mut(self.len) {
            Some(place) => *place = frame,
            None => self.more.push(frame),
        }
        self.len += 1;
    }

    #[inline]
    fn pop(&mut self) -> Option<P> {
        self.len = self.len.checked_sub(1)?;
        self.few.get(self.len).copied().or_else(|| self.more.pop())
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.len >= self.few.len() && self.more.len() == self.more.capacity()
    }

    /// The same as `grow` for these.
    #[cold]
    fn grow(&mut self, most: usize) -> Result<(), isize> {
        if self.len >= most {
            return Err(ONIGERR_MATCH_STACK_LIMIT_OVER as isize);
        }
        self.more.try_reserve(self.len).map_err(|_| ONIGERR_MEMORY as isize)
    }
}

/// The most points to tell apart.
const MAX_POINTS: usize = 1 << 24;
/// How many steps a match without a limit takes between two calls of `advance`.
pub(crate) const STEPS: usize = 1024;

pub(crate) struct Work {
    /// The least number of steps to give up after.
    pub limit: usize,
    pub steps: usize,
    /// The steps of a search that started at `origin`. They are kept in
    /// proportion to the distance.
    pub spent: usize,
    pub origin: usize,
    /// The failures, and the bytes that were looked at in vain.
    pub fails: usize,
    /// Where the loop that starts the program, if any, stopped.
    pub lead: usize,
    /// Where \G matches.
    pub gpos: Pos,
    /// The region is not clear.
    pub wrote: bool,
    /// It gave up as the stack was too small.
    pub full: bool,
    /// Only the encoding can tell where the characters of the string are.
    pub other: bool,
}

const KEPT: usize = 3;

impl Work {
    #[inline]
    pub fn new(gpos: Pos, limit: usize) -> Self {
        Work { limit, steps: 0, spent: 0, origin: 0, fails: 0, lead: 0, gpos, wrote: false, full: false, other: false }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Entry<P = u32> {
    Atomic,
    Look { s: P },
    Alt { pc: U24, s: P },
    Not { pc: U24, s: P },
    /// The operation at `pc` can stop anywhere in `min..=max`.
    Run { pc: U24, min: P, max: P },
    Start { group: u16, beg: P, end: P },
    End { group: u16, end: P },
    Keep(P),
    Mark { id: u16, at: U24, s: P },
    /// The same where no time of the loop starts.
    Place { id: u16, s: P },
    Count { id: u16, n: u32 },
    /// There was no match from the operation at `pc` on when this is taken.
    Tried { pc: U24, s: P },
    /// The same for the places from `min` to `max` in the loop at `pc`. If that
    /// can go back, a `Run` or a `Stopped` with where it is follows.
    Looped { pc: U24, min: P, max: P },
    Stopped(P),
    /// From these places in the operation at `pc` the match got to the end of
    /// its atomic group, but failed after that when this is taken.
    Passed { pc: U24, min: P, max: P },
    /// From these it did not get there.
    Failed { pc: U24, min: P, max: P },
    /// A frame was added, or taken.
    Pushed,
    Popped(P),
    Deeper(bool),
    Kept { at: u32, old: P },
}

/// What a match can put off.
pub(crate) type Stack<const N: usize> = [Entry; N];

pub(crate) const fn stack<const N: usize>() -> Stack<N> {
    [Entry::Atomic; N]
}

const fn mask(ops: &[u8]) -> u128 {
    let mut m = 0;
    let mut i = 0;
    while i < ops.len() {
        m |= 1 << ops[i];
        i += 1;
    }
    m
}

/// The instructions that `Plan::new` knows, if their operands suit it.
const KNOWN: u128 = mask(&[
    OP_END, OP_EXACT1, OP_EXACT2, OP_EXACT3, OP_EXACT4, OP_EXACT5, OP_EXACTN, OP_EXACTMB2N1, OP_EXACTMB2N2,
    OP_EXACTMB2N3, OP_EXACTMB2N, OP_EXACTMB3N, OP_EXACTMBN, OP_EXACT1_IC, OP_EXACTN_IC, OP_CCLASS, OP_CCLASS_NOT,
    OP_CCLASS_MB, OP_CCLASS_MB_NOT, OP_CCLASS_MIX, OP_CCLASS_MIX_NOT, OP_ANYCHAR, OP_ANYCHAR_ML, OP_ANYCHAR_STAR,
    OP_ANYCHAR_ML_STAR, OP_ANYCHAR_STAR_PEEK_NEXT, OP_ANYCHAR_ML_STAR_PEEK_NEXT, OP_WORD, OP_NOT_WORD, OP_ASCII_WORD,
    OP_NOT_ASCII_WORD, OP_WORD_BOUND, OP_NOT_WORD_BOUND, OP_ASCII_WORD_BOUND, OP_NOT_ASCII_WORD_BOUND, OP_BEGIN_BUF,
    OP_END_BUF, OP_BEGIN_LINE, OP_END_LINE, OP_SEMI_END_BUF, OP_BEGIN_POSITION, OP_MEMORY_START, OP_MEMORY_START_PUSH,
    OP_MEMORY_END, OP_MEMORY_END_PUSH, OP_JUMP, OP_PUSH, OP_PUSH_IF_PEEK_NEXT, OP_PUSH_STOP_BT, OP_POP_STOP_BT,
    OP_REPEAT, OP_REPEAT_INC, OP_REPEAT_INC_SG, OP_PUSH_OR_JUMP_EXACT1, OP_FAIL, OP_PUSH_POS, OP_POP_POS,
    OP_PUSH_POS_NOT, OP_FAIL_POS, OP_LOOK_BEHIND, OP_PUSH_LOOK_BEHIND_NOT, OP_FAIL_LOOK_BEHIND_NOT, OP_KEEP,
    OP_CALL, OP_RETURN, OP_MEMORY_END_REC, OP_MEMORY_END_PUSH_REC, OP_REPEAT_NG, OP_REPEAT_INC_NG, OP_REPEAT_INC_NG_SG, OP_BACKREF1, OP_BACKREF2, OP_BACKREFN, OP_BACKREFN_IC, OP_NULL_CHECK_START, OP_NULL_CHECK_END,
    OP_NULL_CHECK_END_MEMST, OP_NULL_CHECK_END_MEMST_PUSH, OP_BACKREF_MULTI, OP_BACKREF_MULTI_IC, OP_CONDITION,
    OP_BACKREF_WITH_LEVEL, OP_PUSH_ABSENT_POS, OP_ABSENT, OP_ABSENT_END,
]);


/// Whether a program of the instructions in the set `ops` can have a plan.
pub(crate) fn supported(ops: u128, options: u32) -> bool {
    ops & !KNOWN == 0 && !is_find_condition(options) && !is_newline_crlf(options)
}

/// Whether only `enc` can tell where the characters of its strings are.
#[inline]
pub(crate) fn is_other(enc: crate::enc::Enc) -> bool {
    !enc.is_utf8() && !(enc.is_single_byte() && enc.is_ascii_compatible())
}

/// The word characters of `enc`, which has one byte for each.
fn words(enc: crate::enc::Enc) -> Set {
    if enc.ascii_only() { Set::WORD } else { Set::from_fn(|c| enc.is_mbc_word(&[c], 0, 1)) }
}

/// What a string that folds to one with characters that are not ASCII, and `c`
/// as the first byte, can start with.
pub(crate) fn wide_fold_heads(c: u8) -> Set {
    LEADS.or(if c.is_ascii() { cases(c) } else { Set::default() })
}

/// The leading bytes of the characters that are not ASCII.
pub(crate) const LEADS: Set = Set([0, 0, 0, !0]);
pub(crate) const TRAILS: Set = Set([0, 0, !0, 0]);

/// Makes a plan.
pub(crate) struct Planner<'a> {
    pub reg: &'a Regex,
    pub prog: Reader<'a>,
    pub utf8: bool,
    /// Neither that nor an encoding with a byte for each character.
    other: bool,
    pub ops: Vec<Op>,
    classes: Vec<Class>,
    tables: Vec<Table>,
    /// What the characters of each class start with.
    leads: Vec<Set>,
    refers: bool,
    /// Use `Call`.
    pub recurses: bool,
    /// How many `Count`s and how many `Mark`s are around each other.
    counts: usize,
    marks: usize,
    /// The least and the most times of each `Again`. There is no most if it is
    /// `u32::MAX`.
    bounds: Vec<(u32, u32)>,
    /// Whether a loop ends can depend on its groups.
    changes: bool,
    /// There is a `Ref` or a `Has` in its own group.
    inner: bool,
    /// The groups for each slot of a `RefAt`.
    slots: Vec<Vec<i16>>,
    /// The program has to be read again, with `Call`s and for these slots.
    again: bool,
    /// The loop that a walk leaves out.
    own: usize,
    /// And the class of the loops that it leaves out, until something in it
    /// depends on the place.
    same: Option<u8>,
    /// For a match without a region, which has no use for the groups.
    brief: bool,
    walks: Vec<Walk>,
    walk: u32,
    /// The operations that all the walks can pass.
    fuel: u32,
    /// The steps left to find out what a filter looks for.
    pub follow: usize,
    /// What a walk also finds out if it is wanted.
    pub heads: Option<Heads>,
    spare: Spare,
}

/// The vectors that a planner leaves to the next one on its thread, emptied.
#[derive(Default)]
struct Spare {
    ops: [Vec<Op>; 2],
    classes: [Vec<Class>; 2],
    leads: [Vec<Set>; 2],
    walks: Vec<Walk>,
    /// The ways that a walk has yet to go.
    left: Vec<(usize, u32, u32)>,
    heads: Vec<(u32, u32)>,
    /// For `read`: the operation of each instruction, and where the jumps go.
    index: Vec<u32>,
    targets: Vec<usize>,
    places: Vec<Place>,
}

/// They are not kept after longer programs.
const MAX_SPARE: usize = 2048;

thread_local! {
    static SPARE: std::cell::Cell<Option<Spare>> = const { std::cell::Cell::new(None) };
}

/// What the walks know of an operation.
#[derive(Clone, Copy)]
struct Walk {
    /// What an `Alt` can start with, if it is done.
    starts: Option<First>,
    /// The last walk that passed it, and the anchor that it was after.
    last: u32,
    anchor: u32,
}

const NO_WALK: Walk = Walk { starts: None, last: 0, anchor: NO_ANCHOR };

/// What the steps of a planner note for an operation.
#[derive(Clone, Copy, Default)]
struct Place {
    /// How many go on to it other than from the one before it.
    hits: u8,
    /// A jump back goes there.
    head: bool,
    /// It is a branch of an `Alt` before it.
    later: bool,
    used: bool,
    /// How many branches start from the `Alt`.
    branches: u16,
    index: u32,
}

/// The vector `of`, which was used before.
fn emptied<T>(of: &mut Vec<T>) -> Vec<T> {
    let mut of = std::mem::take(of);
    of.clear();
    of
}

/// The same with `n` times `value`.
fn fresh<T: Clone>(of: &mut Vec<T>, n: usize, value: T) -> Vec<T> {
    let mut of = emptied(of);
    of.resize(n, value);
    of
}

/// The operations that tell what comes first.
#[derive(Default)]
pub(crate) struct Heads {
    /// With the anchor that each is right after, or `NO_ANCHOR`.
    pub list: Vec<(u32, u32)>,
    /// Some was after different ones.
    pub mixed: bool,
    /// There is a way on that is not in the list.
    pub open: bool,
}

pub(crate) const NO_ANCHOR: u32 = u32::MAX;

impl<'a> Planner<'a> {
    fn new(reg: &'a Regex, ops: Vec<Op>, classes: Vec<Class>) -> Self {
        let mut planner = Planner {
            reg,
            prog: Reader { p: &reg.program },
            utf8: reg.enc.is_utf8(),
            other: is_other(reg.enc),
            ops,
            classes,
            tables: vec![],
            leads: vec![],
            refers: false,
            recurses: false,
            counts: 0,
            marks: 0,
            bounds: vec![],
            changes: false,
            inner: false,
            slots: vec![],
            again: false,
            own: usize::MAX,
            same: None,
            brief: false,
            walks: vec![],
            walk: 0,
            fuel: 0,
            follow: 0,
            heads: None,
            spare: Spare::default(),
        };
        planner.leads = planner.classes.iter().map(|class| planner.find_leads(class)).collect();
        planner.fuel();
        planner
    }

    pub fn resume(reg: &'a Regex, plan: &Plan) -> Self {
        let split = |&op: &Op| if let Op::Group { undo, group, .. } = op { Op::Open { undo, group } } else { op };
        Planner::new(reg, plan.ops.iter().map(split).collect(), plan.classes.to_vec())
    }

    /// Gets ready to walk through the operations.
    pub(crate) fn fuel(&mut self) {
        let n = self.ops.len();
        self.walks.clear();
        self.walks.resize(n, NO_WALK);
        self.fuel = 64 * n as u32 + 1024;
    }

    pub fn class(&self, i: u8) -> &Class {
        &self.classes[usize::from(i)]
    }

    fn add(&mut self, bytes: Set, wide: u32, end: bool) -> Option<u8> {
        let class = Class::new(bytes, wide, end);
        let i = self.classes.iter().position(|c| *c == class).unwrap_or(self.classes.len());
        if i == self.classes.len() {
            if i >= usize::from(KEEP) - 1 {
                return None;
            }
            self.leads.push(self.find_leads(&class));
            self.classes.push(class);
        }
        Some(i as u8)
    }

    /// The class of what can come next, or a larger one if there are too many.
    fn hint(&mut self, next: First) -> u8 {
        self.add(next.bytes, NO_WIDE, next.end).unwrap_or_else(|| {
            let First { bytes, end } = self.any();
            // There is always room for this one.
            self.classes.truncate(usize::from(KEEP) - 1);
            self.leads.truncate(usize::from(KEEP) - 1);
            self.classes.push(Class::new(bytes, NO_WIDE, end));
            self.leads.push(bytes);
            KEEP - 1
        })
    }

    /// The class of the one-character instruction at `x`, if there is room.
    fn char_class(&mut self, x: usize) -> Option<u8> {
        let (bytes, wide) = self.chars(x)?;
        if self.roomy() {
            return self.add(bytes, wide, false);
        }
        let class = Class::new(bytes, wide, false);
        self.classes.iter().position(|c| *c == class).map(|i| i as u8)
    }

    /// The characters that it takes, as in a `Class`.
    fn chars(&self, x: usize) -> Option<(Set, u32)> {
        let op = self.prog.u8(x);
        let enc = self.reg.enc;
        if self.other {
            return self.other_chars(x);
        }
        let mut bytes = match op {
            OP_WORD if !self.utf8 => words(enc),
            OP_NOT_WORD if !self.utf8 => Set::ALL.less(words(enc)),
            _ => Set::of_char(self.prog, x),
        };
        let mut wide = NO_WIDE;
        if self.utf8 {
            let some = bytes.and(Set::WIDE);
            match op {
                OP_CCLASS_MB | OP_CCLASS_MB_NOT | OP_CCLASS_MIX | OP_CCLASS_MIX_NOT | OP_WORD | OP_NOT_WORD => {
                    bytes = bytes.less(Set::WIDE);
                    wide = self.same_code(bytes, x);
                }
                _ if some == Set::default() || some == Set::WIDE => {}
                _ => return None,
            }
        }
        Some((bytes, wide))
    }

    /// What `wide` is in the class of the instruction at `x`. Many patterns have
    /// the same class more than once.
    fn same_code(&self, bytes: Set, x: usize) -> u32 {
        let code = |x: usize| char_op_len(self.prog, self.prog.u8(x), x + 1).map(|n| self.prog.bytes(x, 1 + n));
        let same = |c: &&Class| c.wide < INLINE && c.bytes == bytes && code(c.wide as usize) == code(x);
        self.classes.iter().find(same).map_or(x as u32, |c| c.wide)
    }

    /// The same where only the encoding can tell what a character is, unless it
    /// is ASCII.
    fn other_chars(&self, x: usize) -> Option<(Set, u32)> {
        let op = self.prog.u8(x);
        let all = Set::of_char(self.prog, x);
        let ascii = self.reg.enc.is_ascii_compatible();
        let bytes = if ascii { all.less(Set::WIDE) } else { Set::default() };
        let wide = match op {
            OP_ANYCHAR => INLINE,
            OP_ANYCHAR_ML => ANYTHING,
            OP_WORD => WORDS,
            OP_ASCII_WORD => if ascii { NO_WIDE } else { ASCII_WORDS },
            OP_EXACT1 => return None,
            OP_CCLASS | OP_CCLASS_NOT if ascii && all == bytes => NO_WIDE,
            _ => self.same_code(bytes, x),
        };
        Some((bytes, wide))
    }

    /// Reads the program from `p` on, up to its end or to where the group that
    /// starts there returns. The calls to a group get a copy of it. `open` has
    /// the groups that are open, as what they matched is not known yet, and
    /// `repeats` and `marks` those around `p`, the first with where their bodies
    /// start. Those side by side share a counter.
    fn read(
        &mut self, mut p: usize, calls: u32, open: &mut Vec<i16>, repeats: &mut Vec<(i16, usize)>, marks: &mut Vec<i16>,
    ) -> Option<()> {
        let prog = self.prog;
        let len = self.reg.code().len();
        let begin = self.ops.len();
        let from = p;
        let mut index = fresh(&mut self.spare.index, len + 1 - from, u32::MAX);
        let mut copies = vec![];
        let mut absents = vec![];
        // Where the jumps go, as offsets in the program.
        let mut targets = emptied(&mut self.spare.targets);
        let mut to = |at: usize| {
            targets.push(at);
            0
        };
        // Where the jump with its operand at `p` goes, before the end `next`.
        let jump = |next: usize, p: usize| target(next, prog.i32(p));
        while p < len {
            index[p - from] = self.ops.len() as u32;
            let op = prog.u8(p);
            let x = p;
            p += 1;
            let new = match op {
                OP_END => Op::End,
                OP_EXACT1 => {
                    p += 1;
                    Op::Byte(prog.u8(p - 1))
                }
                OP_EXACT2..=OP_EXACTMBN => {
                    let (skip, n) = exact_len(prog, op, p);
                    p += skip + n;
                    self.long_text(p - n, n)
                }
                OP_EXACT1_IC | OP_EXACTN_IC => {
                    let one = op == OP_EXACT1_IC;
                    let n = if one { self.reg.enc.enclen(prog.p, p, prog.p.len()) } else { prog.u32(p) as usize };
                    p += if one { n } else { 4 + n };
                    let s = prog.bytes(p - n, n);
                    let wide = self.other && !self.reg.enc.is_ascii_compatible();
                    match *s {
                        [c] if c.is_ascii() && !c.is_ascii_alphabetic() && !wide => Op::Byte(c),
                        [c] if c.is_ascii() && !wide && self.folds_alone(c) && self.roomy() => Op::One(self.add(cases(c), NO_WIDE, false)?),
                        _ if s.is_ascii() && !wide && s.iter().all(|c| !c.is_ascii_alphabetic()) => self.long_text(p - n, n),
                        _ => match u16::try_from(n) {
                            Ok(len) if s.is_ascii() && !wide => Op::Fold { one, len, at: (p - n) as u32 },
                            _ => Op::WideFold { len: U24::new(n), at: (p - n) as u32 },
                        },
                    }
                }
                OP_ANYCHAR_STAR | OP_ANYCHAR_ML_STAR | OP_ANYCHAR_STAR_PEEK_NEXT | OP_ANYCHAR_ML_STAR_PEEK_NEXT => {
                    p += usize::from(matches!(op, OP_ANYCHAR_STAR_PEEK_NEXT | OP_ANYCHAR_ML_STAR_PEEK_NEXT));
                    let line = matches!(op, OP_ANYCHAR_STAR | OP_ANYCHAR_STAR_PEEK_NEXT);
                    let bytes = if line { Set::ALL.less(Set::of(b"\n")) } else { Set::ALL };
                    let class = if self.other {
                        let bytes = if self.reg.enc.is_ascii_compatible() { bytes.less(Set::WIDE) } else { Set::default() };
                        self.add(bytes, if line { INLINE } else { ANYTHING }, false)?
                    } else {
                        self.add(bytes, NO_WIDE, false)?
                    };
                    Op::Run { class, min: 0, next: KEEP, after: KEEP }
                }
                OP_REPEAT | OP_REPEAT_NG => {
                    let id = prog.i16(p);
                    let end = target(p + 6, prog.i32(p + 2));
                    let x = p + 6;
                    let (min, max) = self.bounds_of(id)?;
                    let inc = char_op_len(prog, prog.u8(x), x + 1).map(|n| x + 1 + n);
                    let alone = inc.is_some_and(|inc| {
                        op == OP_REPEAT && inc + SIZE_OP_REPEAT_INC as usize == end && matches!(prog.u8(inc), OP_REPEAT_INC | OP_REPEAT_INC_SG) && prog.i16(inc + 1) == id
                    });
                    let most = if max == u32::MAX { Some(NO_MAX) } else { u16::try_from(max).ok().filter(|&max| max < NO_MAX) };
                    let times = most.zip(u16::try_from(min).ok()).filter(|_| alone);
                    if let Some(((max, min), class)) = times.and_then(|times| Some((times, self.char_class(x)?))) {
                        p = end;
                        Op::Times { class, next: KEEP, after: KEEP, min, max }
                    } else {
                        self.ops.push(Op::Count(u16::try_from(repeats.len()).ok()?));
                        repeats.push((id, x));
                        self.counts = self.counts.max(repeats.len());
                        p = x;
                        if min > 0 {
                            continue;
                        }
                        if op == OP_REPEAT {
                            Op::Alt { here: KEEP, there: KEEP, to: to(end) }
                        } else {
                            self.ops.push(Op::Alt { here: KEEP, there: KEEP, to: to(x) });
                            Op::Jump(to(end))
                        }
                    }
                }
                OP_REPEAT_INC | OP_REPEAT_INC_SG | OP_REPEAT_INC_NG | OP_REPEAT_INC_NG_SG => {
                    let id = prog.i16(p);
                    let (_, body) = repeats.pop().filter(|repeat| repeat.0 == id)?;
                    let bounds = self.bounds_of(id)?;
                    let of = self.bounds.iter().position(|of| *of == bounds).unwrap_or(self.bounds.len());
                    if of == self.bounds.len() {
                        self.bounds.push(bounds);
                    }
                    p += 2;
                    let greedy = matches!(op, OP_REPEAT_INC | OP_REPEAT_INC_SG);
                    let (first, other) = if greedy { (body, p) } else { (p, body) };
                    self.ops.push(Op::Again { lazy: !greedy, id: repeats.len() as u16, of: of as u32 });
                    self.ops.push(Op::Alt { here: KEEP, there: KEEP, to: to(other) });
                    Op::Jump(to(first))
                }
                OP_CALL if self.recurses => {
                    p += 4;
                    let loops = (0..repeats.len() as u32).chain(LEVELS..LEVELS + marks.len() as u32);
                    let levels = !self.slots.is_empty();
                    self.ops.extend(loops.clone().map(Op::Save).chain(levels.then_some(Op::Deeper(true))));
                    self.ops.push(Op::Call(to(usize::try_from(prog.i32(p - 4)).ok()?)));
                    self.ops.extend(levels.then_some(Op::Deeper(false)).into_iter().chain(loops.rev().map(Op::Load)));
                    continue;
                }
                OP_RETURN if self.recurses => Op::Return,
                OP_CALL => {
                    let group = usize::try_from(prog.i32(p)).ok()?;
                    p += 4;
                    // The group itself may follow.
                    let after = p + SIZE_OP_JUMP as usize;
                    if group == after && prog.u8(p) == OP_JUMP {
                        p = jump(after, p + 1);
                    }
                    if calls == MAX_CALLS || self.ops.len() > MAX_COPIES {
                        self.again = true;
                        return None;
                    }
                    let start = self.ops.len();
                    self.read(group, calls + 1, open, repeats, marks)?;
                    copies.push(start..self.ops.len());
                    continue;
                }
                OP_RETURN if calls > 0 => break,
                OP_KEEP if self.brief => continue,
                OP_KEEP => Op::Keep,
                OP_BACKREF1 | OP_BACKREF2 | OP_BACKREFN | OP_BACKREFN_IC => {
                    let group = match op {
                        OP_BACKREF1 => 1,
                        OP_BACKREF2 => 2,
                        _ => {
                            p += 2;
                            prog.i16(p - 2)
                        }
                    };
                    self.refer(group, open)?;
                    Op::Ref { fold: op == OP_BACKREFN_IC, group: group as u16 }
                }
                OP_BACKREF_MULTI | OP_BACKREF_MULTI_IC => {
                    let n = u16::try_from(prog.i32(p)).ok()?;
                    p += 4;
                    self.ops.push(Op::Refs(n));
                    for _ in 0..n {
                        let group = prog.i16(p);
                        p += 2;
                        self.refer(group, open)?;
                        self.ops.push(Op::Ref { fold: op == OP_BACKREF_MULTI_IC, group: group as u16 });
                    }
                    continue;
                }
                OP_BACKREF_WITH_LEVEL => {
                    let n = usize::try_from(prog.i32(p + 8)).ok()?;
                    let (fold, level) = (prog.i32(p) != 0, prog.i32(p + 4));
                    p += 12;
                    let groups: Vec<i16> = (0..n).map(|i| prog.i16(p + 2 * i)).collect();
                    p += 2 * n;
                    groups.iter().try_for_each(|&group| self.refer(group, open))?;
                    let slot = self.slots.iter().position(|slot| *slot == groups).unwrap_or(self.slots.len());
                    if slot == self.slots.len() {
                        self.slots.push(groups);
                        self.again = true;
                    }
                    Op::RefAt { fold, slot: u16::try_from(slot).ok()?, level }
                }
                OP_PUSH_ABSENT_POS => continue,
                OP_ABSENT => {
                    p += 4;
                    absents.push(x);
                    // No instruction is at the place of the `Until`.
                    Op::Absent { head: KEEP, to: to(x + 1) }
                }
                OP_ABSENT_END => {
                    self.ops.push(Op::AbsentEnd);
                    index[absents.pop()? + 1 - from] = self.ops.len() as u32;
                    Op::Until { next: KEEP, after: KEEP }
                }
                OP_CONDITION => {
                    p += 6;
                    let group = prog.i16(p - 6);
                    self.refer(group, open)?;
                    let group = group as u16;
                    // One of two branches that start with that. No instruction
                    // is at the place of the second.
                    self.ops.push(Op::Alt { here: KEEP, there: KEEP, to: to(x + 1) });
                    self.ops.push(Op::Has { group, not: false });
                    self.ops.push(Op::Jump(to(p)));
                    index[x + 1 - from] = self.ops.len() as u32;
                    self.ops.push(Op::Has { group, not: true });
                    Op::Jump(to(jump(p, p - 4)))
                }
                OP_MEMORY_START | OP_MEMORY_START_PUSH | OP_MEMORY_END | OP_MEMORY_END_PUSH | OP_MEMORY_END_REC
                | OP_MEMORY_END_PUSH_REC if self.brief => {
                    p += 2;
                    continue;
                }
                OP_NULL_CHECK_START => {
                    p += 2;
                    let id = u16::try_from(marks.len()).ok()?;
                    marks.push(prog.i16(p - 2));
                    self.marks = self.marks.max(marks.len());
                    Op::Mark { id, groups: false }
                }
                OP_NULL_CHECK_END | OP_NULL_CHECK_END_MEMST | OP_NULL_CHECK_END_MEMST_PUSH => {
                    p += 2;
                    // An empty loop skips what goes on with it.
                    let next = p + 1 + match prog.u8(p) {
                        OP_JUMP | OP_PUSH => 4,
                        OP_REPEAT_INC | OP_REPEAT_INC_SG | OP_REPEAT_INC_NG | OP_REPEAT_INC_NG_SG => 2,
                        // A lookbehind ends where it began.
                        OP_FAIL => 0,
                        _ => return None,
                    };
                    marks.pop().filter(|&mark| mark == prog.i16(p - 2))?;
                    let id = marks.len() as u16;
                    let mark = self.ops.iter().rposition(|op| matches!(op, Op::Mark { id: of, .. } if *of == id))?;
                    // The groups in a lookahead are not in the program for that.
                    let changes = op != OP_NULL_CHECK_END || self.reg.num_mem > 0 && prog.u8(p) != OP_FAIL && self.ops[mark..].contains(&Op::Look);
                    if changes && self.brief && prog.u8(p) != OP_JUMP && self.ops.contains(&Op::Atomic) {
                        return None;
                    }
                    let groups = changes && !self.brief;
                    self.changes |= groups;
                    self.ops[mark] = Op::Mark { id, groups };
                    // An empty time is one of the most that there can be.
                    let limited = !matches!(prog.u8(p), OP_JUMP | OP_PUSH | OP_FAIL) && self.bounds_of(prog.i16(p + 1))?.1 != u32::MAX;
                    Op::Same { id, groups: groups.then_some(limited), to: to(next) }
                }
                OP_MEMORY_START | OP_MEMORY_START_PUSH if self.recurses => {
                    p += 2;
                    let group = prog.i16(p - 2);
                    let shared = self.slots.iter().filter(|groups| groups.len() > 1 && groups.contains(&group)).count();
                    self.ops.extend(std::iter::repeat_n(Op::Nest, shared));
                    Op::Enter(group as u16)
                }
                OP_MEMORY_END | OP_MEMORY_END_PUSH | OP_MEMORY_END_REC | OP_MEMORY_END_PUSH_REC if self.recurses => {
                    p += 2;
                    let group = prog.i16(p - 2);
                    self.ops.push(Op::Leave(group as u16));
                    let slots = (0..).zip(&self.slots).filter(|(_, groups)| groups.contains(&group));
                    self.ops.extend(slots.map(|(slot, groups)| Op::Store { slot, shared: groups.len() > 1, group: group as u16 }));
                    continue;
                }
                OP_MEMORY_START | OP_MEMORY_START_PUSH => {
                    p += 2;
                    open.push(prog.i16(p - 2));
                    Op::Open { undo: op == OP_MEMORY_START_PUSH, group: prog.i16(p - 2) as u16 }
                }
                OP_MEMORY_END | OP_MEMORY_END_PUSH | OP_MEMORY_END_REC | OP_MEMORY_END_PUSH_REC => {
                    p += 2;
                    open.retain(|&group| group != prog.i16(p - 2));
                    Op::Close { undo: op != OP_MEMORY_END, group: prog.i16(p - 2) as u16 }
                }
                OP_JUMP => {
                    p += 4;
                    Op::Jump(to(jump(p, p - 4)))
                }
                OP_PUSH => {
                    p += 4;
                    Op::Alt { here: KEEP, there: KEEP, to: to(jump(p, p - 4)) }
                }
                OP_PUSH_IF_PEEK_NEXT | OP_PUSH_OR_JUMP_EXACT1 => {
                    p += 5;
                    Op::Alt { here: KEEP, there: KEEP, to: to(jump(p, p - 5)) }
                }
                OP_PUSH_STOP_BT => Op::Atomic,
                OP_POP_STOP_BT => Op::Cut,
                OP_PUSH_POS => Op::Look,
                OP_POP_POS => Op::Back,
                OP_PUSH_POS_NOT => {
                    p += 4;
                    Op::Not(to(jump(p, p - 4)))
                }
                OP_FAIL_POS | OP_FAIL_LOOK_BEHIND_NOT => Op::NotEnd,
                OP_LOOK_BEHIND => {
                    p += 4;
                    Op::Behind(u32::try_from(prog.i32(p - 4)).ok()?)
                }
                OP_PUSH_LOOK_BEHIND_NOT => {
                    p += 8;
                    Op::NotBehind { n: U24::new(usize::try_from(prog.i32(p - 4)).ok().filter(|&n| n < MAX_OPS)?), to: to(jump(p, p - 8)) }
                }
                OP_FAIL => Op::Fail,
                OP_BEGIN_BUF => Op::Begin,
                OP_BEGIN_LINE => Op::BeginLine,
                OP_BEGIN_POSITION => Op::BeginPosition,
                OP_END_BUF => Op::EndText,
                OP_END_LINE => Op::EndLine,
                OP_SEMI_END_BUF => Op::LastLine,
                OP_WORD_BOUND | OP_NOT_WORD_BOUND | OP_ASCII_WORD_BOUND | OP_NOT_ASCII_WORD_BOUND => {
                    let ascii = matches!(op, OP_ASCII_WORD_BOUND | OP_NOT_ASCII_WORD_BOUND);
                    let enc = self.reg.enc;
                    let (bytes, wide) = match ascii {
                        _ if self.other && !enc.is_ascii_compatible() => (Set::default(), if ascii { ASCII_WORDS } else { WORDS }),
                        false if self.utf8 || self.other => (Set::WORD, WORDS),
                        false => (words(enc), NO_WIDE),
                        true => (Set::WORD, NO_WIDE),
                    };
                    let class = self.add(bytes, wide, false)?;
                    Op::Bound { class, not: matches!(op, OP_NOT_WORD_BOUND | OP_NOT_ASCII_WORD_BOUND) }
                }
                _ => {
                    p += char_op_len(prog, op, p)?;
                    self.char_class(x).map_or(Op::Single(x as u32), Op::One)
                }
            };
            self.ops.push(new);
        }
        if self.ops.len() >= MAX_OPS {
            return None;
        }
        let mut jumps = targets.iter();
        let mut copies = copies.into_iter().peekable();
        let mut i = begin;
        while i < self.ops.len() {
            if let Some(copy) = copies.next_if(|copy| copy.start == i) {
                i = copy.end;
                continue;
            }
            if let Some(to) = self.ops[i].to() {
                *to = *index.get(jumps.next()?.checked_sub(from)?).filter(|&&i| i != u32::MAX)?;
            }
            i += 1;
        }
        (self.spare.index, self.spare.targets) = (index, targets);
        Some(())
    }

    /// For a reference to `group`.
    fn refer(&mut self, group: i16, open: &[i16]) -> Option<()> {
        self.refers = true;
        self.inner |= self.recurses || open.contains(&group);
        (1..=self.reg.num_mem).contains(&group.into()).then_some(())
    }

    /// The `bounds` of a repeat.
    fn bounds_of(&self, id: i16) -> Option<(u32, u32)> {
        let range = self.reg.repeat_range(usize::try_from(id).ok()?);
        let min = u32::try_from(range.lower).ok()?;
        let max = if range.upper == i32::MAX { u32::MAX } else { u32::try_from(range.upper).ok()? };
        (min <= max).then_some((min, max))
    }

    /// The `n` bytes at `p`. That is the last operation for them, as each has
    /// only so many.
    fn long_text(&mut self, mut p: usize, mut n: usize) -> Op {
        while n > usize::from(u16::MAX) {
            self.ops.push(Op::Text { len: u16::MAX, at: p as u32 });
            (p, n) = (p + usize::from(u16::MAX), n - usize::from(u16::MAX));
        }
        Op::Text { len: n as u16, at: p as u32 }
    }

    /// Whether the characters of the program can have more classes. Some are
    /// left for what follows loops.
    fn roomy(&self) -> bool {
        self.classes.len() < 192
    }

    /// Whether only the two cases of the letter `c` fold to it, or to a string
    /// that starts with it.
    pub fn folds_alone(&self, c: u8) -> bool {
        self.reg.enc.ascii_only() || self.utf8 && fold_heads(c).0 == Set::default()
    }

    /// The class of the operation at `i`, if it takes one character.
    fn one(&mut self, i: usize) -> Option<u8> {
        match *self.ops.get(i)? {
            Op::One(class) => Some(class),
            Op::Byte(c) if if self.other { c.is_ascii() && self.reg.enc.is_ascii_compatible() } else { c.is_ascii() || !self.utf8 } => {
                self.add(Set::of(&[c]), NO_WIDE, false)
            }
            _ => None,
        }
    }

    /// The class of what either takes, if one can tell.
    fn either(&mut self, a: u8, b: u8) -> Option<u8> {
        let (a, b) = (*self.class(a), *self.class(b));
        let narrow = |class: Class| class.wide == NO_WIDE && class.bytes.and(Set::WIDE) == Set::default();
        let wide = match (a.wide, b.wide) {
            (NO_WIDE, NO_WIDE) => NO_WIDE,
            (wide, _) if narrow(b) => wide,
            (_, wide) if narrow(a) => wide,
            _ => return None,
        };
        self.add(a.bytes.or(b.bytes), wide, false)
    }

    /// Makes a class of branches that take one character each.
    fn unite(&mut self) {
        let n = self.ops.len();
        if !self.ops.iter().any(|op| matches!(op, Op::Alt { .. })) {
            return;
        }
        let mut places = fresh(&mut self.spare.places, n, Place::default());
        for op in &mut self.ops {
            if let Some(&mut to) = op.to() {
                let hits = &mut places[to as usize].hits;
                *hits = hits.saturating_add(1);
            }
        }
        let mut some = false;
        for i in (0..n.saturating_sub(4)).rev() {
            let next = i + 3;
            let (Op::Alt { to, .. }, Op::Jump(end)) = (self.ops[i], self.ops[i + 2]) else { continue };
            let end = self.follow(end as usize);
            if (to as usize) != next || [i + 1, i + 2, next].map(|i| places[i].hits) != [0, 0, 1] || self.follow(next + 1) != end
                || i > 0 && matches!(self.ops[i - 1], Op::Again { .. })
            {
                continue;
            }
            let (Some(a), Some(b)) = (self.one(i + 1), self.one(next)) else { continue };
            if let Some(class) = self.either(a, b) {
                (self.ops[i], self.ops[i + 1]) = (Op::One(class), Op::Jump(end as u32));
                self.ops[i + 2..=next].fill(Op::Fail);
                some = true;
            }
        }
        if some {
            let mut left = vec![0];
            while let Some(i) = left.pop() {
                if std::mem::replace(&mut places[i].used, true) {
                    continue;
                }
                let mut op = self.ops[i];
                left.extend(op.to().map(|to| *to as usize));
                if matches!(op, Op::Again { .. }) {
                    left.push(i + 3);
                }
                if !matches!(op, Op::Jump(_) | Op::Fail | Op::End | Op::Return | Op::NotEnd | Op::AbsentEnd) {
                    left.push(i + 1);
                }
            }
            self.retain(&mut places);
        }
        self.spare.places = places;
    }

    /// Leaves out the operations that are not used.
    fn retain(&mut self, places: &mut [Place]) {
        let mut n = 0;
        for (i, place) in places.iter_mut().enumerate() {
            place.index = n as u32;
            if place.used {
                self.ops[n] = self.ops[i];
                n += 1;
            }
        }
        self.ops.truncate(n);
        for op in &mut self.ops {
            if let Some(to) = op.to() {
                *to = places[*to as usize].index;
            }
        }
        self.walks.clear();
        self.walks.resize(n, NO_WALK);
    }

    /// The same for the classes.
    fn retain_classes(&mut self) {
        let mut places = [KEEP; 1 << u8::BITS];
        let (mut out, mut leads) = (emptied(&mut self.spare.classes[1]), emptied(&mut self.spare.leads[1]));
        for op in &mut self.ops {
            for class in op.classes() {
                let i = usize::from(*class);
                if *class == KEEP {
                    continue;
                }
                if places[i] == KEEP {
                    places[i] = out.len() as u8;
                    out.push(self.classes[i]);
                    leads.push(self.leads[i]);
                }
                *class = places[i];
            }
        }
        self.spare.classes[1] = std::mem::replace(&mut self.classes, out);
        self.spare.leads[1] = std::mem::replace(&mut self.leads, leads);
    }

    /// Joins the operations of each loop over one character, and leaves room
    /// for `Skip` and `Switch`.
    fn join(&mut self) -> Option<()> {
        let n = self.ops.len();
        let mut info = fresh(&mut self.spare.places, n, Place::default());
        for (i, op) in self.ops.iter_mut().enumerate() {
            let jump = matches!(op, Op::Jump(_));
            if let Some(&mut to) = op.to() {
                let to = to as usize;
                let info = &mut info[to];
                info.hits = info.hits.saturating_add(1);
                info.head |= jump && to < i;
            }
        }
        for i in (0..n).rev() {
            if let Op::Alt { to, .. } = self.ops[i] {
                let to = to as usize;
                info[i].branches = 1 + if to > i { info[to].branches } else { 0 };
                info[to].later = true;
            }
        }
        let mut out = emptied(&mut self.spare.ops[1]);
        let mut i = 0;
        while i < n {
            info[i].index = out.len() as u32;
            let mut used = 1;
            let op = self.ops[i];
            match op {
                Op::Alt { to, .. } if (to as usize) == i + 3 && self.ops[i + 2] == Op::Jump(i as u32)
                    && info[i + 1].hits == 0 && info[i + 2].hits == 0 && self.one(i + 1).is_some() =>
                {
                    let class = self.one(i + 1)?;
                    // X X* is X+.
                    let plus = i > 0 && info[i].hits == 1 && info[i - 1].index as usize + 1 == out.len()
                        && self.one(i - 1) == Some(class) && matches!(out.last(), Some(Op::One(_) | Op::Byte(_)));
                    if plus {
                        out.pop();
                    }
                    out.push(Op::Run { class, min: u8::from(plus), next: KEEP, after: KEEP });
                    used = 3;
                }
                Op::Run { class, min: 0, .. } if i > 0 && info[i].hits == 0 && info[i - 1].index as usize + 1 == out.len()
                    && self.one(i - 1) == Some(class) && matches!(out.last(), Some(Op::One(_) | Op::Byte(_))) =>
                {
                    out.pop();
                    out.push(Op::Run { class, min: 1, next: KEEP, after: KEEP });
                }
                Op::Alt { to, .. } if self.one(i + 1).is_some() && {
                    // X{0,n} is X? as many times.
                    let class = self.one(i + 1);
                    let end = to as usize;
                    used = end.saturating_sub(i);
                    used >= 2 && used % 2 == 0 && used / 2 < usize::from(NO_MAX) && (i + 1..end).all(|j| info[j].hits == 0)
                        && (i..end).step_by(2).all(|j| self.ops[j] == op && self.one(j + 1) == class)
                } =>
                {
                    out.push(Op::Times { class: self.one(i + 1)?, next: KEEP, after: KEEP, min: 0, max: (used / 2) as u16 });
                }
                // X+ if the program of X is so long that there is one only.
                Op::Jump(to) if (to as usize) == i + 2 && [1, 2, 3].map(|j| info.get(i + j).map(|info| info.hits)) == [Some(1), Some(1), Some(0)]
                    && matches!(self.ops[i + 1], Op::Alt { to, .. } if (to as usize) == i + 4)
                    && self.ops[i + 3] == Op::Jump(i as u32 + 1) && self.one(i + 2).is_some() =>
                {
                    out.push(Op::Run { class: self.one(i + 2)?, min: 1, next: KEEP, after: KEEP });
                    used = 4;
                }
                Op::Jump(to) if (to as usize) == i + 2 && info[i + 1].hits == 1 && info[i + 2].hits == 1
                    && matches!(self.ops[i + 2], Op::Alt { to, .. } if (to as usize) == i + 1)
                    && self.one(i + 1).is_some() =>
                {
                    out.push(Op::Lazy { class: self.one(i + 1)?, next: KEEP, skip: KEEP });
                    used = 3;
                }
                // It skips what follows.
                Op::Alt { .. } if matches!(out.last(), Some(Op::Again { .. })) => {
                    used = 1;
                    out.push(op);
                }
                Op::Alt { .. } => {
                    used = 1;
                    if info[i].head || matches!(op, Op::Alt { to, .. } if (to as usize) < i) {
                        out.push(Op::Skip { only: KEEP, shared: KEEP, next: KEEP, to: 0 });
                    } else if !info[i].later && (usize::from(info[i].branches) >= BRANCHES || self.alike(i)) {
                        out.push(Op::Switch(u16::try_from(self.tables.len()).ok()?));
                        // Few have more than one.
                        self.tables.reserve_exact(1);
                        self.tables.push(Table { first: [NO_HEAD; 128], heads: vec![] });
                    }
                    out.push(op);
                }
                _ => out.push(op),
            }
            i += used;
        }
        for op in &mut out {
            if let Some(to) = op.to() {
                *to = info[*to as usize].index;
            }
        }
        self.spare.ops[1] = std::mem::replace(&mut self.ops, out);
        self.spare.places = info;
        (self.ops.len() < MAX_OPS).then_some(())
    }

    /// The text at `pc`.
    fn text_at(&self, pc: usize) -> Option<&[u8]> {
        match &self.ops[pc] {
            Op::Byte(c) => Some(std::slice::from_ref(c)),
            &Op::Text { len, at } => Some(self.prog.bytes(at as usize, usize::from(len))),
            _ => None,
        }
    }

    /// Whether two branches from the `Alt` at `i` on start with the same letter.
    fn alike(&self, mut i: usize) -> bool {
        let mut seen = Set::default();
        loop {
            let (branch, next) = match self.ops[i] {
                Op::Alt { to, .. } if (to as usize) > i => (i + 1, (to as usize)),
                _ => (i, 0),
            };
            if let Some(&[c, ..]) = self.text_at(branch) {
                if seen.has(c) && c.is_ascii() {
                    return true;
                }
                seen = seen.or(Set::of(&[c]));
            }
            if next == 0 {
                return false;
            }
            i = next;
        }
    }

    /// Where a jump to `pc` ends up.
    fn follow(&self, mut pc: usize) -> usize {
        for _ in 0..8 {
            match self.ops[pc] {
                Op::Jump(to) => pc = to as usize,
                _ => break,
            }
        }
        pc
    }

    /// Whether the code at `pc` always matches.
    fn sure(&self, mut pc: usize, fuel: &mut u32) -> bool {
        while *fuel > 0 {
            *fuel -= 1;
            pc = match self.ops[pc] {
                Op::End | Op::Cut | Op::Back | Op::NotEnd => return true,
                Op::Jump(to) => to as usize,
                Op::Alt { to, .. } => {
                    if self.sure(to as usize, fuel) {
                        return true;
                    }
                    pc + 1
                }
                Op::Open { .. } | Op::Close { .. } | Op::Lazy { .. } | Op::Skip { .. } | Op::SkipLast { .. } | Op::Switch(_)
                | Op::Run { min: 0, .. } | Op::Times { min: 0, .. } | Op::Keep | Op::Mark { .. } | Op::Count(_)
                | Op::Save(_) | Op::Load(_) => pc + 1,
                _ => return false,
            };
        }
        false
    }

    pub fn any(&self) -> First {
        let bytes = if self.utf8 { Set::ALL.less(TRAILS) } else { Set::ALL };
        First { bytes, end: true }
    }

    /// `any`, where a walk gives up.
    fn all(&mut self) -> First {
        if let Some(heads) = &mut self.heads {
            heads.open = true;
        }
        self.any()
    }

    /// What the characters of `class` start with.
    pub fn leads(&self, i: u8) -> Set {
        self.leads[usize::from(i)]
    }

    fn find_leads(&self, class: &Class) -> Set {
        if self.other && class.wide != NO_WIDE {
            return if self.reg.enc.is_ascii_compatible() { class.bytes.or(Set::WIDE) } else { Set::ALL };
        }
        if !self.utf8 {
            return class.bytes;
        }
        let ascii = class.bytes.less(Set::WIDE);
        if class.wide != NO_WIDE {
            return ascii.or(self.wide_leads(class).unwrap_or(LEADS));
        }
        if class.bytes.and(Set::WIDE) != Set::default() { ascii.or(LEADS) } else { ascii }
    }

    /// What the code at `pc` can start with.
    pub fn first(&mut self, pc: usize) -> First {
        self.walk += 1;
        let mut out = First::default();
        let mut left = std::mem::take(&mut self.spare.left);
        left.push((pc, 0, NO_ANCHOR));
        while let Some((pc, depth, anchor)) = left.pop() {
            self.walk_from(pc, depth, anchor, &mut out, &mut left);
        }
        self.spare.left = left;
        out
    }

    /// The operations that can come first in a match.
    pub fn heads(&mut self) -> Heads {
        self.heads_at(0)
    }

    fn heads_at(&mut self, pc: usize) -> Heads {
        self.heads = Some(Heads { list: emptied(&mut self.spare.heads), ..Default::default() });
        self.first(pc);
        self.heads.take().unwrap_or_default()
    }

    /// Adds to `out` what the code at `pc` can start with. Anything can follow
    /// the end of an atomic group that the walk started in, as the group stops
    /// there whatever follows. `depth` groups begin after that. The other ways
    /// go to `left`.
    fn walk_from(&mut self, mut pc: usize, mut depth: u32, mut anchor: u32, out: &mut First, left: &mut Vec<(usize, u32, u32)>) {
        loop {
            if self.fuel == 0 {
                *out = self.all();
                left.clear();
                return;
            }
            self.fuel -= 1;
            let walk = &mut self.walks[pc];
            if walk.last == self.walk {
                if let Some(heads) = &mut self.heads {
                    heads.mixed |= walk.anchor != anchor;
                }
                return;
            }
            (walk.last, walk.anchor) = (self.walk, anchor);
            let op = self.ops[pc];
            if op.is_anchor() || matches!(op, Op::Look | Op::Not(_) | Op::Behind(_) | Op::NotBehind { .. } | Op::Mark { .. } | Op::Same { .. }) {
                self.same = None;
            }
            if let Some(heads) = &mut self.heads {
                if op.takes() || matches!(op, Op::EndText | Op::EndLine | Op::LastLine | Op::End) {
                    heads.list.push((pc as u32, anchor));
                }
                if op == Op::Begin || matches!(op, Op::BeginLine | Op::Bound { .. } | Op::Behind(_)) && anchor == NO_ANCHOR {
                    anchor = pc as u32;
                }
            }
            pc += 1;
            let bytes = match op {
                Op::End => {
                    *out = self.any();
                    return;
                }
                Op::Byte(c) => Set::of(&[c]),
                Op::Text { at, .. } => Set::of(&[self.prog.u8(at as usize)]),
                Op::Fold { at, .. } => {
                    let c = self.prog.u8(at as usize);
                    cases(c).or(if self.utf8 { fold_heads(c).0 } else { Set::WIDE })
                }
                Op::WideFold { .. } if self.other => Set::ALL,
                Op::WideFold { at, .. } if self.utf8 => wide_fold_heads(self.prog.u8(at as usize)),
                Op::WideFold { at, .. } => Set::WIDE.or(cases(self.prog.u8(at as usize))),
                Op::Single(x) => match self.chars(x as usize) {
                    Some((bytes, wide)) => self.find_leads(&Class::new(bytes, wide, false)),
                    None => Set::ALL,
                },
                Op::Run { min: 0, .. } | Op::Times { min: 0, .. } if pc - 1 == self.own => continue,
                _ if pc - 1 == self.own => return,
                Op::Run { class, min: 0, .. } | Op::Times { class, min: 0, max: NO_MAX, .. } if self.same == Some(class) => continue,
                Op::One(class) | Op::Run { class, .. } | Op::Times { class, .. } | Op::Lazy { class, .. } => {
                    out.bytes = out.bytes.or(self.leads(class));
                    if matches!(op, Op::Run { min: 0, .. } | Op::Times { min: 0, .. } | Op::Lazy { .. }) {
                        continue;
                    }
                    return;
                }
                Op::EndText | Op::EndLine | Op::LastLine => {
                    out.end = true;
                    match op {
                        Op::EndText => Set::default(),
                        _ if self.other => Set::ALL,
                        _ => Set::of(b"\n"),
                    }
                }
                Op::Atomic | Op::Look => {
                    depth += 1;
                    continue;
                }
                Op::Cut | Op::Back if depth > 0 => {
                    depth -= 1;
                    continue;
                }
                Op::Cut | Op::Back | Op::NotEnd => {
                    *out = self.all();
                    return;
                }
                Op::Fail => return,
                Op::Behind(n) => {
                    let Some(end) = self.behind(pc, n) else {
                        *out = self.all();
                        return;
                    };
                    pc = end;
                    continue;
                }
                Op::Jump(to) | Op::Not(to) | Op::NotBehind { to, .. } | Op::Call(to) | Op::Absent { to, .. } => {
                    pc = to as usize;
                    continue;
                }
                Op::Return if depth > 0 => {
                    *out = self.all();
                    return;
                }
                Op::Return => {
                    // It can be any of the calls.
                    let calls = self.ops.iter().enumerate().rev().filter(|(_, op)| matches!(op, Op::Call(_)));
                    left.extend(calls.map(|(i, _)| (i + 1, 0, anchor)));
                    return;
                }
                Op::Alt { to, .. } => {
                    if let Some(starts) = self.walks[pc - 1].starts.filter(|_| depth == 0 && self.own == usize::MAX && self.same.is_none() && self.heads.is_none()) {
                        out.bytes = out.bytes.or(starts.bytes);
                        out.end |= starts.end;
                        return;
                    }
                    left.push((to as usize, depth, anchor));
                    continue;
                }
                Op::Same { to, .. } => {
                    left.push((to as usize, depth, anchor));
                    continue;
                }
                Op::Ref { .. } | Op::Refs(_) | Op::RefAt { .. } | Op::Until { .. } | Op::AbsentEnd => {
                    *out = self.all();
                    return;
                }
                // What the last one goes on to is one of these.
                Op::Again { .. } | Op::Skip { .. } | Op::SkipLast { .. } | Op::Switch(_) | Op::Open { .. } | Op::Group { .. } | Op::Close { .. } | Op::Begin | Op::BeginLine
                | Op::BeginPosition | Op::Bound { .. } | Op::Has { .. } | Op::Keep | Op::Mark { .. } | Op::Count(_) | Op::Enter(_) | Op::Leave(_)
                | Op::Save(_) | Op::Load(_) | Op::Deeper(_) | Op::Store { .. } | Op::Nest => continue,
            };
            out.bytes = out.bytes.or(bytes);
            return;
        }
    }

    /// The end of the `n` characters that a lookbehind at `pc` takes, if it is
    /// that simple.
    pub fn behind(&self, mut pc: usize, n: u32) -> Option<usize> {
        let mut n = n as usize;
        while n > 0 {
            n = n.checked_sub(match self.ops[pc] {
                Op::Byte(_) | Op::One(_) | Op::Single(_) => 1,
                Op::Text { len, at } => {
                    let text = self.prog.bytes(at as usize, usize::from(len));
                    if self.other { self.reg.enc.strlen(text, 0, text.len()) } else { text.iter().filter(|&&c| !self.utf8 || c & 0xc0 != 0x80).count() }
                }
                _ => return None,
            })?;
            pc += 1;
        }
        Some(pc)
    }

    /// Where the loop over `class` at `i` can stop. `before` is the class of the
    /// character before the loop, if known.
    fn stops(&mut self, i: usize, class: u8, before: Option<u8>) -> u8 {
        let rest = i + 1;
        if self.sure(rest, &mut 16) {
            return KEEP;
        }
        // Inside a run of words there is no boundary.
        if let (Op::Bound { class: word, not: false }, Some(before)) = (self.ops[rest], before) {
            let word = *self.class(word);
            let inside = |c: &Class| {
                c.bytes.less(word.bytes) == Set::default()
                    && (c.wide == NO_WIDE || word.wide == WORDS && (c.wide == WORDS || c.wide < INLINE && self.prog.u8(c.wide as usize) == OP_WORD))
            };
            if inside(self.class(class)) && inside(self.class(before)) {
                return KEEP;
            }
        }
        let bytes = self.leads(class);
        let mut next = self.first(rest);
        let simple = self.counts == 0 && !self.refers && !self.recurses;
        if next.bytes.and(bytes) != Set::default() && simple && matches!(self.ops[i], Op::Run { .. }) {
            // In a loop, to stop early and come back here only takes the same
            // characters.
            self.own = i;
            next = self.first(rest);
            self.own = usize::MAX;
        }
        if next.bytes.and(bytes) != Set::default() && simple && matches!(self.ops[i], Op::Run { .. } | Op::Times { max: NO_MAX, .. }) {
            // So does to leave some of them to a later loop.
            self.same = Some(class);
            let less = self.first(rest);
            if self.same.take().is_some() {
                next = less;
            }
        }
        if next.bytes.and(bytes) == Set::default() { KEEP } else { self.hint(next) }
    }

    /// What the byte after the first one can be where the loop at `i` can stop,
    /// if that tells enough.
    fn after(&mut self, i: usize, next: u8) -> u8 {
        if next == KEEP || self.other {
            return KEEP;
        }
        let heads = self.heads_at(i + 1);
        let known = (!heads.open && heads.list.len() <= 8).then(|| self.after_any(&heads.list)).flatten();
        self.spare.heads = heads.list;
        known.map_or(KEEP, |after| if crate::filter::share(after.bytes) > 0.3 { KEEP } else { self.add(after.bytes, NO_WIDE, after.end).unwrap_or(KEEP) })
    }

    /// What the byte after the first one of `heads` can be.
    fn after_any(&mut self, heads: &[(u32, u32)]) -> Option<First> {
        let trails = |wide: bool| if wide { TRAILS } else { Set::default() };
        let mut after = First::default();
        for &(i, _) in heads {
            let i = i as usize;
            let wide = |p: &mut Self, class: u8| trails(p.utf8 && p.leads(class).and(Set::WIDE) != Set::default());
            let bytes = match self.ops[i] {
                Op::Text { len: 2.., at } => {
                    after.bytes = after.bytes.or(Set::of(&[self.prog.u8(at as usize + 1)]));
                    continue;
                }
                Op::Byte(c) if c < 0x80 => Set::default(),
                Op::One(class) => wide(self, class),
                Op::Run { class, .. } | Op::Times { class, .. } | Op::Lazy { class, .. } => wide(self, class).or(self.leads(class)),
                Op::EndText => continue,
                _ => return None,
            };
            let First { bytes: then, end } = self.first(i + 1);
            after = First { bytes: after.bytes.or(bytes).or(then), end: after.end || end };
        }
        Some(after)
    }

    /// The loop at `i`, or the one after the character there that it could take
    /// too.
    fn leads_from(&mut self, i: usize) -> Option<(usize, bool)> {
        let endless = |op: Op| matches!(op, Op::Run { .. } | Op::Times { max: NO_MAX, .. });
        if endless(self.ops[i]) {
            return Some((i, false));
        }
        let one = self.one(i)?;
        let one = *self.class(one);
        let mut lead = i + 1;
        while matches!(self.ops[lead], Op::Open { .. } | Op::Close { .. }) {
            lead += 1;
        }
        let (Op::Run { class, .. } | Op::Times { class, max: NO_MAX, .. }) = self.ops[lead] else { return None };
        let class = *self.class(class);
        let has = one.bytes.less(class.bytes) == Set::default() && (one.wide == NO_WIDE || one.wide == class.wide);
        let alone = !self.ops.iter_mut().any(|op| op.to().is_some_and(|to| (i + 1..=lead).contains(&(*to as usize))));
        (has && alone).then_some((lead, true))
    }

    /// The loop at the start of a match that ends in the same place, with the
    /// same to follow, for all the starts in between.
    fn lead(&mut self) -> (u32, bool, Set) {
        const NONE: (u32, bool, Set) = (u32::MAX, false, Set([0; 4]));
        // What a group before a `Ref` takes may be too long.
        if self.refers || self.recurses {
            return NONE;
        }
        let first = self.ops.iter().position(|op| !matches!(op, Op::Open { .. } | Op::Atomic));
        if let Some((lead, second)) = first.and_then(|i| self.leads_from(i)) {
            return (lead as u32, second, Set::default());
        }
        if self.counts > 0 {
            return NONE;
        }
        let (mut best, mut most) = (NONE, 0.0);
        let heads = self.heads().list;
        for &(i, _) in heads.iter().take(8) {
            // What follows a lookahead starts where that does.
            let i = i as usize;
            let count = |looks: Op| self.ops[..i].iter().filter(|&&op| op == looks).count();
            if count(Op::Look) > count(Op::Back) {
                continue;
            }
            let Some((lead, second)) = self.leads_from(i) else { continue };
            let op = self.ops[i];
            // Where it takes nothing, it could have stopped there.
            if let Op::Run { min, .. } = &mut self.ops[i] {
                *min = 1;
            } else if let Op::Times { min, .. } = &mut self.ops[i] {
                *min = (*min).max(1);
            }
            self.own = i;
            let others = self.first(0).bytes;
            self.own = usize::MAX;
            self.ops[i] = op;
            let op = self.ops[lead];
            let (Op::Run { class, .. } | Op::Times { class, .. }) = op else { continue };
            // How much of the run it can skip.
            let (run, others) = (self.leads(class), others.and(self.leads(class)));
            let share = crate::filter::share(run) - 2.0 * crate::filter::share(others);
            if share > most {
                (best, most) = ((lead as u32, second, others), share);
            }
        }
        self.spare.heads = heads;
        best
    }

    /// What the loop with its `Alt` at `head` can run over.
    fn skip(&mut self, head: usize) -> Option<Op> {
        let Op::Alt { here, there, to } = self.ops[head] else { return None };
        // One that takes as few as it can goes on first.
        let lazy = (to as usize) < head;
        let (body, there, to) = if lazy { ((to as usize), here, head + 1) } else { (head + 1, there, (to as usize)) };
        let start = head - 1;
        let mut rest = Set::default();
        let mut only: Option<Set> = None;
        let mut p = body;
        let group = if let Op::Open { group, .. } = self.ops[p] { Some(group) } else { None };
        p += usize::from(group.is_some());
        let end = |p: &Self, pc: usize| match (p.ops[p.follow(pc)], group) {
            (Op::Close { group, .. }, Some(open)) if group == open => p.follow(p.follow(pc) + 1) == start,
            _ => group.is_none() && p.follow(pc) == start,
        };
        loop {
            p += usize::from(matches!(self.ops[p], Op::Switch(_)));
            let (branch, next) = match self.ops[p] {
                Op::Alt { to, .. } => (p + 1, Some(to as usize)),
                _ => (p, None),
            };
            let one = self.one(branch).filter(|_| end(self, branch + 1));
            if let Some(class) = one {
                only = Some(only.unwrap_or_default().or(self.class(class).bytes));
            } else {
                rest = rest.or(self.first(branch).bytes);
            }
            match next {
                Some(next) if next > p => p = next,
                Some(_) => return None,
                None => break,
            }
        }
        // The characters that are not ASCII are here only if they all are.
        let left = only?.less(rest);
        let left = if left.and(LEADS) == LEADS || !self.utf8 { left } else { left.less(Set::WIDE) };
        let sure = self.sure(to, &mut 16);
        let after = match sure {
            true if lazy => return None,
            true => Set::default(),
            false => self.class(there).bytes,
        };
        let mut both = left.and(after);
        if self.utf8 && both.and(LEADS) != Set::default() {
            both = both.or(TRAILS);
        }
        let only = left.less(after);
        if group.is_some() || lazy {
            both = Set::default();
        }
        if only == Set::default() && both == Set::default() {
            return None;
        }
        let only = self.add(only, NO_WIDE, false)?;
        let shared = if both == Set::default() { KEEP } else { self.add(both, NO_WIDE, false)? };
        let (next, to) = (there, to as u32);
        Some(if group.is_some() { Op::SkipLast { only, shared, next, to } } else { Op::Skip { only, shared, next, to } })
    }

    /// Finds out what each branch and what follows each loop can start with.
    fn look_ahead(&mut self) -> Option<()> {
        self.fuel();
        let n = self.ops.len();
        for i in (0..n).rev() {
            let before = |p: &mut Self, min: u16, class: u8| {
                if min > 0 {
                    return Some(class);
                }
                let last = i.checked_sub(1)?;
                let alone = !p.ops.iter_mut().any(|op| op.to().is_some_and(|to| (*to as usize) == i));
                p.one(last).filter(|_| alone)
            };
            self.ops[i] = match self.ops[i] {
                Op::Run { class, min, .. } => {
                    let before = if matches!(self.ops[i + 1], Op::Bound { .. }) { before(self, min.into(), class) } else { None };
                    let next = self.stops(i, class, before);
                    Op::Run { class, min, next, after: self.after(i, next) }
                }
                Op::Times { class, min, max, .. } => {
                    let before = if matches!(self.ops[i + 1], Op::Bound { .. }) { before(self, min, class) } else { None };
                    let next = self.stops(i, class, before);
                    Op::Times { class, min, max, next, after: self.after(i, next) }
                }
                Op::Lazy { class, .. } => {
                    let next = self.first(i + 1);
                    let skip = self.class(class).bytes.less(next.bytes);
                    Op::Lazy { class, next: self.hint(next), skip: self.add(skip, NO_WIDE, false)? }
                }
                Op::Alt { to, .. } => {
                    let here = self.first(i + 1);
                    let mut there = self.first(to as usize);
                    if self.sure(i + 1, &mut 16) {
                        there = First::default();
                    }
                    self.walks[i].starts = Some(First { bytes: here.bytes.or(there.bytes), end: here.end || there.end });
                    Op::Alt { here: self.hint(here), there: self.hint(there), to }
                }
                Op::Absent { to, .. } => {
                    let head = self.first(i + 1);
                    Op::Absent { head: self.hint(head), to }
                }
                Op::Until { .. } => {
                    let next = self.first(i + 1);
                    let next = if next.bytes == Set::default() || self.sure(i + 1, &mut 16) { KEEP } else { self.hint(next) };
                    Op::Until { next, after: self.after(i, next) }
                }
                Op::Skip { .. } => self.skip(i + 1).unwrap_or(Op::Jump(i as u32 + 1)),
                op => op,
            };
        }
        for i in 0..n {
            let mut op = self.ops[i];
            if let Some(to) = op.to() {
                *to = self.follow(*to as usize) as u32;
                self.ops[i] = op;
            }
        }
        self.shrink();
        for i in 0..self.ops.len() {
            if let Op::Switch(table) = self.ops[i] {
                self.fill(i, table.into());
            }
        }
        self.retain_classes();
        Some(())
    }

    /// Leaves out what does nothing: jumps to what follows, and atomic groups of
    /// one loop, as what they are for is that it does not go back.
    fn shrink(&mut self) {
        let n = self.ops.len();
        let mut places = fresh(&mut self.spare.places, n, Place { used: true, ..Default::default() });
        for i in 0..n {
            match self.ops[i..] {
                // `Again` skips two operations.
                [Op::Jump(to), ..] if (to as usize) == i + 1 => places[i].used = i > 1 && matches!(self.ops[i - 2], Op::Again { .. }),
                [Op::Atomic, Op::Run { next: KEEP, .. } | Op::Times { next: KEEP, .. }, Op::Cut, ..] => {
                    (places[i].used, places[i + 2].used) = (false, false);
                }
                _ => {}
            }
        }
        self.retain(&mut places);
        self.spare.places = places;
    }

    /// The branches for each character after the `Switch` at `i`.
    fn fill(&mut self, i: usize, table: usize) {
        // Each with what it can start with.
        let mut branches = vec![];
        let (mut p, mut rest) = (i + 1, Set::ALL);
        loop {
            let Op::Alt { here, there, to } = self.ops[p] else {
                branches.push((p, p, rest));
                break;
            };
            branches.push((p, p + 1, self.class(here).bytes));
            rest = self.class(there).bytes;
            if (to as usize) <= p {
                branches.push(((to as usize), (to as usize), rest));
                break;
            }
            p = to as usize;
        }
        let mut heads: Vec<Head> = vec![];
        let mut first = [NO_HEAD; 128];
        let mut lists: Vec<(Vec<usize>, u16)> = vec![];
        let mut list = vec![];
        for c in 0..128u8 {
            list.clear();
            list.extend((0..branches.len()).filter(|&k| branches[k].2.has(c)));
            if list.is_empty() {
                continue;
            }
            if let Some((_, head)) = lists.iter().find(|(other, _)| *other == list) {
                first[usize::from(c)] = *head;
                continue;
            }
            let start = heads.len() as u16;
            for (n, &k) in list.iter().enumerate() {
                let (alt, body, _) = branches[k];
                // The rest of too many go one by one.
                let Some(text) = self.text_at(body).filter(|_| heads.len() < usize::from(NO_HEAD) - 128) else {
                    // The `Alt` also knows what else can start here.
                    let to = if n + 1 < list.len() { alt } else { body };
                    heads.push(Head { start: 0, mask: 0, at: 0, to: to as u32, also: NONE, len: 0, more: false });
                    break;
                };
                // Any of those after it would do, but the later it is the better.
                let also = list[n + 1..].iter().enumerate().find(|&(n, &k)| {
                    n >= 64 || self.text_at(branches[k].1).is_none_or(|other| text.starts_with(other) || other.starts_with(text))
                });
                let at = if let Op::Text { at, .. } = self.ops[body] { at } else { 0 };
                heads.push(Head {
                    start: start_of(text),
                    mask: u64::MAX >> (64 - 8 * text.len().min(8)),
                    at,
                    to: body as u32 + 1,
                    also: also.map_or(NONE, |(_, &k)| branches[k].0 as u32),
                    len: text.len() as u16,
                    more: n + 1 < list.len(),
                });
            }
            first[usize::from(c)] = start;
            lists.push((list.clone(), start));
        }
        heads.shrink_to_fit();
        self.tables[table] = Table { first, heads };
    }

    /// Whether a match of the program never has more than one place to go back
    /// to, and what is there always matches.
    fn straight(&mut self) -> bool {
        if self.refers || self.recurses || self.counts > 0 {
            return false;
        }
        // The `Alt`s after a `Switch` are only for what is not ASCII.
        let n = if self.tables.is_empty() { 0 } else { self.ops.len() };
        let mut wide = vec![false; n];
        for i in 0..self.ops.len() {
            let Op::Switch(table) = self.ops[i] else { continue };
            let mut p = i + 1;
            while let Op::Alt { to, .. } = self.ops[p] {
                wide[p] = true;
                if (to as usize) <= p {
                    break;
                }
                p = to as usize;
            }
            if self.tables[usize::from(table)].heads.iter().any(|head| head.also != NONE || wide[head.to as usize]) {
                return false;
            }
        }
        let (mut saves, mut undoes) = (false, false);
        for i in 0..self.ops.len() {
            match self.ops[i] {
                Op::Alt { here, there, to } => {
                    let (here, there) = (*self.class(here), *self.class(there));
                    let mut both = here.bytes.and(there.bytes);
                    if n > 0 && wide[i] {
                        both = both.and(Set::WIDE);
                    }
                    if both != Set::default() || (here.end && there.end) {
                        if !self.sure(to as usize, &mut 16) {
                            return false;
                        }
                        saves = true;
                    }
                }
                Op::Open { undo, .. } | Op::Close { undo, .. } => undoes |= undo,
                Op::End | Op::Byte(_) | Op::Text { .. } | Op::One(_) | Op::Run { next: KEEP, .. } | Op::Times { next: KEEP, .. }
                | Op::Skip { shared: KEEP, .. } | Op::Switch(_) | Op::Jump(_) | Op::Fail => {}
                op if op.is_anchor() => {}
                _ => return false,
            }
        }
        !(saves && undoes)
    }
}

impl Plan {
    /// The plan for `reg`, which `supported` takes. If it is `brief`, it is for a
    /// match without a region, and does not do what only matters with one. If
    /// `other`, only the encoding can tell where the characters are.
    pub(crate) fn new(reg: &Regex, brief: bool, other: bool) -> Option<Plan> {
        let start = |recurses, slots| {
            let mut spare = SPARE.take().unwrap_or_default();
            let (ops, classes) = (emptied(&mut spare.ops[0]), emptied(&mut spare.classes[0]));
            let (leads, walks) = (emptied(&mut spare.leads[0]), emptied(&mut spare.walks));
            Planner { brief, other, recurses, slots, utf8: reg.enc.is_utf8() && !other, leads, walks, spare, ..Planner::new(reg, ops, classes) }
        };
        let mut planner = start(false, vec![]);
        let mut r = planner.read(0, 0, &mut vec![], &mut vec![], &mut vec![]);
        while planner.again {
            planner = start(true, planner.slots);
            r = planner.read(0, 0, &mut vec![], &mut vec![], &mut vec![]);
        }
        r.filter(|()| !(brief && planner.refers))?;
        // Where a group ended can be read before it ends again, and `settled` has
        // to see each change. A `Has` can be before the group.
        let all = planner.inner || planner.changes;
        let asked: Vec<u16> = planner.ops.iter().filter_map(|op| if let Op::Has { group, .. } = *op { Some(group) } else { None }).collect();
        for op in &mut planner.ops {
            if let Op::Open { undo, group } | Op::Close { undo, group } = op {
                *undo |= all || asked.contains(group);
            }
        }
        planner.unite();
        planner.join()?;
        planner.look_ahead()?;
        let (lead, second, between) = planner.lead();
        planner.fuel();
        let First { bytes, end } = planner.first(0);
        let head = if end && bytes == Set::ALL { KEEP } else { planner.add(bytes, NO_WIDE, end).unwrap_or(KEEP) };
        let straight = planner.straight();
        let few = planner.ops.len() <= SHORT && planner.ops.iter().all(|op| op.is_common());
        let Planner { mut ops, classes, tables, refers, recurses, bounds, counts, marks, changes, slots, leads, walks, mut spare, .. } = planner;
        let refers = refers || changes;
        let whole = match ops[..] {
            [op, Op::End] => Some((op, false)),
            [Op::Open { .. }, op, Op::Close { .. }, Op::End] => Some((op, true)),
            _ => None,
        };
        // A group with {0} has a number and is not in the program.
        let whole = whole.filter(|&(_, grouped)| brief || reg.num_mem == i32::from(grouped));
        let whole = whole.filter(|(op, _)| matches!(op, Op::Byte(_) | Op::Text { .. } | Op::One(_) | Op::Run { min: 0 | 1, .. }));
        Plan::group(&mut ops);
        let plan = Plan {
            whole, ops: ops[..].into(), classes: classes.iter().map(Class::with_ranges).collect(), tables: tables.into(), lead, second, between, head,
            refers, recurses, bounds: bounds.into(), counts: counts as u16, marks: marks as u16, slots: slots.len() as u32, straight, few,
            first: Default::default(), filter: Default::default(), memo: Default::default(),
        };
        if spare.index.capacity().max(ops.capacity()) <= MAX_SPARE {
            (spare.ops[0], spare.classes[0], spare.leads[0], spare.walks) = (ops, classes, leads, walks);
            SPARE.set(Some(spare));
        }
        Some(plan)
    }

    /// Makes a `Group` of each `Open` where that is possible.
    fn group(ops: &mut [Op]) {
        for i in 2..ops.len() {
            if let [Op::Open { undo, group }, Op::Run { class, min, next: KEEP, .. }, Op::Close { undo: other, .. }] = ops[i - 2..=i] {
                if undo == other {
                    ops[i - 2] = Op::Group { undo, class, min, group };
                }
            }
        }
    }

    /// For a plan that is only X+ for bytes: them, for `Ranges::runs`, and
    /// whether they are those in the ranges.
    pub(crate) fn runs(&self) -> Option<(&Ranges, bool)> {
        let Some((Op::Run { class, min: 1, .. }, _)) = self.whole else { return None };
        let class = &self.classes[usize::from(class)];
        (class.wide == NO_WIDE && !class.ranges.is_empty()).then_some((&class.ranges, class.inside))
    }

    /// Where the matches can be.
    #[inline]
    pub(crate) fn filter(&self, reg: &Regex, bytes: usize) -> &Filter {
        match self.filter.get() {
            Some(filter) => filter,
            None if reg.hot(bytes, FILTER_HEAT) => self.make_filter(reg),
            None => &NO_FILTER,
        }
    }

    /// What a match can start with, if that is known.
    #[inline]
    pub(crate) fn head(&self) -> Option<&Class> {
        self.classes.get(usize::from(self.head))
    }

    /// Whether the match that can only start at `s` may be there, which is not
    /// known inside a character.
    #[inline]
    pub(crate) fn can_start(&self, sb: &[u8], s: usize) -> bool {
        let Some(class) = self.head() else { return true };
        class.starts(sb, s) || sb.get(s).is_some_and(|c| c & 0xc0 == 0x80)
    }

    /// Whether to try `s` before anything is looked for: the last search had a
    /// match at its first place, and this one may have one there too.
    #[inline]
    pub(crate) fn begins(&self, reg: &Regex, sb: &[u8], s: usize) -> bool {
        if !self.first.0.load(Relaxed) {
            return false;
        }
        let Some(&c) = sb.get(s) else { return true };
        let has = |class: u8| self.classes.get(usize::from(class)).is_some_and(|class| class.bytes.has(c));
        for op in &self.ops[..] {
            return match *op {
                Op::Open { .. } => continue,
                Op::BeginLine if s == 0 => continue,
                Op::Byte(first) => c == first,
                Op::Text { at, .. } => c == Reader { p: &reg.program }.u8(at as usize),
                Op::One(class) | Op::Run { class, min: 1.., .. } | Op::Group { class, min: 1.., .. } | Op::Times { class, min: 1.., .. } => has(class),
                Op::Alt { here, there, .. } => has(here) || has(there),
                _ => true,
            };
        }
        true
    }

    /// Tells `begins` whether there was a match at the first place.
    #[inline]
    pub(crate) fn began(&self, first: bool) {
        if self.first.0.load(Relaxed) != first {
            self.first.0.store(first, Relaxed);
        }
    }

    /// Where the next match can start if there is none at `s`.
    #[inline]
    pub(crate) fn after(&self, work: &Work, sb: &[u8], s: usize) -> usize {
        let from = s + 1;
        if work.lead <= from {
            return from;
        }
        if self.between == Set::default() {
            return work.lead;
        }
        sb[from..work.lead].iter().position(|&c| self.between.has(c)).map_or(work.lead, |i| from + i)
    }

    #[cold]
    pub(crate) fn make_filter(&self, reg: &Regex) -> &Filter {
        self.filter.get_or_init(|| Box::new(Planner::filter(reg, self)))
    }

    pub(crate) fn memsize(&self) -> usize {
        size_of_val(&*self.ops) + size_of_val(&*self.classes) + size_of_val(&*self.tables)
            + self.tables.iter().map(|table| size_of_val(&*table.heads)).sum::<usize>()
            + self.filter.get().map_or(0, |filter| size_of_val(&**filter) + filter.memsize())
            + self.memo.get().and_then(|memo| memo.as_deref()).map_or(0, |memo| size_of_val(memo) + size_of_val(&*memo.points))
    }
}

/// The end of the character at `s`.
#[inline]
fn char_end<const E: u8>(reg: &Regex, sb: &[u8], s: usize) -> usize {
    match sb[s] {
        _ if E == OTHER => s + reg.enc.enclen(sb, s, sb.len()).max(1),
        c if E == BYTES || c < 0xc0 => s + 1,
        0xc0..=0xdf => sb.len().min(s + 2),
        0xe0..=0xef => sb.len().min(s + 3),
        _ => sb.len().min(s + 4),
    }
}

/// Whether the instruction at `x` takes a character that is not ASCII.
fn has_code(prog: Reader, x: u32, code: u32) -> bool {
    if x == WORDS {
        return crate::unicode::word(code);
    }
    let x = x as usize;
    let in_ranges = |p: usize| in_code_range(prog.bytes(p + 4, prog.u32(p) as usize), code);
    let mixed = x + 1 + SIZE_BITSET as usize;
    match prog.u8(x) {
        OP_CCLASS_MB => in_ranges(x + 1),
        OP_CCLASS_MB_NOT => !in_ranges(x + 1),
        OP_CCLASS_MIX => in_ranges(mixed),
        OP_CCLASS_MIX_NOT => !in_ranges(mixed),
        op => crate::unicode::word(code) == (op == OP_WORD),
    }
}

/// The end of the character at `s`, which is not ASCII, if `class` has it by
/// its code.
fn wide_end<const E: u8>(reg: &Regex, class: &Class, sb: &[u8], s: usize) -> Option<usize> {
    if E == OTHER {
        return other_end(reg, class, sb, s);
    }
    let prog = Reader { p: &reg.program };
    let (code, len) = crate::utf8::decode(sb, s, sb.len());
    let len = usize::try_from(len).ok()?;
    has_code(prog, class.wide, code).then_some(s + len)
}

/// The same where only the encoding can tell.
#[inline(never)]
fn other_end(reg: &Regex, class: &Class, sb: &[u8], s: usize) -> Option<usize> {
    let prog = Reader { p: &reg.program };
    let (op, p) = match class.wide {
        WORDS => (OP_WORD, 0),
        ASCII_WORDS => (OP_ASCII_WORD, 0),
        ANYTHING => (OP_ANYCHAR_ML, 0),
        INLINE => (OP_ANYCHAR, 0),
        x => (prog.u8(x as usize), x as usize + 1),
    };
    char_step(prog, reg.enc, op, p, sb, s)
}

/// Whether the byte `c` at the start of a character is that character.
#[inline]
fn is_alone<const E: u8>(reg: &Regex, c: u8) -> bool {
    c.is_ascii() && (E != OTHER || reg.enc.is_ascii_compatible())
}

/// The end of the character at `s` if `class` has it.
#[inline]
fn one<const E: u8>(reg: &Regex, class: &Class, sb: &[u8], s: usize) -> Option<usize> {
    let c = *sb.get(s)?;
    if class.bytes.has(c) {
        return Some(char_end::<E>(reg, sb, s));
    }
    if E != BYTES && class.wide != NO_WIDE && !is_alone::<E>(reg, c) { wide_end::<E>(reg, class, sb, s) } else { None }
}

/// The same as `span`, but it stops at the first place after `s` whose bit in
/// `table` is set, and tells whether it did. That for the start of the string is
/// `bit`.
fn reach<const E: u8>(
    reg: &Regex, class: &Class, sb: &[u8], mut s: usize, table: &MatchCacheTable, bit: usize,
) -> (usize, bool) {
    let mut n = 64;
    let first = s + 1;
    if E == OTHER {
        while let Some(end) = one::<E>(reg, class, sb, s) {
            s = end;
            if table.test((bit + s) as i64) {
                return (s, true);
            }
        }
        return (s, false);
    }
    loop {
        let mut stop = sb.len().min(s + n);
        while E == UTF8 && stop > s && sb.get(stop).is_some_and(|c| c & 0xc0 == 0x80) {
            stop -= 1;
        }
        let set = table.first(bit + s.max(first)..bit + stop + 1);
        let limit = set.map_or(stop, |set| set - bit);
        let end = span::<E>(reg, class, sb, s, limit);
        if end < limit || set.is_some() || limit == sb.len() {
            return (end, end == limit && set.is_some());
        }
        (s, n) = (limit, 2 * n);
    }
}

/// Fewer bytes than this are looked at one by one.
const NEAR: usize = 8;

/// The end of the characters of `class` from `s` on, or `limit`.
#[inline]
fn span<const E: u8>(reg: &Regex, class: &Class, sb: &[u8], mut s: usize, limit: usize) -> usize {
    let text = &sb[..limit];
    loop {
        s = if class.ranges.is_empty() || limit - s < NEAR {
            text[s..].iter().position(|&c| !class.bytes.has(c)).map_or(limit, |i| s + i)
        } else {
            class.ranges.find(!class.inside, text, s)
        };
        if s == limit || E == BYTES || class.wide == NO_WIDE || is_alone::<E>(reg, sb[s]) {
            return s;
        }
        match wide_end::<E>(reg, class, sb, s) {
            Some(end) if end < limit => s = end,
            Some(_) => return limit,
            None => return s,
        }
    }
}

/// The last place in `low..=high` where `next` can start, with `after` as the
/// second byte.
#[inline]
fn last_start<const E: u8>(reg: &Regex, next: &Class, after: Option<&Class>, sb: &[u8], low: usize, high: usize) -> Option<usize> {
    if E == OTHER {
        return last_other(reg, next, sb, low, high);
    }
    if high == sb.len() && next.end {
        return Some(high);
    }
    let follows = |i: usize| after.is_none_or(|after| sb.get(i + 1).map_or(after.end, |&c| after.bytes.has(c)));
    let text = &sb[..sb.len().min(high + 1)];
    match text.last() {
        Some(&c) if text.len() > low => {
            // It takes no search to go back by one.
            if next.bytes.has(c) && follows(text.len() - 1) {
                return Some(text.len() - 1);
            }
        }
        _ => return None,
    }
    if next.ranges.is_empty() || text.len() - low <= NEAR {
        return (low..text.len() - 1).rev().find(|&i| next.bytes.has(sb[i]) && follows(i));
    }
    let at = next.ranges.rfind(next.inside, &text[..text.len() - 1], low)?;
    if follows(at) { Some(at) } else { last_pair(next, after?, sb, low, at) }
}

/// The same where only the encoding can tell where the characters are. `low`
/// is the start of one, and `high` is in the last one to look at.
#[inline(never)]
fn last_other(reg: &Regex, next: &Class, sb: &[u8], low: usize, high: usize) -> Option<usize> {
    let mut at = head(reg, sb, low, high);
    while !sb.get(at).map_or(next.end, |&c| next.bytes.has(c)) {
        at = (at > low).then(|| head(reg, sb, low, at - 1))?;
    }
    Some(at)
}

/// The start of the character at `at`, from `low` on, where only the encoding
/// can tell. A byte that does not belong to one is a character.
fn head(reg: &Regex, sb: &[u8], low: usize, at: usize) -> usize {
    let head = reg.enc.left_adjust_char_head(sb, low, at, sb.len());
    if head + reg.enc.enclen(sb, head, sb.len()) <= at { at } else { head }
}

/// The last place in `low..to` with a byte that `next` has and one that `after`
/// has.
#[inline(never)]
fn last_pair(next: &Class, after: &Class, sb: &[u8], low: usize, mut to: usize) -> Option<usize> {
    if !after.ranges.is_empty() {
        let (next, after) = (next.ranges.near::<4>(next.inside), after.ranges.near::<4>(after.inside));
        while to >= low + 8 {
            let hits = next.hits(sb[..to].last_chunk()?) & after.hits(sb[..=to].last_chunk()?);
            if hits != 0 {
                return Some(to - 1 - hits.leading_zeros() as usize / 8);
            }
            to -= 8;
        }
    }
    (low..to).rev().find(|&i| next.bytes.has(sb[i]) && after.bytes.has(sb[i + 1]))
}

/// The end of the match at `s` of a plan that is only `op`. The last one that
/// there can be is `limit`.
#[inline]
pub(crate) fn whole_end(reg: &Regex, plan: &Plan, op: Op, sb: &[u8], s: usize, limit: usize) -> Option<usize> {
    match op {
        Op::Byte(c) => (sb.get(s) == Some(&c)).then_some(s + 1),
        Op::Text { len, at } => {
            let text = Reader { p: &reg.program }.bytes(at as usize, usize::from(len));
            sb[s..].starts_with(text).then_some(s + text.len())
        }
        Op::One(x) if reg.enc.is_utf8() => one::<UTF8>(reg, &plan.classes[usize::from(x)], sb, s),
        Op::One(x) => one::<BYTES>(reg, &plan.classes[usize::from(x)], sb, s),
        Op::Run { class, min, .. } => {
            let class = &plan.classes[usize::from(class)];
            let end = if reg.enc.is_utf8() { span::<UTF8>(reg, class, sb, s, limit) } else { span::<BYTES>(reg, class, sb, s, limit) };
            (min == 0 || end > s).then_some(end)
        }
        _ => None,
    }
}

/// Match at `start` only. `sb` is a valid string. The region is cleared unless there is a match.
#[inline]
pub(crate) fn run(
    reg: &Regex, plan: &Plan, sb: &[u8], start: usize, region: &mut Option<Region<'_>>, work: &mut Work,
    stack: &mut [Entry],
) -> Outcome {
    let utf8 = reg.enc.is_utf8();
    if plan.straight {
        return if utf8 { straight::<UTF8>(reg, plan, sb, start, region, work) } else { straight::<BYTES>(reg, plan, sb, start, region, work) };
    }
    with_groups(reg, plan, region, work, |region, work| {
        if utf8 {
            if plan.few {
                execute::<UTF8, false, true, u32>(reg, plan, sb, start, region, work, stack, None)
            } else {
                execute::<UTF8, false, false, u32>(reg, plan, sb, start, region, work, stack, None)
            }
        } else if plan.few {
            execute::<BYTES, false, true, u32>(reg, plan, sb, start, region, work, stack, None)
        } else {
            execute::<BYTES, false, false, u32>(reg, plan, sb, start, region, work, stack, None)
        }
    })
}

/// The same without a limit. It remembers the failures if that helps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_long(
    reg: &Regex, plan: &Plan, sb: &[u8], start: usize, region: &mut Option<Region<'_>>, work: &mut Work,
    long: &mut Long<'_, '_>,
) -> Outcome {
    with_groups(reg, plan, region, work, |region, work| {
        if work.other {
            execute::<OTHER, true, false, u32>(reg, plan, sb, start, region, work, &mut [], Some(long))
        } else if reg.enc.is_utf8() {
            execute::<UTF8, true, false, u32>(reg, plan, sb, start, region, work, &mut [], Some(long))
        } else {
            execute::<BYTES, true, false, u32>(reg, plan, sb, start, region, work, &mut [], Some(long))
        }
    })
}

/// The same for a string that is too long for that.
pub(crate) fn run_huge(
    reg: &Regex, plan: &Plan, sb: &[u8], start: usize, region: &mut Option<Region<'_>>, work: &mut Work,
    long: &mut Long<'_, '_, usize>,
) -> Outcome {
    with_groups(reg, plan, region, work, |region, work| {
        execute::<OTHER, true, false, usize>(reg, plan, sb, start, region, work, &mut [], Some(long))
    })
}

/// Runs `f` with a region if the plan needs one. It is clear after a mismatch.
#[inline]
fn with_groups(
    reg: &Regex, plan: &Plan, region: &mut Option<Region<'_>>, work: &mut Work,
    f: impl FnOnce(&mut Option<Region<'_>>, &mut Work) -> Outcome,
) -> Outcome {
    if plan.refers && region.is_none() {
        let n = reg.num_mem as usize + 1;
        let (mut few, mut many);
        let places = if n <= GROUPS {
            few = [ONIG_REGION_NOTPOS; 2 * GROUPS];
            &mut few[..2 * n]
        } else {
            many = vec![ONIG_REGION_NOTPOS; 2 * n];
            &mut many[..]
        };
        let (beg, end) = places.split_at_mut(n);
        let r = f(&mut Some(Region { beg, end }), work);
        work.wrote = false;
        return r;
    }
    let r = f(region, work);
    if let (Some(region), Outcome::Mismatch | Outcome::GiveUp | Outcome::Stop(_)) = (region, &r) {
        if work.wrote {
            work.wrote = false;
            region.clear();
        }
    }
    r
}

/// The steps to give up after.
fn most_steps(reg: &Regex, work: &Work) -> usize {
    (4 * reg.alternatives as usize).clamp(work.limit, 16 * work.limit)
}

/// The branch for `text` of a `Switch`, if any. `text` starts with an ASCII
/// character.
#[inline(always)]
fn choose<'a>(table: &'a Table, prog: Reader, text: &[u8]) -> Option<&'a Head> {
    let start = start_of(text);
    let first = table.first[usize::from(text[0] & 127)];
    for h in table.heads.get(usize::from(first)..)? {
        let len = usize::from(h.len);
        if (start ^ h.start) & h.mask == 0 && len <= text.len()
            && (len <= 8 || text[8..].starts_with(prog.bytes(h.at as usize + 8, len - 8)))
        {
            return Some(h);
        }
        if !h.more {
            break;
        }
    }
    None
}

/// The operation after the `Switch` at `pc`, or `NONE`, the `Alt` to go back to,
/// and how far it is to there. The loop of `execute` has no room for this.
#[inline(never)]
fn switch(plan: &Plan, prog: Reader, pc: usize, table: u16, text: &[u8]) -> (u32, u32, u16) {
    if text.first().is_none_or(|c| !c.is_ascii()) {
        return (pc as u32 + 1, NONE, 0);
    }
    choose(&plan.tables[usize::from(table)], prog, text).map_or((NONE, NONE, 0), |head| (head.to, head.also, head.len))
}

/// Whether the anchor `op` matches at `s`.
#[inline(always)]
fn holds<const E: u8>(reg: &Regex, plan: &Plan, op: Op, sb: &[u8], s: usize, gpos: Pos) -> bool {
    let newline = |at: usize| reg.enc.is_mbc_newline(sb, at, sb.len());
    match op {
        Op::BeginLine if E == OTHER => s == 0 || s != sb.len() && newline(head(reg, sb, 0, s - 1)),
        Op::EndLine if E == OTHER => s == sb.len() || newline(s),
        Op::LastLine if E == OTHER => s == sb.len() || newline(s) && char_end::<E>(reg, sb, s) == sb.len(),
        Op::Begin => s == 0,
        Op::BeginLine => s == 0 || (sb[s - 1] == b'\n' && s != sb.len()),
        Op::BeginPosition => s as Pos == gpos,
        Op::EndText => s == sb.len(),
        Op::EndLine => sb.get(s).is_none_or(|&c| c == b'\n'),
        Op::LastLine => matches!(sb[s..], [] | [b'\n']),
        Op::Bound { class, not } => bound::<E>(reg, &plan.classes[usize::from(class)], sb, s) != not,
        _ => unreachable!(),
    }
}

/// Sets the region to the match from `keep` to `s`.
#[inline(always)]
fn set_region(reg: &Regex, region: &mut Option<Region<'_>>, keep: usize, s: usize) {
    if let Some(r) = region {
        for i in 1..=reg.num_mem as usize {
            if r.end[i] == ONIG_REGION_NOTPOS {
                r.beg[i] = ONIG_REGION_NOTPOS;
            }
        }
        r.beg[0] = keep.min(s) as Pos;
        r.end[0] = s as Pos;
    }
}

/// `execute` for a plan that never goes back further than to the last `Alt`
/// where both ways can start, and to what always matches there. So only jumps
/// back and the text that it looks at again have to be counted.
fn straight<const E: u8>(
    reg: &Regex, plan: &Plan, sb: &[u8], start: usize, region: &mut Option<Region<'_>>, work: &mut Work,
) -> Outcome {
    if E == UTF8 && sb.get(start).is_some_and(|c| c & 0xc0 == 0x80) {
        return Outcome::GiveUp;
    }
    let prog = Reader { p: &reg.program };
    let max_steps = most_steps(reg, work);
    let most = if work.limit < MAX_STEPS { LONG_STRIDE } else { STRIDE };
    let class = |i: u8| &plan.classes[usize::from(i)];
    let starts = |i: u8, s: usize| sb.get(s).map_or(class(i).end, |&c| class(i).bytes.has(c));
    let (mut p, mut s) = (0, start);
    let (mut lead, mut jumps, mut again) = (start, 0, 0);
    let mut saved = (NONE, 0);
    let mut wrote = false;
    let outcome = 'run: loop {
        'fail: {
            loop {
                let pc = p;
                p += 1;
                let to = match plan.ops[pc] {
                    Op::End => {
                        set_region(reg, region, start, s);
                        break 'run Outcome::Match(s);
                    }
                    Op::Byte(c) => {
                        if sb.get(s) != Some(&c) {
                            break 'fail;
                        }
                        s += 1;
                        continue;
                    }
                    Op::Text { len, at } => {
                        let text = prog.bytes(at as usize, usize::from(len));
                        if !sb[s..].starts_with(text) {
                            break 'fail;
                        }
                        s += text.len();
                        continue;
                    }
                    Op::One(x) => {
                        let Some(end) = one::<E>(reg, class(x), sb, s) else { break 'fail };
                        s = end;
                        continue;
                    }
                    op @ (Op::Run { .. } | Op::Group { .. } | Op::Times { .. } | Op::Skip { .. }) => {
                        let (x, min, max) = match op {
                            Op::Run { class, min, .. } | Op::Group { class, min, .. } => (class, min.into(), NO_MAX),
                            Op::Times { class, min, max, .. } => (class, min, max),
                            Op::Skip { only, .. } => (only, 0, NO_MAX),
                            _ => unreachable!(),
                        };
                        let stop = if sb.len() - s <= max_steps * STRIDE {
                            sb.len()
                        } else {
                            sb.len().min(s + max_steps * class(x).stride().min(most))
                        };
                        let end = if max == NO_MAX && min <= 1 {
                            span::<E>(reg, class(x), sb, s, stop)
                        } else {
                            let (mut end, mut n) = (s, 0);
                            while end < stop && (n < max || max == NO_MAX) {
                                let Some(next) = one::<E>(reg, class(x), sb, end) else { break };
                                end = next;
                                n = n.saturating_add(1);
                            }
                            if n < min && (end < stop || stop == sb.len()) {
                                break 'fail;
                            }
                            end
                        };
                        if end >= stop && stop < sb.len() {
                                            break 'run Outcome::GiveUp;
                        }
                        let run = pc + usize::from(matches!(op, Op::Group { .. }));
                        if run == plan.lead as usize && (s == start || plan.second && s == char_end::<E>(reg, sb, start)) {
                            lead = end;
                        }
                        if min > 0 && end == s {
                            break 'fail;
                        }
                        if let Op::Group { group, .. } = op {
                            if let Some(r) = region {
                                (r.beg[usize::from(group)], r.end[usize::from(group)]) = (s as Pos, end as Pos);
                                wrote = true;
                            }
                            p += 2;
                        }
                        s = end;
                        continue;
                    }
                    Op::Switch(table) => {
                        if sb.get(s).is_none_or(|c| !c.is_ascii()) {
                            continue;
                        }
                        let Some(head) = choose(&plan.tables[usize::from(table)], prog, &sb[s..]) else { break 'fail };
                        s += usize::from(head.len);
                        head.to
                    }
                    Op::Alt { here, there, to } => {
                        if starts(here, s) {
                            if starts(there, s) {
                                saved = (to, s);
                            }
                            continue;
                        }
                        if !starts(there, s) {
                            break 'fail;
                        }
                        to
                    }
                    Op::Jump(to) => to,
                    Op::Open { group, .. } => {
                        if let Some(r) = region {
                            r.beg[usize::from(group)] = s as Pos;
                            r.end[usize::from(group)] = ONIG_REGION_NOTPOS;
                            wrote = true;
                        }
                        continue;
                    }
                    Op::Close { group, .. } => {
                        if let Some(r) = region {
                            r.end[usize::from(group)] = s as Pos;
                            wrote = true;
                        }
                        continue;
                    }
                    Op::Fail => break 'fail,
                    op => {
                        if !holds::<E>(reg, plan, op, sb, s, work.gpos) {
                            break 'fail;
                        }
                        continue;
                    }
                };
                p = to as usize;
                jumps += 1;
                if jumps > max_steps {
                            break 'run Outcome::GiveUp;
                }
            }
        }
        if saved.0 == NONE {
            break Outcome::Mismatch;
        }
        again += s - saved.1;
        jumps += (s - saved.1) / STRIDE;
        (p, s) = (saved.0 as usize, saved.1);
        saved.0 = NONE;
    };
    if wrote && !matches!(outcome, Outcome::Match(_)) {
        if let Some(region) = region {
            region.clear();
        }
    }
    work.lead = lead;
    work.steps += 1 + jumps + (s - start) / STRIDE;
    work.fails += 1 + jumps + again + (s - start);
    outcome
}

#[allow(clippy::too_many_arguments)]
fn execute<const E: u8, const LONG: bool, const FEW: bool, P: Offset>(
    reg: &Regex, plan: &Plan, sb: &[u8], start: usize, region: &mut Option<Region<'_>>, work: &mut Work,
    stack: &mut [Entry<P>], mut long: Option<&mut Long<'_, '_, P>>,
) -> Outcome {
    if sb.len() > P::MAX || (E == UTF8 && sb.get(start).is_some_and(|c| c & 0xc0 == 0x80)) {
        return Outcome::GiveUp;
    }
    let prog = Reader { p: &reg.program };
    let max_steps = if LONG { STEPS } else { most_steps(reg, work) };
    // A limit is for how many bytes to look at again, but not a first one.
    let most = if LONG || work.limit < MAX_STEPS { LONG_STRIDE } else { STRIDE };
    let from = if LONG { long.as_ref().map_or(0, |long| long.from) } else { 0 };
    let memo = if LONG && from == 0 { plan.memo() } else { None };
    let class = |i: u8| &plan.classes[usize::from(i)];
    let second = |i: u8| if i == KEEP { None } else { Some(class(i)) };
    let starts = |i: u8, s: usize| sb.get(s).map_or(class(i).end, |&c| class(i).bytes.has(c));
    work.lead = start;
    let mut sp = 0;
    let mut p = from;
    let mut s = start;
    let mut steps = if LONG { long.as_ref().map_or(0, |long| *long.steps) } else { 0 };
    let mut fails = 0;
    let kept = if LONG && from > 0 { long.as_ref().map_or(vec![], |long| long.kept.to_vec()) } else { vec![] };
    let stores = if !LONG || from == 0 { 0 } else { kept.chunks(KEPT).filter(|kept| kept[0] != P::NONE).map(|kept| kept[2].at() + 1).max().unwrap_or(0) };
    let (mut counts, mut marks) = ([0; COUNTS], [P::NONE; MARKS]);
    let (mut more_counts, mut more_marks);
    let (counts, marks) = if FEW {
        (&mut [][..], &mut [][..])
    } else if usize::from(plan.counts) <= COUNTS && usize::from(plan.marks) <= MARKS {
        (&mut counts[..], &mut marks[..])
    } else {
        (more_counts, more_marks) = (vec![0; plan.counts.into()], vec![P::NONE; plan.marks.into()]);
        (&mut more_counts[..], &mut more_marks[..])
    };
    let exact = |fails: usize| memo.is_none_or(|memo| memo.refers) || is_exact(fails, sb);
    let mut state = State { exact: !LONG || long.as_ref().is_some_and(|long| exact(*long.fails)), keep: start, counts, marks, frames: Frames::new(), stores, kept, level: if LONG { long.as_ref().map_or(0, |long| long.level) } else { 0 } };
    let mut own = if LONG { long.as_deref_mut().map_or(vec![], |long| std::mem::take(long.stack)) } else { vec![] };
    let mut stack = if LONG { &mut own[..] } else { stack };

    // The bit for the point at `$pc` and the place `$s`, if it has one and the
    // failures are remembered.
    macro_rules! table {
        () => {
            long.as_deref_mut().and_then(|long| Some((long.table.as_mut()?, memo?)))
        };
    }
    // The end of the characters of `$class` from `$s` on in the loop at `$pc`,
    // and whether it is one of the failures. The places from `$low` on are in
    // that loop.
    macro_rules! reach {
        ($fail:lifetime, $e:expr, $pc:expr, $class:expr, $s:expr) => {
            reach!($fail, $e, $pc, $class, $s, $s)
        };
        ($fail:lifetime, $e:expr, $pc:expr, $class:expr, $s:expr, $low:expr) => {{
            let (end, known) = match table!() {
                Some((table, memo)) => memo.reach::<$e, P>(reg, $class, sb, $pc, $s, &state, table),
                None => (span::<$e>(reg, $class, sb, $s, sb.len()), Known::Nothing),
            };
            if let (Known::Ends, Some(memo)) = (known, memo) {
                push!(Entry::Looped { pc: U24::new($pc), min: P::new($low), max: P::new(end) });
                ended!($fail, memo.points[$pc].end);
            }
            (end, matches!(known, Known::Fails))
        }};
    }
    // Goes to the end of the lookaround at `$end`. The match fails after an
    // atomic group.
    macro_rules! ended {
        ($fail:lifetime, $end:expr) => {{
            p = $end as usize;
            if plan.ops[p] != Op::Cut {
                continue;
            }
            cut_atomic!();
            break $fail;
        }};
    }
    macro_rules! cut_atomic {
        () => {{
            let from = stack[..sp].iter().rposition(|e| matches!(e, Entry::Atomic)).expect("no atomic group");
            let tried = LONG && table!().is_some() && from < long.as_ref().map_or(0, |long| long.most / 2);
            sp = cut(stack, from, sp, tried);
        }};
    }
    macro_rules! late {
        () => {
            finish!(Outcome::GiveUp)
        };
    }

    macro_rules! finish {
        ($outcome:expr) => {{
            if LONG {
                if let Some(long) = &mut long {
                    *long.stack = own;
                    *long.steps = steps;
                    *long.fails += fails;
                }
            } else {
                work.steps += steps;
                work.fails += fails;
            }
            return $outcome;
        }};
    }
    macro_rules! enter {
        ($e:expr) => {{
            if state.frames.is_full() {
                if let Err(code) = state.frames.grow(long.as_ref().map_or(usize::MAX, |long| long.most)) {
                    finish!(Outcome::Stop(code));
                }
            }
            state.frames.push(P::new($e));
            if sp > 0 {
                push!(Entry::Pushed);
            }
        }};
    }
    macro_rules! leave {
        () => {{
            let frame = state.frames.pop().expect("no frame");
            if sp > 0 {
                push!(Entry::Popped(frame));
            }
            frame
        }};
    }
    macro_rules! push {
        ($e:expr) => {{
            let Some(place) = stack.get_mut(sp) else {
                work.full = true;
                finish!(Outcome::GiveUp)
            };
            *place = $e;
            sp += 1;
        }};
    }

    // Remembers the places from `$low` to `$end` once the loop at `$pc` fails.
    macro_rules! push_loop {
        ($pc:expr, $low:expr, $end:expr) => {
            if table!().is_some_and(|(_, memo)| memo.points[$pc].number > 0) {
                push!(Entry::Looped { pc: U24::new($pc), min: P::new($low), max: P::new($end) });
            }
        };
    }
    // Puts off the places from `$low` to before `$at`, where the loop at `$pc`
    // stops.
    macro_rules! push_run {
        ($pc:expr, $low:expr, $at:expr) => {
            if $at > $low {
                push!(Entry::Run { pc: U24::new($pc), min: P::new($low), max: P::new($at - 1) });
            } else if LONG && sp > 0 && matches!(stack[sp - 1], Entry::Looped { pc, .. } if usize::from(pc) == $pc) {
                push!(Entry::Stopped(P::new($at)));
            }
        };
    }
    // Takes what was tried in the lookaround from `$from` on as a success.
    macro_rules! succeed {
        ($from:expr) => {
            if let Some((table, memo)) = table!() {
                if let Err(code) = memo.succeed(&stack[$from + 1..sp], sb, &mut state, table) {
                    finish!(Outcome::Stop(code as isize));
                }
            }
        };
    }

    // Without the rare operations, those between two of these are in a row. So
    // they are counted here, and take no longer than the program.
    let mut from = 0;
    macro_rules! jump {
        ($to:expr) => {{
            if FEW {
                steps += p - from;
                if steps > max_steps {
                    late!();
                }
                from = $to as usize;
            }
            p = $to as usize;
        }};
    }

    loop {
        'fail: {
            loop {
                steps += usize::from(!FEW);
                if !FEW && steps > max_steps {
                    let Some(long) = &mut long else { late!() };
                    if let Err(code) = (long.advance)(steps) {
                        finish!(Outcome::Stop(code));
                    }
                    // It can get far from one place after another without a
                    // failure on the way. To look at each byte once takes no
                    // more steps for it than there are operations.
                    *long.fails += fails.max(8 * steps / (8 + plan.ops.len()));
                    if state.exact && !exact(*long.fails) {
                        state.exact = false;
                        if let Some(memo) = memo {
                            memo.forget(&mut stack[..sp]);
                        }
                    }
                    (steps, fails) = (0, 0);
                    if let Some(memo) = memo.filter(|memo| memo.len > 0 && long.table.is_none() && *long.fails / 8 > sb.len()) {
                        match MatchCacheTable::new(memo.len * (sb.len() + 1)) {
                            Ok(table) => *long.table = Some(table),
                            Err(code) => finish!(Outcome::Stop(code as isize)),
                        }
                    }
                }
                let pc = p;
                p += 1;
                if LONG {
                    if stack.len() - sp < ROOM {
                        if let Err(code) = grow(&mut own, long.as_ref().map_or(0, |long| long.most)) {
                            finish!(Outcome::Stop(code));
                        }
                        stack = &mut own;
                    }
                    if let Some((table, memo)) = table!() {
                        if let Some(bit) = memo.bit(pc, &state, sb, s).filter(|_| !is_loop(plan.ops[pc])) {
                            if table.test(bit as i64) {
                                break 'fail;
                            }
                            push!(Entry::Tried { pc: U24::new(pc), s: P::new(s) });
                            if memo.good(pc, sb).is_some_and(|good| table.test((bit + good) as i64)) {
                                ended!('fail, memo.points[pc].end);
                            }
                        }
                    }
                }
                match plan.ops[pc] {
                    Op::End => {
                        // A look-behind can take fewer characters than it goes
                        // back, as more than one can fold to a string.
                        if s < start {
                            finish!(Outcome::Mismatch);
                        }
                        set_region(reg, region, state.keep, s);
                        finish!(Outcome::Match(s));
                    }
                    Op::Byte(c) => {
                        if sb.get(s) != Some(&c) {
                            break 'fail;
                        }
                        s += 1;
                    }
                    Op::Text { len, at } => {
                        let text = prog.bytes(at as usize, usize::from(len));
                        if !sb[s..].starts_with(text) {
                            break 'fail;
                        }
                        s += text.len();
                    }
                    Op::Fold { one, len, at } if !FEW => {
                        let pat = prog.bytes(at as usize, usize::from(len));
                        let text = &sb[s..sb.len().min(s + pat.len())];
                        if text.is_ascii() {
                            if !text.eq_ignore_ascii_case(pat) {
                                break 'fail;
                            }
                            s += pat.len();
                        } else {
                            let Some(next) = fold_end::<E>(reg, pat, one, sb, s) else { break 'fail };
                            s = next;
                        }
                    }
                    Op::WideFold { len, at } if !FEW => {
                        let pat = prog.bytes(at as usize, usize::from(len));
                        if sb.get(s).is_none_or(|&c| is_alone::<E>(reg, c) && !c.eq_ignore_ascii_case(&pat[0])) {
                            break 'fail;
                        }
                        let Some(next) = fold_end::<E>(reg, pat, false, sb, s) else { break 'fail };
                        s = next;
                    }
                    Op::One(x) => {
                        let Some(end) = self::one::<E>(reg, class(x), sb, s) else { break 'fail };
                        s = end;
                    }
                    Op::Single(x) if !FEW => {
                        let Some(end) = char_step(prog, reg.enc, prog.u8(x as usize), x as usize + 1, sb, s) else { break 'fail };
                        s = end;
                    }
                    Op::Run { class: x, min, next, after } if LONG => {
                        let low = if min > 0 {
                            let Some(low) = self::one::<E>(reg, class(x), sb, s) else { break 'fail };
                            low
                        } else {
                            s
                        };
                        let (mut end, known) = reach!('fail, E, pc, class(x), low);
                        steps += (end - s) / class(x).stride();
                        fails += end - s;
                        if E != OTHER && pc == plan.lead as usize && (s == start || plan.second && s == char_end::<E>(reg, sb, start)) {
                            work.lead = end;
                        }
                        if known && end == low {
                            break 'fail;
                        }
                        push_loop!(pc, low, end);
                        if next == KEEP {
                            if known {
                                break 'fail;
                            }
                            s = end;
                            continue;
                        }
                        end -= usize::from(known);
                        let Some(at) = last_start::<E>(reg, class(next), second(after), sb, low, end) else { break 'fail };
                        push_run!(pc, low, at);

                        s = at;
                    }
                    Op::Run { class: x, min, next, after } => {
                        let stride = class(x).stride().min(most);
                        let stop = sb.len().min(s + (max_steps + 1).saturating_sub(steps) * stride);
                        let end = span::<E>(reg, class(x), sb, s, stop);
                        if end == stop && stop < sb.len() {
                            late!();
                        }
                        steps += (end - s) / stride;
                        fails += end - s;
                        if E != OTHER && pc == plan.lead as usize && (s == start || plan.second && s == char_end::<E>(reg, sb, start)) {
                            work.lead = end;
                        }
                        if min > 0 && end == s {
                            break 'fail;
                        }
                        if next == KEEP {
                            s = end;
                            continue;
                        }
                        let low = if min > 0 { char_end::<E>(reg, sb, s) } else { s };
                        let Some(at) = last_start::<E>(reg, class(next), second(after), sb, low, end) else { break 'fail };
                        push_run!(pc, low, at);

                        s = at;
                    }
                    Op::Group { undo, class: x, min, group } if !LONG => {
                        let stride = class(x).stride().min(most);
                        let stop = sb.len().min(s + (max_steps + 1).saturating_sub(steps) * stride);
                        let end = span::<E>(reg, class(x), sb, s, stop);
                        if end == stop && stop < sb.len() {
                            late!();
                        }
                        steps += (end - s) / stride;
                        fails += end - s;
                        if E != OTHER && pc + 1 == plan.lead as usize && (s == start || plan.second && s == char_end::<E>(reg, sb, start)) {
                            work.lead = end;
                        }
                        if min > 0 && end == s {
                            break 'fail;
                        }
                        if let Some(r) = region {
                            let i = usize::from(group);
                            if undo && sp > 0 {
                                push!(Entry::Start { group, beg: P::new(r.beg[i] as usize), end: P::new(r.end[i] as usize) });
                            }
                            (r.beg[i], r.end[i]) = (s as Pos, end as Pos);
                            work.wrote = true;
                        }
                        s = end;
                        p += 2;
                    }
                    Op::Times { class: x, next, after, min, max: NO_MAX } if LONG => {
                        let mut low = s;
                        for _ in 0..min {
                            let Some(end) = self::one::<E>(reg, class(x), sb, low) else { break 'fail };
                            low = end;
                        }
                        let (mut end, known) = reach!('fail, E, pc, class(x), low);
                        steps += usize::from(min) / STRIDE + (end - low) / class(x).stride();
                        fails += end - s;
                        if E != OTHER && pc == plan.lead as usize && (s == start || plan.second && s == char_end::<E>(reg, sb, start)) {
                            work.lead = end;
                        }
                        if known && end == low {
                            break 'fail;
                        }
                        push_loop!(pc, low, end);
                        if next == KEEP {
                            if known {
                                break 'fail;
                            }
                            s = end;
                            continue;
                        }
                        end -= usize::from(known);
                        let Some(at) = last_start::<E>(reg, class(next), second(after), sb, low, end) else { break 'fail };
                        push_run!(pc, low, at);

                        s = at;
                    }
                    Op::Times { class: x, next, after, min, max } => {
                        let min = usize::from(min);
                        let max = if max == NO_MAX { usize::MAX } else { usize::from(max) };
                        let left = if LONG { usize::MAX } else { (max_steps + 1).saturating_sub(steps) * STRIDE };
                        let (mut end, mut low, mut n) = (s, s, 0);
                        while n < max.min(left) {
                            let Some(next) = self::one::<E>(reg, class(x), sb, end) else { break };
                            end = next;
                            n += 1;
                            if n == min {
                                low = end;
                            }
                        }
                        if n == left && left < max {
                            late!();
                        }
                        steps += n / STRIDE;
                        fails += n;
                        if E != OTHER && pc == plan.lead as usize && (s == start || plan.second && s == char_end::<E>(reg, sb, start)) {
                            work.lead = end;
                        }
                        if n < min {
                            break 'fail;
                        }
                        if next == KEEP {
                            s = end;
                            continue;
                        }
                        let Some(at) = last_start::<E>(reg, class(next), second(after), sb, low, end) else { break 'fail };
                        push_run!(pc, low, at);

                        s = at;
                    }
                    Op::Lazy { class: x, next, skip } => {
                        let stride = class(skip).stride().min(most);
                        let stop = if LONG { sb.len() } else { sb.len().min(s + (max_steps + 1).saturating_sub(steps) * stride) };
                        let (end, known) = if LONG {
                            reach!('fail, E, pc, class(skip), s)
                        } else {
                            (span::<E>(reg, class(skip), sb, s, stop), false)
                        };
                        if end == stop && stop < sb.len() {
                            late!();
                        }
                        steps += (end - s) / stride;
                        fails += end - s;
                        if LONG {
                            if known && end == s {
                                break 'fail;
                            }
                            push_loop!(pc, s, end);
                            if known {
                                break 'fail;
                            }
                        }
                        s = end;
                        let more = self::one::<E>(reg, class(x), sb, s);
                        if starts(next, s) {
                            if let Some(more) = more {
                                push!(Entry::Alt { pc: U24::new(pc), s: P::new(more) });
                            }
                        } else {
                            let Some(more) = more else { break 'fail };
                            s = more;
                            jump!(pc as u32);
                        }
                    }
                    op @ (Op::Skip { only, shared, .. } | Op::SkipLast { only, shared, .. }) => {
                        let last = matches!(op, Op::SkipLast { .. });
                        let stride = class(only).stride().min(most);
                        let stop = if LONG { sb.len() } else { sb.len().min(s + (max_steps + 1).saturating_sub(steps) * stride) };
                        let (mid, mut known) = if LONG {
                            reach!('fail, BYTES, pc, class(only), s)
                        } else {
                            (span::<BYTES>(reg, class(only), sb, s, stop), false)
                        };
                        let mut end = mid;
                        if shared != KEEP && !known {
                            (end, known) = if LONG {
                                reach!('fail, BYTES, pc, class(shared), mid, s)
                            } else {
                                (span::<BYTES>(reg, class(shared), sb, mid, stop), false)
                            };
                        }
                        if end == stop && stop < sb.len() {
                            late!();
                        }
                        steps += (end - s) / stride;
                        fails += end - s;
                        if LONG {
                            if known && end == s {
                                break 'fail;
                            }
                            push_loop!(pc, s, end);
                        }
                        if shared != KEEP {
                            push_run!(pc, mid, end);
                        }
                        if known {
                            break 'fail;
                        }
                        s = if last && end > s && region.is_some() { back::<E>(reg, sb, end, 1).unwrap_or(s) } else { end };
                    }
                    Op::Switch(table) => {
                        let (to, also, len) = switch(plan, prog, pc, table, &sb[s..]);
                        if to == NONE {
                            break 'fail;
                        }
                        if also != NONE {
                            push!(Entry::Alt { pc: U24::new(also as usize), s: P::new(s) });
                        }
                        s += usize::from(len);
                        jump!(to);
                    }
                    Op::Alt { here, there, to } => {
                        if !starts(here, s) {
                            if !starts(there, s) {
                                break 'fail;
                            }
                            fails += 1;
                            jump!(to);
                        } else if starts(there, s) {
                            push!(Entry::Alt { pc: U24::new(to as usize), s: P::new(s) });
                        }
                    }
                    Op::Jump(to) => jump!(to),
                    Op::Open { undo, group } | Op::Group { undo, group, .. } => {
                        if let Some(r) = region {
                            let i = usize::from(group);
                            if undo && sp > 0 {
                                push!(Entry::Start { group, beg: P::new(r.beg[i] as usize), end: P::new(r.end[i] as usize) });
                            }
                            r.beg[i] = s as Pos;
                            r.end[i] = ONIG_REGION_NOTPOS;
                            work.wrote = true;
                        }
                    }
                    Op::Close { undo, group } => {
                        if let Some(r) = region {
                            let i = usize::from(group);
                            if undo && sp > 0 {
                                push!(Entry::End { group, end: P::new(r.end[i] as usize) });
                            }
                            r.end[i] = s as Pos;
                            work.wrote = true;
                        }
                    }
                    Op::Atomic if !FEW => push!(Entry::Atomic),
                    Op::Cut if !FEW => cut_atomic!(),
                    Op::Look if !FEW => push!(Entry::Look { s: P::new(s) }),
                    Op::Back if !FEW => {
                        for from in (0..sp).rev() {
                            if let Entry::Look { s: at } = stack[from] {
                                succeed!(from);
                                s = at.at();
                                sp = cut(stack, from, sp, false);
                                break;
                            }
                        }
                    }
                    Op::Not(to) if !FEW => push!(Entry::Not { pc: U24::new(to as usize), s: P::new(s) }),
                    Op::NotEnd if !FEW => {
                        if LONG {
                            let from = stack[..sp].iter().rposition(|e| matches!(e, Entry::Not { .. })).expect("no lookaround");
                            succeed!(from);
                        }
                        loop {
                            sp -= 1;
                            if matches!(stack[sp], Entry::Not { .. }) {
                                break;
                            }
                            undo(stack[sp], region, &mut state);
                        }
                        break 'fail;
                    }
                    Op::Behind(n) if !FEW => {
                        let Some(at) = back::<E>(reg, sb, s, n as usize) else { break 'fail };
                        s = at;
                    }
                    Op::NotBehind { n, to } if !FEW => match back::<E>(reg, sb, s, n.into()) {
                        Some(at) => {
                            push!(Entry::Not { pc: U24::new(to as usize), s: P::new(s) });
                            s = at;
                        }
                        None => p = to as usize,
                    },
                    Op::Fail => break 'fail,
                    Op::Keep if !FEW => {
                        if region.is_some() {
                            if sp > 0 {
                                push!(Entry::Keep(P::new(state.keep)));
                            }
                            state.keep = s.max(start);
                        }
                    }
                    Op::Ref { fold, group } if !FEW => {
                        let Some(next) = same::<E>(reg, sb, s, region, group, fold, &mut steps) else { break 'fail };
                        s = next;
                    }
                    Op::RefAt { fold, slot, level } if !FEW => {
                        let level = state.level.checked_add_signed(level as isize);
                        let at = level.map(|level| KEPT * (level * plan.slots as usize + usize::from(slot)));
                        let Some(&[beg, end]) = at.and_then(|at| state.kept.get(at..)?.first_chunk()) else { break 'fail };
                        if beg == P::NONE {
                            break 'fail;
                        }
                        let Some(next) = same_as::<E>(reg, sb, s, beg.at()..end.at(), fold, &mut steps) else { break 'fail };
                        s = next;
                    }
                    Op::Refs(n) if !FEW => {
                        let refs = &plan.ops[p..p + usize::from(n)];
                        p += refs.len();
                        let next = refs.iter().find_map(|op| {
                            let Op::Ref { fold, group } = *op else { return None };
                            same::<E>(reg, sb, s, region, group, fold, &mut steps)
                        });
                        let Some(next) = next else { break 'fail };
                        s = next;
                    }
                    Op::Has { group, not } if !FEW => {
                        let Some(r) = region else { finish!(Outcome::GiveUp) };
                        let i = usize::from(group);
                        if (r.beg[i] != ONIG_REGION_NOTPOS && r.end[i] != ONIG_REGION_NOTPOS) == not {
                            break 'fail;
                        }
                    }
                    Op::Mark { id, groups } if !FEW => {
                        let old = std::mem::replace(&mut state.marks[usize::from(id)], P::new(s));
                        // Nothing can go back to what is between two of them.
                        let at = U24::new(p - 1);
                        if groups && sp == 0 || sp > 0 && !matches!(stack[sp - 1], Entry::Mark { at: last, .. } if last == at) {
                            push!(Entry::Mark { id, at, s: old });
                        }
                    }
                    Op::Same { id, groups, to } if !FEW => {
                        // There may have to be more times, which need not be empty.
                        let more = matches!(plan.ops[p], Op::Again { id, of, .. } if state.counts[usize::from(id)] + 1 < plan.bounds[of as usize].0);
                        if state.marks[usize::from(id)].at() == s && !more
                            && groups.is_none_or(|limited| !state.exact && !limited || settled(&stack[..sp], id, s, region, &mut steps))
                        {
                            p = to as usize;
                        }
                    }
                    Op::Count(id) if !FEW => {
                        let n = std::mem::take(&mut state.counts[usize::from(id)]);
                        if sp > 0 {
                            push!(Entry::Count { id, n });
                        }
                    }
                    Op::Again { lazy, id, of } if !FEW => {
                        let i = usize::from(id);
                        if sp > 0 && !matches!(stack[sp - 1], Entry::Count { id: old, .. } if old == id) {
                            push!(Entry::Count { id, n: state.counts[i] });
                        }
                        let n = (state.counts[i] + 1).min(u32::MAX - 1);
                        state.counts[i] = n;
                        let (min, max) = plan.bounds[of as usize];
                        if n >= max {
                            p += 2;
                        } else if n < min {
                            if let Op::Alt { to, .. } | Op::Jump(to) = plan.ops[p + usize::from(!lazy)] {
                                p = to as usize;
                            }
                        }
                    }
                    Op::Call(to) if !FEW => {
                        enter!(p);
                        p = to as usize;
                    }
                    Op::Return if !FEW => p = leave!().at(),
                    Op::Save(id) if !FEW => match id.checked_sub(LEVELS) {
                        None => enter!(state.counts[id as usize] as usize),
                        Some(i) => {
                            let s = state.marks[i as usize];
                            if sp > 0 {
                                push!(Entry::Place { id: i as u16, s });
                            }
                            enter!(s.at());
                        }
                    },
                    Op::Load(id) if !FEW => {
                        let old = leave!();
                        match id.checked_sub(LEVELS) {
                            None => {
                                let n = std::mem::replace(&mut state.counts[id as usize], old.at() as u32);
                                if sp > 0 {
                                    push!(Entry::Count { id: id as u16, n });
                                }
                            }
                            Some(i) => {
                                let s = std::mem::replace(&mut state.marks[i as usize], old);
                                if sp > 0 {
                                    push!(Entry::Place { id: i as u16, s });
                                }
                            }
                        }
                    }
                    Op::Enter(group) if !FEW => {
                        if let Some(r) = region {
                            let i = usize::from(group);
                            if sp > 0 {
                                push!(Entry::Start { group, beg: P::new(r.beg[i] as usize), end: P::new(r.end[i] as usize) });
                            }
                            r.beg[i] = s as Pos;
                            r.end[i] = ONIG_REGION_NOTPOS;
                            work.wrote = true;
                        }
                        enter!(s);
                    }
                    Op::Leave(group) if !FEW => {
                        let beg = leave!();
                        if let Some(r) = region {
                            let i = usize::from(group);
                            if sp > 0 {
                                push!(Entry::Start { group, beg: P::new(r.beg[i] as usize), end: P::new(r.end[i] as usize) });
                            }
                            r.beg[i] = beg.pos();
                            r.end[i] = s as Pos;
                        }
                    }
                    Op::Deeper(deeper) if !FEW => {
                        state.level = if deeper { state.level + 1 } else { state.level - 1 };
                        if sp > 0 {
                            push!(Entry::Deeper(deeper));
                        }
                    }
                    Op::Nest if !FEW => enter!(state.stores),
                    Op::Store { slot, shared, group } if !FEW => {
                        let since = if shared { leave!().at() } else { 0 };
                        let Some(r) = region else { finish!(Outcome::GiveUp) };
                        let at = KEPT * (state.level * plan.slots as usize + usize::from(slot));
                        if state.kept.len() < at + KEPT {
                            if state.kept.try_reserve(at + KEPT - state.kept.len()).is_err() {
                                finish!(Outcome::Stop(ONIGERR_MEMORY as isize));
                            }
                            state.kept.resize(at + KEPT, P::NONE);
                        }
                        if shared && state.kept[at] != P::NONE && state.kept[at + 2].at() >= since {
                            continue;
                        }
                        state.stores += 1;
                        for (at, new) in [(at, r.beg[usize::from(group)] as usize), (at + 1, s), (at + 2, state.stores - 1)] {
                            let old = std::mem::replace(&mut state.kept[at], P::new(new));
                            if sp > 0 {
                                push!(Entry::Kept { at: at as u32, old });
                            }
                        }
                    }
                    Op::Absent { head, to } if !FEW => {
                        let Some(long) = long.as_deref_mut() else { late!() };
                        let mut inner = Work { other: work.other, ..Work::new(work.gpos, work.limit) };
                        let mut long = Long {
                            table: &mut None, fails: &mut 0, steps: &mut steps, advance: &mut *long.advance, stack: &mut vec![], most: long.most,
                            from: p, level: state.level, kept: &state.kept, near: usize::MAX,
                        };
                        let last = match without::<E, P>(reg, plan, sb, s, region, &mut inner, class(head), to as usize, &mut long) {
                            Ok(last) => last,
                            Err(outcome) => finish!(outcome),
                        };
                        let Some(mut at) = last else { break 'fail };
                        p = (to as usize) + 1;
                        if let Op::Until { next, after } = plan.ops[to as usize] {
                            if next != KEEP {
                                let Some(last) = last_start::<E>(reg, class(next), second(after), sb, s, at) else { break 'fail };
                                if last > s {
                                    push!(Entry::Run { pc: U24::new(to as usize), min: P::new(s), max: P::new(last - 1) });
                                }
                                at = last;
                            }
                        }
                        s = at;
                    }
                    // Another way may end before this.
                    Op::AbsentEnd if LONG => {
                        if let Some(long) = long.as_deref_mut() {
                            long.near = long.near.min(s);
                        }
                        if s == start {
                            finish!(Outcome::Mismatch);
                        }
                        break 'fail;
                    }
                    op => {
                        if !holds::<E>(reg, plan, op, sb, s, work.gpos) {
                            break 'fail;
                        }
                    }
                }
            }
        }
        fails += 1;
        if FEW {
            steps += p - from;
            if steps > max_steps {
                late!();
            }
        }
        loop {
            if sp == 0 {
                finish!(Outcome::Mismatch);
            }
            sp -= 1;
            match stack[sp] {
                Entry::Alt { pc, s: at } | Entry::Not { pc, s: at } => {
                    p = usize::from(pc);
                    s = at.at();
                    break;
                }
                Entry::Run { pc, min, max } => {
                    let (exit, next, after) = match plan.ops[usize::from(pc)] {
                        Op::Run { next, after, .. } | Op::Times { next, after, .. } => (usize::from(pc) + 1, next, after),
                        Op::Skip { next, to, .. } | Op::SkipLast { next, to, .. } => (to as usize, next, KEEP),
                        Op::Until { next, after } => (usize::from(pc) + 1, next, after),
                        _ => unreachable!(),
                    };
                    if let (false, Op::Ref { group, .. }, Some(r)) = (FEW, plan.ops[exit], &region) {
                        // It matches nowhere.
                        if r.end[usize::from(group)] == ONIG_REGION_NOTPOS {
                            continue;
                        }
                    }
                    let at = last_start::<E>(reg, class(next), second(after), sb, min.at(), max.at());
                    steps += (max.at() - at.unwrap_or(min.at())) / STRIDE;
                    if let Some(at) = at {
                        if at > min.at() {
                            stack[sp] = Entry::Run { pc, min, max: P::new(at - 1) };
                            sp += 1;
                        } else if LONG && sp > 0 && matches!(stack[sp - 1], Entry::Looped { pc: of, .. } if of == pc) {
                            stack[sp] = Entry::Stopped(min);
                            sp += 1;
                        }
                        s = at;
                        p = exit;
                        break;
                    }
                }
                Entry::Tried { pc, s } if LONG => {
                    if let Some((table, memo)) = table!() {
                        if let Err(code) = memo.set(table, pc.into(), &state, sb, s.at()..=s.at(), 0) {
                            finish!(Outcome::Stop(code as isize));
                        }
                    }
                }
                entry @ (Entry::Looped { pc, min, max } | Entry::Passed { pc, min, max } | Entry::Failed { pc, min, max }) if LONG => {
                    if let Some((table, memo)) = table!() {
                        let more = if matches!(entry, Entry::Passed { .. }) { memo.good(pc.into(), sb).unwrap_or(0) } else { 0 };
                        if let Err(code) = memo.set(table, pc.into(), &state, sb, min.at()..=max.at(), more) {
                            finish!(Outcome::Stop(code as isize));
                        }
                    }
                }
                entry if FEW => undo_group(entry, region),
                entry => undo(entry, region, &mut state),
            }
        }
        from = p;
    }
}

impl Memo {
    /// The bit for the operation at `pc` and the start of the string, for a
    /// place where no time of a loop is empty.
    #[inline]
    fn base<P: Offset>(&self, pc: usize, state: &State<P>, sb: &[u8]) -> Option<usize> {
        let Point { number, times, .. } = self.points[pc];
        let number = number.checked_sub(1)? as usize;
        let times = &self.times[times.0 as usize..times.1 as usize];
        let more = times.iter().map(|t| t.each as usize * state.counts[usize::from(t.id)].min(t.most) as usize).sum::<usize>();
        Some((number + more) * (sb.len() + 1))
    }

    /// The same for the place `s`, where some may be. None if that is not
    /// remembered.
    #[inline]
    fn bit<P: Offset>(&self, pc: usize, state: &State<P>, sb: &[u8], s: usize) -> Option<usize> {
        let base = self.base(pc, state, sb)?;
        let Point { empties, each, .. } = self.points[pc];
        let empties = &self.empties[empties.0 as usize..empties.1 as usize];
        let is_empty = |empty: &&Empty| state.marks[usize::from(empty.id)].at() == s;
        let n = empties.iter().rev().take_while(is_empty).count();
        // A lookbehind can get to a place before one of them started.
        let (outer, inner) = empties.split_at(empties.len() - n);
        if inner.iter().any(|empty| empty.limited || state.exact && empty.groups) || outer.iter().any(|empty| is_empty(&empty)) {
            return None;
        }
        Some(base + n * each as usize * (sb.len() + 1) + s)
    }

    /// From the bit of a failure to that for the end of the lookaround.
    #[inline]
    fn good(&self, pc: usize, sb: &[u8]) -> Option<usize> {
        Some(self.points[pc].good as usize * (sb.len() + 1)).filter(|&good| good > 0)
    }

    /// Sets the bits for `places` in the operation at `pc`, moved by `more`.
    fn set<P: Offset>(
        &self, table: &mut MatchCacheTable, pc: usize, state: &State<P>, sb: &[u8], places: std::ops::RangeInclusive<usize>, more: usize,
    ) -> Result<(), i32> {
        let Some(base) = self.base(pc, state, sb) else { return Ok(()) };
        if let Some(first) = self.bit(pc, state, sb, *places.start()) {
            table.set((first + more) as i64)?;
        }
        places.skip(1).try_for_each(|s| table.set((base + s + more) as i64))
    }

    /// The end of the characters of `class` from `s` on in the loop at `pc`, or
    /// a place before that of which something is known.
    #[allow(clippy::too_many_arguments)]
    fn reach<const E: u8, P: Offset>(
        &self, reg: &Regex, class: &Class, sb: &[u8], pc: usize, s: usize, state: &State<P>, table: &MatchCacheTable,
    ) -> (usize, Known) {
        let Some(base) = self.base(pc, state, sb) else {
            return (span::<E>(reg, class, sb, s, sb.len()), Known::Nothing);
        };
        let good = self.good(pc, sb);
        if let Some(bit) = self.bit(pc, state, sb, s) {
            if table.test(bit as i64) {
                return (s, Known::Fails);
            }
            if good.is_some_and(|good| table.test((bit + good) as i64)) {
                return (s, Known::Ends);
            }
        }
        let (end, fails) = reach::<E>(reg, class, sb, s, table, base);
        if let Some(good) = good.map(|good| base + good) {
            if let Some(at) = table.first(good + s + 1..good + end + 1) {
                return (at - good, Known::Ends);
            }
        }
        (end, if fails { Known::Fails } else { Known::Nothing })
    }

    /// Remembers that what `entries` put off or tried got to the end of its
    /// lookaround. That leaves `state` as it was before them.
    fn succeed<P: Offset>(&self, entries: &[Entry<P>], sb: &[u8], state: &mut State<P>, table: &mut MatchCacheTable) -> Result<(), i32> {
        for (i, &entry) in entries.iter().enumerate().rev() {
            let (pc, min, at, max) = match entry {
                Entry::Tried { pc, s } => (pc, s.at(), s.at(), s.at()),
                Entry::Looped { pc, min, max } => (pc, min.at(), stop(pc, max.at(), entries.get(i + 1)), max.at()),
                Entry::Count { .. } | Entry::Mark { .. } => {
                    undo(entry, &mut None, state);
                    continue;
                }
                _ => continue,
            };
            let Some(good) = self.good(pc.into(), sb) else { continue };
            self.set(table, pc.into(), state, sb, min..=at, good)?;
            // It did not from the later ones in the loop.
            if at < max {
                let base = self.base(pc.into(), state, sb).unwrap_or_default();
                (at + 1..=max).try_for_each(|s| table.set((base + s) as i64))?;
            }
        }
        Ok(())
    }

    /// Drops what `entries` were going to remember that is not true for a match
    /// that is no longer exact.
    fn forget<P: Offset>(&self, entries: &mut [Entry<P>]) {
        for entry in entries {
            if let Entry::Tried { pc, .. } | Entry::Looped { pc, .. } | Entry::Passed { pc, .. } | Entry::Failed { pc, .. } = *entry {
                if self.points[usize::from(pc)].groups {
                    *entry = Entry::Stopped(P::new(0));
                }
            }
        }
    }
}

/// What the failures tell of a place in a loop.
#[derive(Clone, Copy)]
enum Known {
    Nothing,
    Fails,
    /// It gets to the end of the lookaround.
    Ends,
}

impl Plan {
    /// None if the failures cannot be told apart.
    fn memo(&self) -> Option<&Memo> {
        self.memo.get_or_init(|| self.make_memo().map(Box::new)).as_deref()
    }

    /// How many bytes a table of the failures in `len` bytes takes.
    pub(crate) fn table_len(&self, len: usize) -> Option<usize> {
        let bits = self.memo().filter(|memo| memo.len > 0)?.len.checked_mul(len + 1)?;
        Some(bits.div_ceil(8))
    }

    #[cold]
    fn make_memo(&self) -> Option<Memo> {
        let ops = &*self.ops;
        let n = ops.len();
        if self.recurses {
            return None;
        }
        // The lookaround or the atomic group that each operation is in, and the
        // end of each.
        let mut around = vec![n; n];
        let mut ends = vec![n; n + 1];
        let mut inside = vec![];
        for (i, op) in ops.iter().enumerate() {
            around[i] = inside.last().copied().unwrap_or(n);
            match op {
                Op::Look | Op::Not(_) | Op::NotBehind { .. } | Op::Atomic => inside.push(i),
                Op::Back | Op::NotEnd | Op::Cut => ends[inside.pop()?] = i,
                _ => {}
            }
        }
        // From a lookaround a match goes on after it, whatever is in it.
        let follows = |i: usize| {
            let mut op = ops[i];
            let next = !matches!(op, Op::Jump(_) | Op::Fail | Op::End | Op::Back | Op::NotEnd | Op::AbsentEnd);
            let after = match op {
                Op::Again { .. } => Some(i + 3),
                Op::Look => Some(ends[i] + 1),
                _ => None,
            };
            next.then_some(i + 1).into_iter().chain(op.to().map(|&mut to| to as usize)).chain(after)
        };
        let mut ways = Ways::new(n, follows);
        // What follows depends on a group that is not matched again before it
        // is referred to.
        let mut referred: Vec<(u16, usize)> = ops.iter().enumerate().filter_map(|(i, op)| if let Op::Ref { group, .. } | Op::Has { group, .. } = *op { Some((group, i)) } else { None }).collect();
        referred.sort_unstable();
        let mut refers = vec![false; n];
        for refs in referred.chunk_by(|a, b| a.0 == b.0) {
            let id = refs[0].0;
            match ways.reach(refs.iter().map(|at| at.1), |i| matches!(ops[i], Op::Open { group, .. } | Op::Group { group, .. } if group == id)) {
                Some(some) => some.iter().for_each(|&i| refers[i as usize] = true),
                None => {
                    refers.fill(true);
                    break;
                }
            }
        }
        // What is in a lookbehind that has to end where it began depends on that.
        for (i, op) in ops.iter().enumerate() {
            if let Op::Same { id, groups: None, .. } = *op {
                if ops[i + 1] == Op::Fail {
                    let marked = |i: usize| matches!(ops[i], Op::Mark { id: other, .. } if other == id);
                    ways.reach([i].into_iter(), marked)?.iter().for_each(|&i| refers[i as usize] = true);
                }
            }
        }
        let loops = usize::from(self.counts);
        let mut most = vec![0; loops];
        let mut again = vec![];
        for (i, op) in ops.iter().enumerate() {
            if let Op::Again { id, of, .. } = *op {
                let (min, max) = self.bounds[of as usize];
                let most = &mut most[usize::from(id)];
                *most = (*most).max(if max == u32::MAX { min } else { max });
                again.push((id, i));
            }
        }
        again.sort_unstable();
        ways.fuel = MAX_POINTS;
        // The loops around each operation.
        let mut counts: Vec<(u32, u16)> = vec![];
        for agains in again.chunk_by(|a, b| a.0 == b.0) {
            let id = agains[0].0;
            counts.extend(ways.reach(agains.iter().map(|at| at.1), |i| ops[i] == Op::Count(id))?.iter().map(|&i| (i, id)));
        }
        counts.sort_unstable();
        let mut same: Vec<(u16, usize, Option<bool>)> =
            ops.iter().enumerate().filter_map(|(i, op)| if let Op::Same { id, groups, .. } = *op { Some((id, i, groups)) } else { None }).collect();
        same.retain(|&(_, i, _)| ops[i + 1] != Op::Fail);
        same.sort_unstable();
        let mut marks: Vec<(u32, Empty)> = vec![];
        let mut changes = vec![[false; 2]; n];
        for sames in same.chunk_by(|a, b| a.0 == b.0) {
            let id = sames[0].0;
            let marked = |i: usize| matches!(ops[i], Op::Mark { id: other, .. } if other == id);
            let mut changed = vec![];
            for limited in [false, true] {
                let some = || sames.iter().filter(|at| at.2 == Some(limited)).map(|at| at.1);
                let mut left: Vec<usize> = some().map(|i| i + 1).collect();
                if left.is_empty() {
                    continue;
                }
                let first = changed.len();
                changed.extend_from_slice(ways.reach(some(), marked)?);
                changed[first..].iter().for_each(|&i| changes[i as usize][usize::from(limited)] = true);
                // Also where another time starts after an empty one.
                while let Some(i) = left.pop() {
                    if !changes[i][usize::from(limited)] && matches!(ops[i], Op::Jump(_) | Op::Alt { .. } | Op::Again { .. }) {
                        changes[i][usize::from(limited)] = true;
                        changed.push(i as u32);
                        left.extend(follows(i));
                    }
                }
            }
            for &i in ways.reach(sames.iter().map(|at| at.1), marked)? {
                let [groups, limited] = changes[i as usize];
                marks.push((i, Empty { id, groups, limited }));
            }
            changed.iter().for_each(|&i| changes[i as usize] = [false; 2]);
        }
        marks.sort_by_key(|&(i, empty)| (i, empty.id));
        let mut from = vec![0; n];
        (0..n).flat_map(follows).for_each(|to| from[to] += 1);
        // What a group in a lookaround matched is not remembered.
        let mut groups = vec![false; n];
        for i in (0..n).filter(|&i| matches!(ops[i], Op::Open { .. } | Op::Group { .. } | Op::Close { .. } | Op::Keep)) {
            let mut at = around[i];
            while at < n && !groups[at] {
                groups[at] = true;
                at = around[at];
            }
        }
        let good: Vec<bool> = around.iter().map(|&i| i < n && (ops[i] == Op::Atomic || !groups[i])).collect();
        // The empty times of a loop can count too. So where an atomic group
        // around it ends depends on what the groups were.
        let mut filled = vec![false; n];
        for i in 0..n {
            if matches!(ops[i], Op::Same { groups: Some(true), .. }) {
                let mut at = around[i];
                while at < n && !std::mem::replace(&mut filled[at], true) {
                    if ops[at] == Op::Atomic {
                        refers[at..ends[at]].fill(true);
                    }
                    at = around[at];
                }
            }
        }
        let mut points = vec![Point::default(); n];
        let (mut times, mut empties) = (vec![], vec![]);
        let mut len = 0usize;
        let (mut counts, mut marks) = (&*counts, &*marks);
        for i in 0..n {
            let (own, rest) = counts.split_at(counts.partition_point(|at| at.0 as usize <= i));
            let (own_marks, rest_marks) = marks.split_at(marks.partition_point(|at| at.0 as usize <= i));
            (counts, marks) = (rest, rest_marks);
            let after = |op| matches!(op, Op::Until { .. }) || matches!(op, Op::Times { max, .. } if max != NO_MAX);
            if refers[i] || matches!(ops[i], Op::Back | Op::NotEnd) || from[i] < 2 && !is_loop(ops[i]) && !(i > 0 && after(ops[i - 1])) {
                continue;
            }
            let point = &mut points[i];
            let mut each = 1usize;
            let more = |each: usize, n: usize| each.checked_mul(n).filter(|&each| each < MAX_POINTS);
            point.times.0 = times.len() as u32;
            for &(_, id) in own {
                let most = most[usize::from(id)];
                times.push(Times { id, most, each: each as u32 });
                each = more(each, most as usize + 1)?;
            }
            point.times.1 = times.len() as u32;
            let first = empties.len();
            for &(_, empty) in own_marks {
                empties.push(empty);
                point.groups |= empty.groups;
            }
            (point.empties, point.each) = ((first as u32, empties.len() as u32), each as u32);
            each = more(each, 1 + empties.len() - first)?;
            if good[i] {
                (point.good, point.end) = (each as u32, ends[around[i]] as u32);
                each *= 2;
            }
            point.number = len as u32 + 1;
            len += each;
            if len > MAX_POINTS {
                return None;
            }
        }
        Some(Memo { points: points.into(), times: times.into(), empties: empties.into(), len, refers: !referred.is_empty() })
    }
}
/// Where the loop at `pc` is, if it went up to `max` and what it put off is
/// `next`.
fn stop<P: Offset>(pc: U24, max: usize, next: Option<&Entry<P>>) -> usize {
    match next {
        Some(&Entry::Stopped(at)) => at.at(),
        Some(&Entry::Run { pc: run, max, .. }) if run == pc => max.at() + 1,
        _ => max,
    }
}

/// Whether the groups are the same as before this time of the loop `id`, which
/// took nothing, or before one of the empty ones right before it, so that
/// another one would only do what was done. What they refer to can change more
/// than once, and even back and forth.
#[cold]
fn settled<P: Offset>(stack: &[Entry<P>], id: u16, s: usize, region: &Option<Region<'_>>, steps: &mut usize) -> bool {
    let Some(r) = region else { return true };
    let mut depth = 0;
    // The groups that are not the same, of which there are seldom many.
    let mut few = 0u64;
    let mut rest = vec![];
    let mut this = None;
    for (n, entry) in stack.iter().rev().enumerate() {
        match *entry {
            Entry::Popped(_) => depth += 1,
            Entry::Pushed => depth -= 1,
            Entry::Start { group, beg, end } => {
                let i = usize::from(group);
                let differs = (r.beg[i], r.end[i]) != (beg.pos(), end.pos());
                if i < 64 {
                    few = few & !(1 << i) | u64::from(differs) << i;
                } else {
                    rest.retain(|&of| of != group);
                    if differs {
                        rest.push(group);
                    }
                }
            }
            // A loop around this one, or one before it that has the same number.
            Entry::Mark { id: of, at, .. } if depth == 0 && (of < id || of == id && *this.get_or_insert(at) != at) => break,
            Entry::Mark { id: of, s: last, .. } if depth == 0 && of == id => {
                let same = few == 0 && rest.is_empty();
                if same || last.at() != s {
                    *steps += n / STRIDE;
                    return same;
                }
            }
            _ => {}
        }
    }
    false
}

/// Drops the entries of the atomic group from `from` on. Only what to restore
/// outlives it, and with `tried` also what was tried in it.
fn cut<P: Offset>(stack: &mut [Entry<P>], from: usize, sp: usize, tried: bool) -> usize {
    let mut to = from;
    let mut marks = 0u64;
    for i in from + 1..sp {
        let (entry, more) = match stack[i] {
            entry @ (Entry::Start { .. } | Entry::End { .. } | Entry::Keep(_) | Entry::Count { .. } | Entry::Place { .. } | Entry::Pushed | Entry::Popped(_)
                | Entry::Deeper(_) | Entry::Kept { .. })
                if from > 0 || tried => (entry, None),
            entry @ (Entry::Mark { .. } | Entry::Failed { .. }) if tried => (entry, None),
            // A loop before the group can use the same mark. The first one has
            // what it was, and is the last one to be undone.
            Entry::Mark { id, s, .. } if from > 0 && (id > 63 || marks >> id & 1 == 0) => {
                marks |= 1u64.checked_shl(id.into()).unwrap_or(0);
                (Entry::Place { id, s }, None)
            }
            Entry::Tried { pc, s } if tried => (Entry::Passed { pc, min: s, max: s }, None),
            Entry::Looped { pc, min, max } if tried => {
                let at = stop(pc, max.at(), stack[..sp].get(i + 1));
                (Entry::Passed { pc, min, max: P::new(at) }, (at < max.at()).then(|| Entry::Failed { pc, min: P::new(at + 1), max }))
            }
            _ => continue,
        };
        for entry in std::iter::once(entry).chain(more) {
            stack[to] = entry;
            to += 1;
        }
    }
    to
}

/// How far an absent operator for the operations after `long.from` up to `to` can
/// go from `s`, if it matches at all: up to the last character of where they
/// match first, even if that is empty and at the end of it. `head` is what they
/// can start with.
#[allow(clippy::too_many_arguments)]
fn without<const E: u8, P: Offset>(
    reg: &Regex, plan: &Plan, sb: &[u8], s: usize, region: &mut Option<Region<'_>>, work: &mut Work, head: &Class, to: usize,
    long: &mut Long<'_, '_, P>,
) -> Result<Option<usize>, Outcome> {
    let groups = plan.ops[long.from..to].iter().any(|op| matches!(op, Op::Open { .. } | Op::Group { .. } | Op::Enter(_) | Op::Call(_)));
    let saved = region.as_ref().filter(|_| groups).map(|r| (r.beg.to_vec(), r.end.to_vec()));
    let (mut end, mut at) = (sb.len(), s);
    while at <= end {
        if E != OTHER {
            let next = sb[at..].iter().position(|&c| head.bytes.has(c)).map_or(sb.len(), |n| at + n);
            *long.steps += (next - at) / STRIDE;
            at = next;
            if at > end || at == sb.len() && !head.end {
                break;
            }
        }
        long.near = usize::MAX;
        let outcome = execute::<E, true, false, P>(reg, plan, sb, at, region, work, &mut [], Some(&mut *long));
        if let (Some(r), Some((beg, end))) = (region.as_mut(), &saved) {
            r.beg.copy_from_slice(beg);
            r.end.copy_from_slice(end);
        }
        match outcome {
            Outcome::Mismatch if long.near <= s => return Ok(None),
            Outcome::Mismatch if long.near <= sb.len() => {
                end = end.min(if E == OTHER { self::head(reg, sb, s, long.near - 1) } else { back::<E>(reg, sb, long.near, 1).unwrap_or(s) });
            }
            Outcome::Mismatch => {}
            outcome => return Err(outcome),
        }
        if at >= end {
            break;
        }
        at = char_end::<E>(reg, sb, at);
    }
    Ok(Some(end))
}

/// What a match changes besides the region.
struct State<'a, P> {
    /// See `is_exact`.
    exact: bool,
    /// Where \K was.
    keep: usize,
    counts: &'a mut [u32],
    /// Where the last time of each loop started.
    marks: &'a mut [P],
    frames: Frames<P>,
    /// Where the groups of each slot of a `RefAt` started and ended last, for
    /// each level, and how many were kept before that.
    kept: Vec<P>,
    stores: usize,
    level: usize,
}

/// Restores what `entry` keeps.
fn undo<P: Offset>(entry: Entry<P>, region: &mut Option<Region<'_>>, state: &mut State<P>) {
    match entry {
        Entry::Keep(s) => state.keep = s.at(),
        Entry::Count { id, n } => state.counts[usize::from(id)] = n,
        Entry::Mark { id, s, .. } | Entry::Place { id, s } => state.marks[usize::from(id)] = s,
        Entry::Pushed => drop(state.frames.pop()),
        Entry::Popped(frame) => state.frames.push(frame),
        Entry::Deeper(deeper) => state.level = if deeper { state.level - 1 } else { state.level + 1 },
        Entry::Kept { at, old } => state.kept[at as usize] = old,
        _ => {}
    }
    undo_group(entry, region);
}

fn undo_group<P: Offset>(entry: Entry<P>, region: &mut Option<Region<'_>>) {
    let Some(r) = region else { return };
    match entry {
        Entry::Start { group, beg, end } => {
            r.beg[usize::from(group)] = beg.pos();
            r.end[usize::from(group)] = end.pos();
        }
        Entry::End { group, end } => r.end[usize::from(group)] = end.pos(),
        _ => {}
    }
}

/// The start of the character `n` before `s`.
fn back<const E: u8>(reg: &Regex, sb: &[u8], s: usize, n: usize) -> Option<usize> {
    if E == BYTES {
        return s.checked_sub(n);
    }
    if E == OTHER {
        return reg.enc.step_back(sb, 0, s, sb.len(), n);
    }
    let mut at = s;
    for _ in 0..n {
        at = sb[..at].iter().rposition(|c| c & 0xc0 != 0x80)?;
    }
    Some(at)
}

/// Where the characters from `s` on that fold to `pat` end, if they do. `one`
/// is for an instruction with one character.
fn fold_end<const E: u8>(reg: &Regex, pat: &[u8], one: bool, sb: &[u8], mut s: usize) -> Option<usize> {
    if E == UTF8 && !one {
        return crate::unicode::match_fold(pat, sb, s).map(|(_, next)| next);
    }
    let mut buf = [0; ONIGENC_MBC_CASE_FOLD_MAXLEN];
    let mut left = pat;
    while !left.is_empty() {
        if s >= sb.len() {
            return None;
        }
        let n = reg.enc.mbc_case_fold(reg.case_fold_flag, sb, &mut s, sb.len(), &mut buf);
        left = left.strip_prefix(&buf[..n])?;
    }
    Some(s)
}

/// Where what follows `s` and is the same as what `group` matched ends, if it is.
fn same<const E: u8>(reg: &Regex, sb: &[u8], s: usize, region: &Option<Region<'_>>, group: u16, fold: bool, steps: &mut usize) -> Option<usize> {
    let r = region.as_ref()?;
    let i = usize::from(group);
    same_as::<E>(reg, sb, s, usize::try_from(r.beg[i]).ok()?..usize::try_from(r.end[i]).ok()?, fold, steps)
}

/// The same for what is `at` some place.
fn same_as<const E: u8>(reg: &Regex, sb: &[u8], s: usize, at: std::ops::Range<usize>, fold: bool, steps: &mut usize) -> Option<usize> {
    let pat = &sb[at.clone()];
    let text = &sb[s..sb.len().min(s + pat.len())];
    // It takes no time if the rest of the string is shorter.
    if fold || text.len() == pat.len() {
        *steps += pat.len() / (4 * LONG_STRIDE);
    }
    if fold && !(pat.is_ascii() && text.is_ascii() && is_alone::<E>(reg, 0)) {
        *steps += pat.len() / STRIDE;
        return same_folded(reg, sb, at, s);
    }
    (if fold { text.eq_ignore_ascii_case(pat) } else { text == pat }).then(|| s + pat.len())
}

/// Where the characters from `s` on that fold to the same as those in `group`
/// end, if they do.
fn same_folded(reg: &Regex, sb: &[u8], group: std::ops::Range<usize>, mut s: usize) -> Option<usize> {
    let [mut a, mut b] = [[0; ONIGENC_MBC_CASE_FOLD_MAXLEN]; 2];
    let mut at = group.start;
    while at < group.end {
        if s >= sb.len() {
            return None;
        }
        let n = reg.enc.mbc_case_fold(reg.case_fold_flag, sb, &mut at, group.end, &mut a);
        let m = reg.enc.mbc_case_fold(reg.case_fold_flag, sb, &mut s, sb.len(), &mut b);
        if a[..n] != b[..m] {
            return None;
        }
    }
    Some(s)
}

/// Whether only one of the characters before and after `s` is in `class`.
fn bound<const E: u8>(reg: &Regex, class: &Class, sb: &[u8], s: usize) -> bool {
    let has = |s| one::<E>(reg, class, sb, s).is_some();
    let before = if E == OTHER { s > 0 && has(head(reg, sb, 0, s - 1)) } else { back::<E>(reg, sb, s, 1).is_some_and(has) };
    before != (s < sb.len() && has(s))
}
