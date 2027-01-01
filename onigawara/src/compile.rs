//! The compiler, ported from regcomp.c: the tree passes that run between
//! parsing and code generation (`setup_tree` and the subexpression call
//! checks), and the optimizer that picks a search strategy. Function names
//! follow the C ones. Only the configuration Ruby builds is kept (no
//! combination explosion check, `USE_OP_PUSH_OR_JUMP_EXACT` off,
//! `IS_DYNAMIC_OPTION` always 0). `emit` makes the operations.

use std::sync::Arc;

use crate::ast::*;
use crate::bytecode::*;
use crate::emit::Code;
use crate::enc::*;
use crate::error::*;
use crate::names::NameTable;
use crate::parser::{
    MAX_RESERVED_NODES, ParseSpare, ScanEnv, Warner, bit_status_at, bit_status_on_at,
    bit_status_on_at_simple, is_code_in_cc, parse_make_tree, reduce_nested_quantifier, stack_exhausted,
};
use crate::plan::{Op, Plan};
use crate::syntax::*;

pub(crate) type R<T> = Result<T, i32>;

/// `ONIG_INFINITE_DISTANCE`
pub const INF: usize = usize::MAX;

pub const ONIG_OPTIMIZE_NONE: i32 = 0;
pub const ONIG_OPTIMIZE_EXACT: i32 = 1;
pub const ONIG_OPTIMIZE_EXACT_BM: i32 = 2;
pub const ONIG_OPTIMIZE_EXACT_BM_NOT_REV: i32 = 3;
pub const ONIG_OPTIMIZE_EXACT_IC: i32 = 4;
pub const ONIG_OPTIMIZE_MAP: i32 = 5;
pub const ONIG_OPTIMIZE_EXACT_BM_IC: i32 = 6;
pub const ONIG_OPTIMIZE_EXACT_BM_NOT_REV_IC: i32 = 7;

pub const ONIG_CHAR_TABLE_SIZE: usize = 256;
const OPT_EXACT_MAXLEN: usize = 24;
const EXPAND_STRING_MAX_LENGTH: usize = 100;
const THRESHOLD_CASE_FOLD_ALT_FOR_EXPANSION: usize = 8;
const MAX_NODE_OPT_INFO_REF_COUNT: i32 = 5;

const IN_ALT: i32 = 1 << 0;
const IN_NOT: i32 = 1 << 1;
const IN_VAR_REPEAT: i32 = 1 << 3;
const IN_CALL: i32 = 1 << 4;
const IN_RECCALL: i32 = 1 << 5;
const IN_LOOK_BEHIND: i32 = 1 << 6;

const RECURSION_EXIST: i32 = 1;
const RECURSION_INFINITE: i32 = 2;
const FOUND_CALLED_NODE: i32 = 1;

const ALLOWED_TYPE_IN_LB: i32 = BIT_NT_LIST
    | BIT_NT_ALT
    | BIT_NT_STR
    | BIT_NT_CCLASS
    | BIT_NT_CTYPE
    | BIT_NT_CANY
    | BIT_NT_ANCHOR
    | BIT_NT_ENCLOSE
    | BIT_NT_QTFR
    | BIT_NT_CALL;
const ALLOWED_ENCLOSE_IN_LB: i32 = ENCLOSE_MEMORY | ENCLOSE_OPTION;
const ALLOWED_ENCLOSE_IN_LB_NOT: i32 = ENCLOSE_OPTION;
const ALLOWED_ANCHOR_IN_LB: i32 = ANCHOR_LOOK_BEHIND
    | ANCHOR_LOOK_BEHIND_NOT
    | ANCHOR_BEGIN_LINE
    | ANCHOR_END_LINE
    | ANCHOR_BEGIN_BUF
    | ANCHOR_BEGIN_POSITION
    | ANCHOR_KEEP
    | ANCHOR_WORD_BOUND
    | ANCHOR_NOT_WORD_BOUND
    | ANCHOR_WORD_BEGIN
    | ANCHOR_WORD_END;
const ALLOWED_ANCHOR_IN_LB_NOT: i32 = ALLOWED_ANCHOR_IN_LB;

/// The minimum length of a subject that matches a case folded string made by
/// `expand_case_fold_make_rem_string`.  A character of the subject can fold
/// into up to `ONIGENC_MAX_COMP_CASE_FOLD_CODE_LEN` characters, e.g. U+0390
/// into U+03B9 U+0308 U+0301.
fn case_fold_rem_string_min_len(enc: Enc, s: &[u8]) -> usize {
    let n = enc.strlen(s, 0, s.len());
    enc.min_len().saturating_mul(n.div_ceil(ONIGENC_MAX_COMP_CASE_FOLD_CODE_LEN))
}

#[inline]
pub fn distance_add(d1: usize, d2: usize) -> usize {
    d1.saturating_add(d2)
}

/// `d * m`, or `INF` when it does not fit or `m` is negative.
#[inline]
pub fn distance_multiply(d: usize, m: i32) -> usize {
    usize::try_from(m).map_or(INF, |m| d.saturating_mul(m))
}

/// Why `get_char_length_tree1` found no fixed character length.
enum CharLenError {
    /// The length varies.
    VarLen,
    /// Only the top-level alternatives differ in length.
    TopAltVarLen,
    Error(i32),
}

impl From<i32> for CharLenError {
    fn from(code: i32) -> Self {
        CharLenError::Error(code)
    }
}

/// A compiled pattern.
#[derive(Clone, Debug)]
pub struct Regex {
    /// What the first searches run, and the others are made from.
    pub(crate) raw: Plan,
    /// The texts and the sets of characters of its operations, and the one of
    /// `key`.
    pub data: Box<[u8]>,
    lazy: std::sync::OnceLock<Box<Lazy>>,
    pub(crate) depends_on_start: bool,
    heat: Heat,
    /// The branches of its alternations.
    pub(crate) alternatives: u32,
    pub num_mem: i32,
    pub options: u32,
    pub enc: Enc,
    pub case_fold_flag: u32,
    pub names: Option<Box<NameTable>>,
    pub optimize: i32,
    pub threshold_len: i32,
    /// No match takes less bytes.
    shortest: u32,
    pub anchor: i32,
    anchor_dmin: u32,
    anchor_dmax: u32,
    pub sub_anchor: i32,
    key: SearchKey,
    dmin: u32,
    dmax: u32,
}

/// How many bytes the searches went through so far, and how much what is worth
/// making after so many takes. Many patterns are used only once.
#[derive(Debug, Default)]
struct Heat(std::sync::atomic::AtomicU32);

impl Clone for Heat {
    fn clone(&self) -> Self {
        Heat::default()
    }
}

/// How much of that a plan is worth that takes longer to make.
const PLAN_HEAT: u32 = 300;

/// What only some searches need, made by the first of them.
#[derive(Clone, Debug, Default)]
struct Lazy {
    plan: std::sync::OnceLock<Option<Box<Plan>>>,
    /// The same without the groups, for a match that is not asked for them.
    brief: std::sync::OnceLock<Option<Box<Plan>>>,
    /// The first for a string in UTF-8 that may not be valid.
    other: std::sync::OnceLock<Option<Box<Plan>>>,
    skip: std::sync::OnceLock<Box<[u8; ONIG_CHAR_TABLE_SIZE]>>,
}

#[derive(Clone, Debug, Default)]
enum OptKey {
    #[default]
    None,
    Exact(Bytes),
    Map(BitSet),
}

/// An `OptKey` in `Regex::data`.
#[derive(Clone, Copy, Debug)]
enum SearchKey {
    None,
    Exact { at: u32, len: u32 },
    Map(u32),
}

/// A `BitSet` in there.
#[derive(Clone, Copy)]
pub(crate) struct Map<'a>(&'a [u8; SIZE_BITSET as usize]);

impl Map<'_> {
    #[inline]
    pub(crate) fn has(self, c: u8) -> bool {
        let i = usize::from(c / 32) * 4;
        let word = u32::from_ne_bytes([self.0[i], self.0[i + 1], self.0[i + 2], self.0[i + 3]]);
        (word >> (c % 32)) & 1 != 0
    }
}

/// A distance in 32 bits: `INF` for one that does not fit if it is an upper
/// bound, or else a lower one.
fn pack_distance(d: usize, upper: bool) -> u32 {
    match u32::try_from(d) {
        Ok(d) if d < u32::MAX => d,
        _ if upper || d == INF => u32::MAX,
        _ => u32::MAX - 1,
    }
}

#[inline]
fn unpack_distance(d: u32) -> usize {
    if d == u32::MAX { INF } else { d as usize }
}

#[test]
fn packed_distances_stay_bounds() {
    for d in [0, 1, u32::MAX as usize - 1, u32::MAX as usize, INF - 1, INF] {
        assert!(unpack_distance(pack_distance(d, true)) >= d);
        assert!(unpack_distance(pack_distance(d, false)) <= d);
    }
    assert_eq!(unpack_distance(pack_distance(INF, false)), INF);
}

impl Regex {
    #[inline]
    pub(crate) fn shortest(&self) -> usize {
        self.shortest as usize
    }

    #[inline]
    pub(crate) fn dmin(&self) -> usize {
        unpack_distance(self.dmin)
    }

    #[inline]
    pub(crate) fn dmax(&self) -> usize {
        unpack_distance(self.dmax)
    }

    pub(crate) fn anchor_dmin(&self) -> usize {
        unpack_distance(self.anchor_dmin)
    }

    pub(crate) fn anchor_dmax(&self) -> usize {
        unpack_distance(self.anchor_dmax)
    }

    #[inline]
    pub(crate) fn find_exact(&self) -> Option<&[u8]> {
        let SearchKey::Exact { at, len } = self.key else { return None };
        self.data.get(at as usize..)?.get(..len as usize)
    }

    #[inline]
    pub(crate) fn exact(&self) -> &[u8] {
        self.find_exact().unwrap_or_default()
    }

    #[inline]
    pub(crate) fn find_map(&self) -> Option<Map<'_>> {
        let SearchKey::Map(at) = self.key else { return None };
        self.data.get(at as usize..)?.first_chunk().map(Map)
    }

    #[inline]
    pub(crate) fn map(&self) -> Map<'_> {
        self.find_map().unwrap_or(Map(&[0; SIZE_BITSET as usize]))
    }

    // Only Sunday's search and the compiled-form comparison need an
    // expanded byte table.
    pub(crate) fn byte_map(&self) -> &[u8; ONIG_CHAR_TABLE_SIZE] {
        self.lazy().skip.get_or_init(|| {
            let exact = self.exact();
            let mut skip = Box::new([(exact.len() + 1) as u8; ONIG_CHAR_TABLE_SIZE]);
            match self.optimize {
                ONIG_OPTIMIZE_EXACT_BM | ONIG_OPTIMIZE_EXACT_BM_NOT_REV => {
                    for (i, &byte) in exact.iter().enumerate() {
                        skip[byte as usize] = (exact.len() - i) as u8;
                    }
                }
                ONIG_OPTIMIZE_EXACT_BM_IC | ONIG_OPTIMIZE_EXACT_BM_NOT_REV_IC => {
                    bm_skip_ic(self.enc, self.case_fold_flag, exact, &mut skip).expect("compiled with this literal");
                }
                _ => *skip = std::array::from_fn(|i| u8::from(self.map().has(i as u8))),
            }
            skip
        })
    }

    fn lazy(&self) -> &Lazy {
        self.lazy.get_or_init(Default::default)
    }

    /// Whether there was more to search than `most` bytes, with these `bytes`.
    #[cold]
    pub(crate) fn hot(&self, bytes: usize, most: u32) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let heat = self.heat.0.load(Relaxed).saturating_add(u32::try_from(bytes + 64).unwrap_or(u32::MAX));
        self.heat.0.store(heat, Relaxed);
        heat > most
    }

    /// How to match with or without a region in so many bytes, or more than it is
    /// worth to count. None if that is too large.
    #[inline]
    pub(crate) fn plan(&self, region: bool, bytes: Option<usize>) -> Option<&Plan> {
        let brief = !region && self.num_mem > 0;
        match self.lazy.get().and_then(|lazy| if brief { lazy.brief.get() } else { lazy.plan.get() }) {
            Some(Some(plan)) => Some(plan),
            _ => self.find_plan(brief, bytes),
        }
    }

    #[inline(never)]
    fn find_plan(&self, brief: bool, bytes: Option<usize>) -> Option<&Plan> {
        if bytes.is_some_and(|bytes| !self.hot(bytes, PLAN_HEAT)) {
            return Some(&self.raw);
        }
        let lazy = self.lazy();
        let plan = |brief| Plan::new(self, brief, crate::plan::is_other(self.enc)).map(Box::new);
        // One that refers to the groups needs them.
        (if brief { lazy.brief.get_or_init(|| plan(true)).as_deref() } else { None })
            .or_else(|| lazy.plan.get_or_init(|| plan(false)).as_deref())
    }

    /// The plan where UTF-8 may not be valid.
    pub(crate) fn other_plan(&self) -> Option<&Plan> {
        self.lazy().other.get_or_init(|| Plan::new(self, false, true).map(Box::new)).as_deref()
    }

    pub(crate) fn memsize(&self) -> usize {
        let lazy = self.lazy.get().map_or(0, |lazy| {
            size_of::<Lazy>()
                + [&lazy.plan, &lazy.brief, &lazy.other].into_iter().filter_map(|plan| plan.get()?.as_deref()).map(|plan| size_of_val(plan) + plan.memsize()).sum::<usize>()
                + lazy.skip.get().map_or(0, |table| size_of_val(&**table))
        });
        size_of::<Self>()
            + self.raw.memsize()
            + self.data.len()
            + self.names.as_deref().map_or(0, |table| size_of_val(table) + table.memsize())
            + lazy
    }
}

#[derive(Debug)]
pub struct CompileError {
    pub code: i32,
    /// `einfo->par .. einfo->par_end`: the part of the pattern named in the message.
    pub par: Option<Vec<u8>>,
}

/// `onig_reg_init` followed by `onig_compile`, with the Ruby syntax.
pub fn compile(
    pattern: &[u8],
    option: u32,
    case_fold_flag: u32,
    enc: Enc,
    stack_limit: usize,
    warner: &mut dyn Warner,
) -> Result<Arc<Regex>, CompileError> {
    let both = ONIG_OPTION_DONT_CAPTURE_GROUP | ONIG_OPTION_CAPTURE_GROUP;
    if option & both == both {
        return Err(CompileError { code: ONIGERR_INVALID_COMBINATION_OF_OPTIONS, par: None });
    }
    let mut option = option;
    if option & ONIG_OPTION_NEGATE_SINGLELINE != 0 {
        option |= SYNTAX_RUBY.options;
        option &= !ONIG_OPTION_SINGLELINE;
    } else {
        option |= SYNTAX_RUBY.options;
    }

    let spare = SPARE.take().unwrap_or_default();
    let pr = parse_make_tree(pattern, option, case_fold_flag, enc, stack_limit, spare.parse, warner)
        .map_err(|(code, par)| CompileError { code, par })?;
    let mut c = Compiler {
        num_mem: pr.env.num_mem,
        ast: pr.ast,
        env: pr.env,
        names: pr.names,
        enc,
        options: option,
        case_fold_flag,
        code: spare.code,
        opt: OptResult::default(),
        opt_pool: spare.opts,
    };
    let r = match c.run(pr.root) {
        Ok(()) => c.finish().map_err(|code| CompileError { code, par: None }),
        Err(code) => Err(CompileError { code, par: c.env.error.take() }),
    };
    c.keep_spare();
    r
}

/// What a compilation leaves to the next one on its thread: the node arena
/// and the working vectors, emptied.
#[derive(Default)]
struct Spare {
    parse: ParseSpare,
    #[allow(clippy::vec_box)]
    opts: Vec<Box<NodeOptInfo>>,
    code: Code,
}

/// Larger buffers are not kept for the next compilation.
const MAX_SPARE_DATA: usize = 16 * 1024;

thread_local! {
    static SPARE: std::cell::Cell<Option<Spare>> = const { std::cell::Cell::new(None) };
}

#[derive(Clone)]
struct OptResult {
    optimize: i32,
    threshold_len: i32,
    shortest: usize,
    anchor: i32,
    anchor_dmin: usize,
    anchor_dmax: usize,
    sub_anchor: i32,
    key: OptKey,
    dmin: usize,
    dmax: usize,
}

impl Default for OptResult {
    fn default() -> Self {
        OptResult {
            optimize: ONIG_OPTIMIZE_NONE,
            threshold_len: 0,
            shortest: 0,
            anchor: 0,
            anchor_dmin: 0,
            anchor_dmax: 0,
            sub_anchor: 0,
            key: OptKey::None,
            dmin: 0,
            dmax: 0,
        }
    }
}

pub(crate) struct Compiler {
    pub ast: Ast,
    pub env: ScanEnv,
    names: NameTable,
    pub enc: Enc,
    /// `reg->options`, changed while walking `(?imx)` groups.
    pub options: u32,
    case_fold_flag: u32,
    pub num_mem: i32,
    pub code: Code,
    opt: OptResult,
    /// The boxes `optimize_node_left` works in, reused instead of
    /// allocated per node. They stay boxed to keep its recursion's frames
    /// small.
    #[allow(clippy::vec_box)]
    opt_pool: Vec<Box<NodeOptInfo>>,
}

impl Compiler {
    fn take_opt(&mut self) -> Box<NodeOptInfo> {
        self.opt_pool.pop().unwrap_or_else(|| Box::new(NodeOptInfo::new()))
    }

    fn run(&mut self, root: NodeId) -> R<()> {
        let mut root = root;
        if self.env.num_named > 0
            && SYNTAX_RUBY.bv(ONIG_SYN_CAPTURE_ONLY_NAMED_GROUP)
            && self.options & ONIG_OPTION_CAPTURE_GROUP == 0
        {
            if self.env.num_named != self.env.num_mem {
                root = self.disable_noname_group_capture(root)?;
            } else {
                self.numbered_ref_check(root)?;
            }
        }

        if self.env.num_call > 0 {
            self.setup_subexp_call(root)?;
            self.subexp_recursive_check_trav(root)?;
            self.subexp_inf_recursive_check_trav(root)?;
        }

        self.setup_tree(root, 0)?;

        if self.ast.nodes.len() > 32 || !self.use_literal_prefix(root)? {
            self.set_optimize_info_from_tree(root)?;
        }
        self.emit(root)
    }

    /// Keeps the vectors for the next compilation, except what the few
    /// large patterns grew.
    fn keep_spare(mut self) {
        let mut nodes = std::mem::take(&mut self.ast.nodes);
        if nodes.capacity() > MAX_RESERVED_NODES {
            nodes = Vec::new();
        }
        nodes.clear();
        self.opt_pool.truncate(32);
        let mut mem_nodes = std::mem::take(&mut self.env.mem_nodes);
        mem_nodes.clear();
        let mut code = std::mem::take(&mut self.code);
        if code.data.capacity().max(8 * code.ops.capacity()) > MAX_SPARE_DATA {
            code = Code::default();
        }
        SPARE.set(Some(Spare { parse: ParseSpare { nodes, mem_nodes }, opts: std::mem::take(&mut self.opt_pool), code }));
    }

    fn finish(&mut self) -> R<Arc<Regex>> {
        // Ruby has no use for these.
        if is_find_condition(self.options) || is_newline_crlf(self.options) {
            return Err(ONIGERR_INVALID_ARGUMENT);
        }
        let key = match std::mem::take(&mut self.opt.key) {
            OptKey::None => SearchKey::None,
            OptKey::Exact(s) => {
                let data = &self.code.data;
                let found = (0..data.len()).find(|&i| data[i] == s[0] && data[i..].starts_with(&s));
                SearchKey::Exact { at: self.offset_of(&s, found), len: s.len() as u32 }
            }
            OptKey::Map(map) => SearchKey::Map(self.offset_of(&map.to_bytes(), None)),
        };
        let data: Box<[u8]> = self.code.data[..].into();
        let depends_on_start = self.code.ops.iter().any(|op| matches!(op, Op::BeginPosition | Op::Keep));
        Ok(Arc::new(Regex {
            raw: Plan::raw(self.enc, self.num_mem, &mut self.code, &data),
            data,
            alternatives: self.code.alternatives,
            lazy: Default::default(),
            heat: Default::default(),
            depends_on_start,
            num_mem: self.num_mem,
            options: self.options,
            enc: self.enc,
            case_fold_flag: self.case_fold_flag,
            names: (!self.names.is_empty()).then(|| {
                self.names.shrink();
                Box::new(std::mem::take(&mut self.names))
            }),
            optimize: self.opt.optimize,
            threshold_len: self.opt.threshold_len,
            shortest: u32::try_from(self.opt.shortest).unwrap_or(u32::MAX),
            anchor: self.opt.anchor,
            anchor_dmin: pack_distance(self.opt.anchor_dmin, false),
            anchor_dmax: pack_distance(self.opt.anchor_dmax, true),
            sub_anchor: self.opt.sub_anchor,
            key,
            dmin: pack_distance(self.opt.dmin, false),
            dmax: pack_distance(self.opt.dmax, true),
        }))
    }

    /// `found`, or else where `bytes` are added.
    fn offset_of(&mut self, bytes: &[u8], found: Option<usize>) -> u32 {
        found.unwrap_or_else(|| {
            self.code.data.extend_from_slice(bytes);
            self.code.data.len() - bytes.len()
        }) as u32
    }

// ---- small accessors ----

    // A subexpression may be visited repeatedly even in a shallow tree.
    #[inline]
    pub(crate) fn check_limits(&self) -> R<()> {
        if stack_exhausted(self.env.stack_limit) {
            return Err(RB_REGEXP_STACK_OVERFLOW);
        }
        self.env.budget.tick()?;
        self.ast.check_size()
    }

    #[track_caller]
    pub(crate) fn target(&self, id: NodeId) -> R<NodeId> {
        self.ast.target(id).ok_or(ONIGERR_PARSER_BUG)
    }

    fn mem_node(&self, num: i32) -> R<NodeId> {
        self.env.mem_node(num).ok_or(ONIGERR_PARSER_BUG)
    }

    fn enclose_state(&self, id: NodeId) -> i32 {
        self.ast.enclose(id).state
    }

    fn set_enclose_status(&mut self, id: NodeId, f: i32) {
        self.ast.enclose_mut(id).state |= f;
    }

    fn clear_enclose_status(&mut self, id: NodeId, f: i32) {
        self.ast.enclose_mut(id).state &= !f;
    }

    fn set_error_string(&mut self, name: &[u8]) {
        self.env.error = Some(name.to_vec());
    }

    /// `onig_node_list_add`: appends a new cell holding `x` to the end of
    /// `list` and returns the new cell.
    fn list_add(&mut self, list: Option<NodeId>, x: NodeId) -> NodeId {
        let n = self.ast.new_list(x, None);
        if let Some(mut l) = list {
            while let Some(next) = self.ast.cdr(l) {
                l = next;
            }
            self.ast.set_cdr(l, Some(n));
        }
        n
    }

    /// The cars of a list or alternation, in order.
    fn cells(&self, mut node: NodeId) -> Cells {
        let mut v = Cells { inline: [0; 8], len: 0, more: Vec::new() };
        loop {
            v.push(node);
            match self.ast.cdr(node) {
                Some(n) => node = n,
                None => return v,
            }
        }
    }

    // ---- named groups (USE_NAMED_GROUP) ----

    fn noname_disable_map(&mut self, node: NodeId, map: &mut [i32], counter: &mut i32) -> R<NodeId> {
        self.check_limits()?;
        match self.ast.ntype(node) {
            NT_LIST | NT_ALT => {
                for cell in self.cells(node) {
                    let car = self.ast.car(cell);
                    let n = self.noname_disable_map(car, map, counter)?;
                    self.ast.set_car(cell, n);
                }
            }
            NT_QTFR => {
                let old = self.target(node)?;
                let new = self.noname_disable_map(old, map, counter)?;
                self.ast.qtfr_mut(node).target = Some(new);
                if new != old && self.ast.ntype(new) == NT_QTFR {
                    reduce_nested_quantifier(&mut self.ast, node, new);
                }
            }
            NT_ENCLOSE => {
                let en = self.ast.enclose(node);
                if en.typ == ENCLOSE_MEMORY {
                    if en.state & NST_NAMED_GROUP != 0 {
                        *counter += 1;
                        let regnum = en.regnum as usize;
                        map[regnum] = *counter;
                        self.ast.enclose_mut(node).regnum = *counter;
                    } else if en.regnum != 0 {
                        let t = en.target.ok_or(ONIGERR_PARSER_BUG)?;
                        self.ast.nodes[node] = Node::Freed;
                        return self.noname_disable_map(t, map, counter);
                    }
                }
                let t = self.target(node)?;
                let n = self.noname_disable_map(t, map, counter)?;
                self.ast.enclose_mut(node).target = Some(n);
            }
            NT_ANCHOR => {
                if let Some(t) = self.ast.anchor(node).target {
                    let n = self.noname_disable_map(t, map, counter)?;
                    self.ast.anchor_mut(node).target = Some(n);
                }
            }
            _ => {}
        }
        Ok(node)
    }

    fn renumber_node_backref(&mut self, node: NodeId, map: &[i32], num_mem: i32) -> R<()> {
        let bn = self.ast.bref(node);
        if bn.state & NST_NAME_REF == 0 {
            return Err(ONIGERR_NUMBERED_BACKREF_OR_CALL_NOT_ALLOWED);
        }
        let mut backs = Vec::with_capacity(bn.back.len());
        for &b in &bn.back {
            if b > num_mem {
                return Err(ONIGERR_INVALID_BACKREF);
            }
            let n = map[b as usize];
            if n > 0 {
                backs.push(n);
            }
        }
        self.ast.bref_mut(node).back = backs;
        Ok(())
    }

    fn renumber_by_map(&mut self, node: NodeId, map: &[i32], num_mem: i32) -> R<()> {
        self.check_limits()?;
        match self.ast.ntype(node) {
            NT_LIST | NT_ALT => {
                for cell in self.cells(node) {
                    let car = self.ast.car(cell);
                    self.renumber_by_map(car, map, num_mem)?;
                }
            }
            NT_QTFR => {
                let t = self.target(node)?;
                self.renumber_by_map(t, map, num_mem)?;
            }
            NT_ENCLOSE => {
                let en = self.ast.enclose(node);
                if en.typ == ENCLOSE_CONDITION {
                    if en.regnum > num_mem {
                        return Err(ONIGERR_INVALID_BACKREF);
                    }
                    let n = map[en.regnum as usize];
                    self.ast.enclose_mut(node).regnum = n;
                }
                let t = self.target(node)?;
                self.renumber_by_map(t, map, num_mem)?;
            }
            NT_BREF => self.renumber_node_backref(node, map, num_mem)?,
            NT_ANCHOR => {
                if let Some(t) = self.ast.anchor(node).target {
                    self.renumber_by_map(t, map, num_mem)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn numbered_ref_check(&self, node: NodeId) -> R<()> {
        self.check_limits()?;
        match self.ast.ntype(node) {
            NT_LIST | NT_ALT => {
                for cell in self.cells(node) {
                    self.numbered_ref_check(self.ast.car(cell))?;
                }
            }
            NT_QTFR | NT_ENCLOSE => self.numbered_ref_check(self.target(node)?)?,
            NT_BREF => {
                if self.ast.bref(node).state & NST_NAME_REF == 0 {
                    return Err(ONIGERR_NUMBERED_BACKREF_OR_CALL_NOT_ALLOWED);
                }
            }
            NT_ANCHOR => {
                if let Some(t) = self.ast.anchor(node).target {
                    self.numbered_ref_check(t)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn disable_noname_group_capture(&mut self, root: NodeId) -> R<NodeId> {
        let num_mem = self.env.num_mem;
        let mut map = vec![0i32; num_mem as usize + 1];
        let mut counter = 0;
        let root = self.noname_disable_map(root, &mut map, &mut counter)?;
        self.renumber_by_map(root, &map, num_mem)?;

        let mut pos = 1;
        for (i, &new_num) in map.iter().enumerate().skip(1) {
            if new_num > 0 {
                let n = self.env.mem_nodes.get(i).copied().flatten();
                if pos < self.env.mem_nodes.len() {
                    self.env.mem_nodes[pos] = n;
                }
                pos += 1;
            }
        }

        let loc = self.env.capture_history;
        self.env.capture_history = 0;
        for i in 1..=31 {
            if bit_status_at(loc, i) {
                let n = map.get(i as usize).copied().unwrap_or(0);
                bit_status_on_at_simple(&mut self.env.capture_history, n);
            }
        }

        self.env.num_mem = self.env.num_named;
        self.num_mem = self.env.num_named;
        self.names.renumber(&map);
        Ok(root)
    }

    // ---- length analysis ----

    fn quantifiers_memory_node_info(&self, node: NodeId) -> R<i32> {
        self.check_limits()?;
        let mut r = 0;
        match self.ast.ntype(node) {
            NT_LIST | NT_ALT => {
                for cell in self.cells(node) {
                    let v = self.quantifiers_memory_node_info(self.ast.car(cell))?;
                    if v > r {
                        r = v;
                    }
                }
            }
            NT_CALL => {
                if self.ast.call(node).state & NST_RECURSION != 0 {
                    return Ok(NQ_TARGET_IS_EMPTY_REC);
                }
                r = self.quantifiers_memory_node_info(self.target(node)?)?;
            }
            NT_QTFR => {
                if self.ast.qtfr(node).upper != 0 {
                    r = self.quantifiers_memory_node_info(self.target(node)?)?;
                }
            }
            NT_ENCLOSE => match self.ast.enclose(node).typ {
                ENCLOSE_MEMORY => return Ok(NQ_TARGET_IS_EMPTY_MEM),
                ENCLOSE_OPTION | ENCLOSE_STOP_BACKTRACK | ENCLOSE_CONDITION | ENCLOSE_ABSENT => {
                    r = self.quantifiers_memory_node_info(self.target(node)?)?;
                }
                _ => {}
            },
            _ => {}
        }
        Ok(r)
    }

    fn get_min_match_length(&mut self, node: NodeId) -> R<usize> {
        self.check_limits()?;
        let mut min = 0usize;
        match self.ast.ntype(node) {
            NT_BREF => {
                let br = self.ast.bref(node);
                if br.state & NST_RECURSION != 0 {
                    return Ok(0);
                }
                let backs = br.back.clone();
                let first = *backs.first().ok_or(ONIGERR_PARSER_BUG)?;
                if first > self.env.num_mem {
                    return Err(ONIGERR_INVALID_BACKREF);
                }
                min = self.get_min_match_length(self.mem_node(first)?)?;
                for &b in &backs[1..] {
                    if b > self.env.num_mem {
                        return Err(ONIGERR_INVALID_BACKREF);
                    }
                    let tmin = self.get_min_match_length(self.mem_node(b)?)?;
                    if min > tmin {
                        min = tmin;
                    }
                }
                if self.ast.bref(node).state & NST_FOLD_VARLEN != 0 {
                    min = min.min(self.enc.min_len());
                }
            }
            NT_CALL => {
                let t = self.target(node)?;
                if self.ast.call(node).state & NST_RECURSION != 0 {
                    let en = self.ast.enclose(t);
                    if en.state & NST_MIN_FIXED != 0 {
                        min = en.min_len;
                    }
                } else {
                    min = self.get_min_match_length(t)?;
                }
            }
            NT_LIST => {
                let mut list = Some(node);
                while let Some(cell) = list {
                    list = self.ast.cdr(cell);
                    let tmin = self.get_min_match_length(self.ast.car(cell))?;
                    min = distance_add(min, tmin);
                }
            }
            NT_ALT => {
                for (i, cell) in self.cells(node).into_iter().enumerate() {
                    let tmin = self.get_min_match_length(self.ast.car(cell))?;
                    if i == 0 || min > tmin {
                        min = tmin;
                    }
                }
            }
            NT_STR => {
                let sn = self.ast.str(node);
                min = if sn.is_dont_get_opt_info() {
                    case_fold_rem_string_min_len(self.enc, &sn.s)
                } else {
                    sn.s.len()
                };
            }
            NT_CTYPE | NT_CCLASS | NT_CANY => min = 1,
            NT_QTFR => {
                let (lower, t) = (self.ast.qtfr(node).lower, self.target(node)?);
                if lower > 0 {
                    min = self.get_min_match_length(t)?;
                    min = distance_multiply(min, lower);
                }
            }
            NT_ENCLOSE => {
                let en = self.ast.enclose(node);
                match en.typ {
                    ENCLOSE_MEMORY => {
                        if en.state & NST_MIN_FIXED != 0 {
                            min = en.min_len;
                        } else if en.state & NST_MARK1 != 0 {
                            min = 0; /* recursive */
                        } else {
                            let t = self.target(node)?;
                            self.set_enclose_status(node, NST_MARK1);
                            let r = self.get_min_match_length(t);
                            self.clear_enclose_status(node, NST_MARK1);
                            min = r?;
                            let en = self.ast.enclose_mut(node);
                            en.min_len = min;
                            en.state |= NST_MIN_FIXED;
                        }
                    }
                    ENCLOSE_OPTION | ENCLOSE_STOP_BACKTRACK | ENCLOSE_CONDITION => {
                        min = self.get_min_match_length(self.target(node)?)?;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        Ok(min)
    }

    fn get_max_match_length(&mut self, node: NodeId) -> R<usize> {
        self.check_limits()?;
        let mut max = 0usize;
        match self.ast.ntype(node) {
            NT_LIST => {
                let mut list = Some(node);
                while let Some(cell) = list {
                    list = self.ast.cdr(cell);
                    let tmax = self.get_max_match_length(self.ast.car(cell))?;
                    max = distance_add(max, tmax);
                }
            }
            NT_ALT => {
                for cell in self.cells(node) {
                    let tmax = self.get_max_match_length(self.ast.car(cell))?;
                    if max < tmax {
                        max = tmax;
                    }
                }
            }
            NT_STR => {
                let sn = self.ast.str(node);
                max = if sn.is_dont_get_opt_info() {
                    // Case folded: a character of the subject can be longer.
                    self.enc.max_len().saturating_mul(self.enc.strlen(&sn.s, 0, sn.s.len()))
                } else {
                    sn.s.len()
                };
            }
            NT_CTYPE | NT_CCLASS | NT_CANY => max = self.enc.max_len(),
            NT_BREF => {
                let br = self.ast.bref(node);
                if br.state & NST_RECURSION != 0 {
                    return Ok(INF);
                }
                for b in br.back.clone() {
                    if b > self.env.num_mem {
                        return Err(ONIGERR_INVALID_BACKREF);
                    }
                    let tmax = self.get_max_match_length(self.mem_node(b)?)?;
                    if max < tmax {
                        max = tmax;
                    }
                }
                if self.ast.bref(node).state & NST_FOLD_VARLEN != 0 {
                    max = distance_multiply(max, self.enc.max_len() as i32);
                }
            }
            NT_CALL => {
                if self.ast.call(node).state & NST_RECURSION == 0 {
                    max = self.get_max_match_length(self.target(node)?)?;
                } else {
                    max = INF;
                }
            }
            NT_QTFR => {
                let (upper, t) = (self.ast.qtfr(node).upper, self.target(node)?);
                if upper != 0 {
                    max = self.get_max_match_length(t)?;
                    if max != 0 {
                        max = if !is_repeat_infinite(upper) { distance_multiply(max, upper) } else { INF };
                    }
                }
            }
            NT_ENCLOSE => {
                let en = self.ast.enclose(node);
                match en.typ {
                    ENCLOSE_MEMORY => {
                        if en.state & NST_MAX_FIXED != 0 {
                            max = en.max_len;
                        } else if en.state & NST_MARK1 != 0 {
                            max = INF;
                        } else {
                            let t = self.target(node)?;
                            self.set_enclose_status(node, NST_MARK1);
                            let r = self.get_max_match_length(t);
                            self.clear_enclose_status(node, NST_MARK1);
                            max = r?;
                            let en = self.ast.enclose_mut(node);
                            en.max_len = max;
                            en.state |= NST_MAX_FIXED;
                        }
                    }
                    ENCLOSE_OPTION | ENCLOSE_STOP_BACKTRACK | ENCLOSE_CONDITION => {
                        max = self.get_max_match_length(self.target(node)?)?;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        Ok(max)
    }

    /// `get_char_length_tree1`.
    fn get_char_length_tree1(&mut self, node: NodeId, level: i32) -> Result<i32, CharLenError> {
        self.check_limits()?;
        let level = level + 1;
        let mut len: i32 = 0;
        match self.ast.ntype(node) {
            NT_LIST => {
                for cell in self.cells(node) {
                    let tlen = self.get_char_length_tree1(self.ast.car(cell), level)?;
                    len = len.checked_add(tlen).ok_or(ONIGERR_INVALID_LOOK_BEHIND_PATTERN)?;
                }
            }
            NT_ALT => {
                let cells = self.cells(node);
                let tlen = self.get_char_length_tree1(self.ast.car(cells[0]), level)?;
                let mut varlen = false;
                for &cell in &cells[1..] {
                    let tlen2 = self.get_char_length_tree1(self.ast.car(cell), level)?;
                    if tlen != tlen2 {
                        varlen = true;
                    }
                }
                if varlen {
                    return Err(if level == 1 { CharLenError::TopAltVarLen } else { CharLenError::VarLen });
                }
                len = tlen;
            }
            NT_STR => {
                let s = &self.ast.str(node).s;
                let mut p = 0;
                let mut n = 0usize;
                while p < s.len() {
                    p += self.enc.enclen(s, p, s.len());
                    n += 1;
                }
                len = i32::try_from(n).map_err(|_| ONIGERR_INVALID_LOOK_BEHIND_PATTERN)?;
            }
            NT_QTFR => {
                let qn = self.ast.qtfr(node);
                if qn.lower == qn.upper {
                    let lower = qn.lower;
                    let tlen = self.get_char_length_tree1(self.target(node)?, level)?;
                    len = tlen.checked_mul(lower).ok_or(ONIGERR_INVALID_LOOK_BEHIND_PATTERN)?;
                } else {
                    return Err(CharLenError::VarLen);
                }
            }
            NT_CALL => {
                if self.ast.call(node).state & NST_RECURSION == 0 {
                    len = self.get_char_length_tree1(self.target(node)?, level)?;
                } else {
                    return Err(CharLenError::VarLen);
                }
            }
            NT_CTYPE | NT_CCLASS | NT_CANY => len = 1,
            NT_ENCLOSE => {
                let en = self.ast.enclose(node);
                match en.typ {
                    ENCLOSE_MEMORY => {
                        if en.state & NST_CLEN_FIXED != 0 {
                            len = en.char_len;
                        } else {
                            len = self.get_char_length_tree1(self.target(node)?, level)?;
                            let en = self.ast.enclose_mut(node);
                            en.char_len = len;
                            en.state |= NST_CLEN_FIXED;
                        }
                    }
                    ENCLOSE_OPTION | ENCLOSE_STOP_BACKTRACK | ENCLOSE_CONDITION => {
                        len = self.get_char_length_tree1(self.target(node)?, level)?;
                    }
                    _ => {}
                }
            }
            NT_ANCHOR => {}
            _ => return Err(CharLenError::VarLen),
        }
        Ok(len)
    }

    fn get_char_length_tree(&mut self, node: NodeId) -> Result<i32, CharLenError> {
        self.get_char_length_tree1(node, 0)
    }

    fn check_type_tree(&self, node: NodeId, type_mask: i32, enclose_mask: i32, anchor_mask: i32) -> R<i32> {
        self.check_limits()?;
        let typ = self.ast.ntype(node);
        if ntype2bit(typ) & type_mask == 0 {
            return Ok(1);
        }
        let mut r = 0;
        match typ {
            NT_LIST | NT_ALT => {
                for cell in self.cells(node) {
                    r = self.check_type_tree(self.ast.car(cell), type_mask, enclose_mask, anchor_mask)?;
                    if r != 0 {
                        break;
                    }
                }
            }
            NT_QTFR => r = self.check_type_tree(self.target(node)?, type_mask, enclose_mask, anchor_mask)?,
            NT_ENCLOSE => {
                let en = self.ast.enclose(node);
                if en.typ & enclose_mask == 0 {
                    return Ok(1);
                }
                r = self.check_type_tree(self.target(node)?, type_mask, enclose_mask, anchor_mask)?;
            }
            NT_ANCHOR => {
                let an = self.ast.anchor(node);
                if an.typ & anchor_mask == 0 {
                    return Ok(1);
                }
                if let Some(t) = an.target {
                    r = self.check_type_tree(t, type_mask, enclose_mask, anchor_mask)?;
                }
            }
            _ => {}
        }
        Ok(r)
    }

    // ---- subexpression calls (USE_SUBEXP_CALL) ----

    fn is_lookaround(typ: i32) -> bool {
        matches!(typ, ANCHOR_PREC_READ | ANCHOR_PREC_READ_NOT | ANCHOR_LOOK_BEHIND | ANCHOR_LOOK_BEHIND_NOT)
    }

    fn subexp_inf_recursive_check(&mut self, node: NodeId, head: bool) -> R<i32> {
        self.check_limits()?;
        let mut head = head;
        let mut r = 0;
        match self.ast.ntype(node) {
            NT_LIST => {
                for cell in self.cells(node) {
                    let car = self.ast.car(cell);
                    let ret = self.subexp_inf_recursive_check(car, head)?;
                    if ret == RECURSION_INFINITE {
                        return Ok(ret);
                    }
                    r |= ret;
                    if head {
                        let min = self.get_min_match_length(car)?;
                        if min != 0 {
                            head = false;
                        }
                    }
                }
            }
            NT_ALT => {
                r = RECURSION_EXIST;
                for cell in self.cells(node) {
                    let ret = self.subexp_inf_recursive_check(self.ast.car(cell), head)?;
                    if ret == RECURSION_INFINITE {
                        return Ok(ret);
                    }
                    r &= ret;
                }
            }
            NT_QTFR => {
                r = self.subexp_inf_recursive_check(self.target(node)?, head)?;
                if r == RECURSION_EXIST && self.ast.qtfr(node).lower == 0 {
                    r = 0;
                }
            }
            NT_ANCHOR => {
                if Self::is_lookaround(self.ast.anchor(node).typ) {
                    r = self.subexp_inf_recursive_check(self.target(node)?, head)?;
                }
            }
            NT_CALL => r = self.subexp_inf_recursive_check(self.target(node)?, head)?,
            NT_ENCLOSE => {
                let st = self.enclose_state(node);
                if st & NST_MARK2 != 0 {
                    return Ok(0);
                } else if st & NST_MARK1 != 0 {
                    return Ok(if !head { RECURSION_EXIST } else { RECURSION_INFINITE });
                } else {
                    let t = self.target(node)?;
                    self.set_enclose_status(node, NST_MARK2);
                    let ret = self.subexp_inf_recursive_check(t, head);
                    self.clear_enclose_status(node, NST_MARK2);
                    r = ret?;
                }
            }
            _ => {}
        }
        Ok(r)
    }

    fn subexp_inf_recursive_check_trav(&mut self, node: NodeId) -> R<()> {
        self.check_limits()?;
        match self.ast.ntype(node) {
            NT_LIST | NT_ALT => {
                for cell in self.cells(node) {
                    self.subexp_inf_recursive_check_trav(self.ast.car(cell))?;
                }
            }
            NT_QTFR => self.subexp_inf_recursive_check_trav(self.target(node)?)?,
            NT_ANCHOR => {
                if Self::is_lookaround(self.ast.anchor(node).typ) {
                    self.subexp_inf_recursive_check_trav(self.target(node)?)?;
                }
            }
            NT_ENCLOSE => {
                let t = self.target(node)?;
                if self.enclose_state(node) & NST_RECURSION != 0 {
                    self.set_enclose_status(node, NST_MARK1);
                    if self.subexp_inf_recursive_check(t, true)? > 0 {
                        return Err(ONIGERR_NEVER_ENDING_RECURSION);
                    }
                    self.clear_enclose_status(node, NST_MARK1);
                }
                self.subexp_inf_recursive_check_trav(t)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn subexp_recursive_check(&mut self, node: NodeId) -> R<i32> {
        self.check_limits()?;
        let mut r = 0;
        match self.ast.ntype(node) {
            NT_LIST | NT_ALT => {
                for cell in self.cells(node) {
                    r |= self.subexp_recursive_check(self.ast.car(cell))?;
                }
            }
            NT_QTFR => r = self.subexp_recursive_check(self.target(node)?)?,
            NT_ANCHOR => {
                if Self::is_lookaround(self.ast.anchor(node).typ) {
                    r = self.subexp_recursive_check(self.target(node)?)?;
                }
            }
            NT_CALL => {
                r = self.subexp_recursive_check(self.target(node)?)?;
                if r != 0 {
                    self.ast.call_mut(node).state |= NST_RECURSION;
                }
            }
            NT_ENCLOSE => {
                let st = self.enclose_state(node);
                if st & NST_MARK2 != 0 {
                    return Ok(0);
                } else if st & NST_MARK1 != 0 {
                    return Ok(1); /* recursion */
                } else {
                    let t = self.target(node)?;
                    self.set_enclose_status(node, NST_MARK2);
                    let ret = self.subexp_recursive_check(t);
                    self.clear_enclose_status(node, NST_MARK2);
                    r = ret?;
                }
            }
            _ => {}
        }
        Ok(r)
    }

    fn subexp_recursive_check_trav(&mut self, node: NodeId) -> R<i32> {
        self.check_limits()?;
        let mut r = 0;
        match self.ast.ntype(node) {
            NT_LIST | NT_ALT => {
                for cell in self.cells(node) {
                    let ret = self.subexp_recursive_check_trav(self.ast.car(cell))?;
                    if ret == FOUND_CALLED_NODE {
                        r = FOUND_CALLED_NODE;
                    }
                }
            }
            NT_QTFR => {
                r = self.subexp_recursive_check_trav(self.target(node)?)?;
                let qn = self.ast.qtfr_mut(node);
                if qn.upper == 0 && r == FOUND_CALLED_NODE {
                    qn.is_referred = true;
                }
            }
            NT_ANCHOR => {
                if Self::is_lookaround(self.ast.anchor(node).typ) {
                    r = self.subexp_recursive_check_trav(self.target(node)?)?;
                }
            }
            NT_ENCLOSE => {
                let t = self.target(node)?;
                let st = self.enclose_state(node);
                if st & NST_RECURSION == 0 && st & NST_CALLED != 0 {
                    self.set_enclose_status(node, NST_MARK1);
                    let ret = self.subexp_recursive_check(t);
                    self.clear_enclose_status(node, NST_MARK1);
                    if ret? != 0 {
                        self.set_enclose_status(node, NST_RECURSION);
                    }
                }
                r = self.subexp_recursive_check_trav(t)?;
                if self.enclose_state(node) & NST_CALLED != 0 {
                    r |= FOUND_CALLED_NODE;
                }
            }
            _ => {}
        }
        Ok(r)
    }

    fn setup_subexp_call(&mut self, node: NodeId) -> R<()> {
        self.check_limits()?;
        match self.ast.ntype(node) {
            NT_LIST | NT_ALT => {
                for cell in self.cells(node) {
                    self.setup_subexp_call(self.ast.car(cell))?;
                }
            }
            NT_QTFR | NT_ENCLOSE => self.setup_subexp_call(self.target(node)?)?,
            NT_CALL => {
                let cn = self.ast.call(node);
                let name = cn.name.clone();
                let gnum = cn.group_num;
                let group_num = if gnum != 0 {
                    if self.env.num_named > 0
                        && SYNTAX_RUBY.bv(ONIG_SYN_CAPTURE_ONLY_NAMED_GROUP)
                        && self.env.option & ONIG_OPTION_CAPTURE_GROUP == 0
                    {
                        return Err(ONIGERR_NUMBERED_BACKREF_OR_CALL_NOT_ALLOWED);
                    }
                    if gnum > self.env.num_mem {
                        self.set_error_string(&name);
                        return Err(ONIGERR_UNDEFINED_GROUP_REFERENCE);
                    }
                    gnum
                } else if name.is_empty() {
                    gnum
                } else {
                    let refs = match self.names.find(&name) {
                        Some(e) if !e.back_refs.is_empty() => e.back_refs.clone(),
                        _ => {
                            self.set_error_string(&name);
                            return Err(ONIGERR_UNDEFINED_NAME_REFERENCE);
                        }
                    };
                    if refs.len() > 1 && !SYNTAX_RUBY.bv(ONIG_SYN_ALLOW_MULTIPLEX_DEFINITION_NAME_CALL) {
                        self.set_error_string(&name);
                        return Err(ONIGERR_MULTIPLEX_DEFINITION_NAME_CALL);
                    }
                    refs[0]
                };
                let target = match self.env.mem_node(group_num) {
                    Some(t) => t,
                    None => {
                        self.set_error_string(&name);
                        return Err(ONIGERR_UNDEFINED_NAME_REFERENCE);
                    }
                };
                let cn = self.ast.call_mut(node);
                cn.group_num = group_num;
                cn.target = Some(target);
                self.set_enclose_status(target, NST_CALLED);
                bit_status_on_at(&mut self.env.bt_mem_start, group_num);
            }
            NT_ANCHOR => {
                if Self::is_lookaround(self.ast.anchor(node).typ) {
                    self.setup_subexp_call(self.target(node)?)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    // ---- setup_tree ----

    /// (?<=A|B) ==> (?<=A)|(?<=B)
    /// (?<!A|B) ==> (?<!A)(?<!B)
    fn divide_look_behind_alternatives(&mut self, node: NodeId) -> R<()> {
        let anc_type = self.ast.anchor(node).typ;
        let head = self.target(node)?;
        let np = self.ast.car(head);
        self.ast.swap(node, head);
        self.ast.set_car(node, head);
        self.ast.anchor_mut(head).target = Some(np);

        let mut np = node;
        while let Some(next) = self.ast.cdr(np) {
            np = next;
            let insert_node = self.ast.new_anchor(anc_type);
            let car = self.ast.car(np);
            self.ast.anchor_mut(insert_node).target = Some(car);
            self.ast.set_car(np, insert_node);
        }

        if anc_type == ANCHOR_LOOK_BEHIND_NOT {
            let mut np = Some(node);
            while let Some(n) = np {
                let (car, cdr) = (self.ast.car(n), self.ast.cdr(n));
                self.ast.nodes[n] = Node::List { car, cdr }; /* alt -> list */
                np = cdr;
            }
        }
        Ok(())
    }

    fn setup_look_behind(&mut self, node: NodeId) -> R<()> {
        let t = self.target(node)?;
        match self.get_char_length_tree(t) {
            Ok(len) => {
                self.ast.anchor_mut(node).char_len = len;
                Ok(())
            }
            Err(CharLenError::VarLen) => Err(ONIGERR_INVALID_LOOK_BEHIND_PATTERN),
            Err(CharLenError::TopAltVarLen) => {
                if SYNTAX_RUBY.bv(ONIG_SYN_DIFFERENT_LEN_ALT_LOOK_BEHIND) {
                    self.divide_look_behind_alternatives(node)
                } else {
                    Err(ONIGERR_INVALID_LOOK_BEHIND_PATTERN)
                }
            }
            Err(CharLenError::Error(e)) => Err(e),
        }
    }

    fn update_string_node_case_fold(&mut self, node: NodeId) {
        let s = std::mem::take(&mut self.ast.str_mut(node).s);
        let mut out = Bytes::default();
        let mut p = 0;
        if self.enc.is_utf8() {
            while p < s.len() {
                out.extend_from_slice(crate::unicode::fold(&s, &mut p));
            }
        } else {
            let mut buf = [0u8; ONIGENC_MBC_CASE_FOLD_MAXLEN];
            while p < s.len() {
                let n = self.enc.mbc_case_fold(self.case_fold_flag, &s, &mut p, s.len(), &mut buf);
                out.extend_from_slice(&buf[..n]);
            }
        }
        // onig_node_str_set clears the flags too.
        let sn = self.ast.str_mut(node);
        sn.s = out;
        sn.flag = 0;
    }

    fn expand_case_fold_make_rem_string(&mut self, s: &[u8]) -> NodeId {
        let node = self.ast.new_str(s);
        self.update_string_node_case_fold(node);
        self.ast.str_mut(node).flag |= NSTR_AMBIG | NSTR_DONT_GET_OPT_INFO;
        node
    }

    fn expand_case_fold_string_alt(
        &mut self,
        items: &[CaseFoldCodeItem],
        s: &[u8],
        p: usize,
        slen: usize,
    ) -> R<(NodeId, bool)> {
        let end = s.len();
        let varlen = items.iter().any(|it| usize::try_from(it.byte_len) != Ok(slen));

        let snode = self.ast.new_str(&s[p..p + slen]);
        let mut anode = self.ast.new_alt(snode, None);
        let (rnode, mut var_anode) = if varlen {
            let xnode = self.ast.new_list(anode, None);
            let va = self.ast.new_alt(xnode, None);
            (va, Some(va))
        } else {
            (anode, None)
        };

        for item in items {
            let mut buf = [0; 3 * ONIGENC_CODE_TO_MBC_MAXLEN];
            let mut used = 0;
            for &code in &item.code[..usize::try_from(item.code_len).unwrap_or(0)] {
                let dst = &mut buf[used..used + ONIGENC_CODE_TO_MBC_MAXLEN];
                let len = self.enc.code_to_mbc(code, dst.try_into().unwrap());
                used += usize::try_from(len).map_err(|_| len)?;
            }
            let bytes = Bytes::from(&buf[..used]);
            let snode = self.ast.add(Node::Str(StrNode { s: bytes, flag: 0 }));

            let byte_len = usize::try_from(item.byte_len).unwrap_or(0);
            if byte_len != slen {
                let q = p + byte_len;
                let car = if q < end {
                    let rem = self.expand_case_fold_make_rem_string(&s[q..end]);
                    let xnode = self.list_add(None, snode);
                    self.list_add(Some(xnode), rem);
                    xnode
                } else {
                    snode
                };
                let an = self.ast.new_alt(car, None);
                let va = var_anode.ok_or(ONIGERR_PARSER_BUG)?;
                self.ast.set_cdr(va, Some(an));
                var_anode = Some(an);
            } else {
                let an = self.ast.new_alt(snode, None);
                self.ast.set_cdr(anode, Some(an));
                anode = an;
            }
        }
        Ok((rnode, varlen))
    }

    fn expand_case_fold_string(&mut self, node: NodeId, state: i32) -> R<()> {
        let sn = self.ast.str(node);
        if sn.is_ambig() || sn.s.is_empty() {
            return Ok(());
        }
        let s = sn.s.clone();
        let end = s.len();
        let is_in_look_behind = state & IN_LOOK_BEHIND != 0;

        let mut top_root: Option<NodeId> = None;
        let mut root: Option<NodeId> = None;
        let mut prev_node: Option<NodeId> = None;
        let mut snode: Option<NodeId> = None;
        let mut alt_num: usize = 1;
        let mut p = 0;
        let mut items = [CaseFoldCodeItem::default(); ONIGENC_GET_CASE_FOLD_CODES_MAX_NUM];
        while p < end {
            let fixed = if self.enc.is_utf8() { crate::unicode::fixed_fold(&s[p..]) } else { None };
            let n = if fixed.is_some() {
                0
            } else {
                self.enc.get_case_fold_codes_by_str(self.case_fold_flag, &s, p, end, &mut items)
            };
            let n = usize::try_from(n).map_err(|_| n)?;
            let items = &items[..n];
            let len = fixed.map_or_else(|| self.enc.enclen(&s, p, end), <[u8]>::len);

            let varlen = items.iter().any(|it| {
                usize::try_from(it.byte_len) != Ok(len)
                    || it.code_len != 1
                    || usize::try_from(self.enc.code_to_mbclen(it.code[0])) != Ok(len)
            });
            if !varlen || is_in_look_behind {
                let sn = match snode {
                    Some(sn) => sn,
                    None => {
                        if root.is_none() {
                            if let Some(pn) = prev_node {
                                let l = self.list_add(None, pn);
                                top_root = Some(l);
                                root = Some(l);
                            }
                        }
                        let sn = self.ast.new_str(&[]);
                        prev_node = Some(sn);
                        snode = Some(sn);
                        if let Some(r) = root {
                            self.list_add(Some(r), sn);
                        }
                        sn
                    }
                };
                if let Some(bytes) = fixed {
                    self.ast.str_mut(sn).s.extend_from_slice(bytes);
                } else if self.enc.is_utf8() {
                    self.ast.str_mut(sn).s.extend_from_slice(crate::unicode::fold(&s, &mut p));
                    continue;
                } else {
                    self.ast.str_mut(sn).s.extend_from_slice(&s[p..p + len]);
                }
            } else {
                alt_num = alt_num.saturating_mul(n + 1);
                if alt_num > THRESHOLD_CASE_FOLD_ALT_FOR_EXPANSION {
                    break;
                }
                if let Some(sn) = snode {
                    if !self.enc.is_utf8() {
                        self.update_string_node_case_fold(sn);
                    }
                    self.ast.str_mut(sn).flag |= NSTR_AMBIG;
                }
                if root.is_none() {
                    if let Some(pn) = prev_node {
                        let l = self.list_add(None, pn);
                        top_root = Some(l);
                        root = Some(l);
                    }
                }

                let (pn, varlen) = self.expand_case_fold_string_alt(items, &s, p, len)?;
                prev_node = Some(pn);
                if varlen {
                    match root {
                        None => top_root = Some(pn),
                        Some(r) => {
                            self.list_add(Some(r), pn);
                        }
                    }
                    root = Some(self.ast.car(pn));
                } else if let Some(r) = root {
                    self.list_add(Some(r), pn);
                }
                snode = None;
            }
            p += len;
        }
        if let Some(sn) = snode {
            if !self.enc.is_utf8() {
                self.update_string_node_case_fold(sn);
            }
            self.ast.str_mut(sn).flag |= NSTR_AMBIG;
        }

        if p < end {
            let srem = self.expand_case_fold_make_rem_string(&s[p..end]);
            if root.is_none() {
                if let Some(pn) = prev_node {
                    let l = self.list_add(None, pn);
                    top_root = Some(l);
                    root = Some(l);
                }
            }
            match root {
                None => prev_node = Some(srem),
                Some(r) => {
                    self.list_add(Some(r), srem);
                }
            }
        }

        /* ending */
        let top = top_root.or(prev_node).ok_or(ONIGERR_PARSER_BUG)?;
        self.ast.swap(node, top);
        self.ast.nodes[top] = Node::Freed;
        Ok(())
    }

    /// setup_tree does the following work.
    ///  1. check empty loop. (set qn->target_empty_info)
    ///  2. expand ignore-case in char class.
    ///  3. set memory status bit flags. (reg->mem_stats)
    ///  4. find invalid patterns in look-behind.
    ///  5. expand repeated string.
    fn setup_tree(&mut self, node: NodeId, state: i32) -> R<()> {
        self.check_limits()?;
        match self.ast.ntype(node) {
            NT_LIST => {
                let mut list = Some(node);
                while let Some(cell) = list {
                    list = self.ast.cdr(cell);
                    self.setup_tree(self.ast.car(cell), state)?;
                }
            }
            NT_ALT => {
                let mut list = Some(node);
                while let Some(cell) = list {
                    list = self.ast.cdr(cell);
                    self.setup_tree(self.ast.car(cell), state | IN_ALT)?;
                }
            }
            NT_STR => {
                if is_ignorecase(self.options) && !self.ast.str(node).is_raw() {
                    self.expand_case_fold_string(node, state)?;
                }
            }
            NT_BREF => {
                let br = self.ast.bref(node);
                let nest = br.state & NST_NEST_LEVEL != 0;
                for p in br.back.clone() {
                    if p > self.env.num_mem {
                        return Err(ONIGERR_INVALID_BACKREF);
                    }
                    bit_status_on_at(&mut self.env.backrefed_mem, p);
                    bit_status_on_at(&mut self.env.bt_mem_start, p);
                    if nest {
                        bit_status_on_at(&mut self.env.bt_mem_end, p);
                    }
                    let m = self.mem_node(p)?;
                    self.set_enclose_status(m, NST_MEM_BACKREFED);
                }
            }
            NT_QTFR => return self.setup_qtfr(node, state),
            NT_ENCLOSE => {
                let en = self.ast.enclose(node);
                let t = en.target.ok_or(ONIGERR_PARSER_BUG)?;
                match en.typ {
                    ENCLOSE_OPTION => {
                        let options = self.options;
                        self.options = en.option;
                        let r = self.setup_tree(t, state);
                        self.options = options;
                        r?;
                    }
                    ENCLOSE_MEMORY => {
                        let mut state = state;
                        let (regnum, est) = (en.regnum, en.state);
                        if state & (IN_ALT | IN_NOT | IN_VAR_REPEAT | IN_CALL) != 0 {
                            bit_status_on_at(&mut self.env.bt_mem_start, regnum);
                        }
                        if est & NST_CALLED != 0 {
                            state |= IN_CALL;
                        }
                        if est & NST_RECURSION != 0 {
                            state |= IN_RECCALL;
                        } else if state & IN_RECCALL != 0 {
                            self.set_enclose_status(node, NST_RECURSION);
                        }
                        self.setup_tree(t, state)?;
                    }
                    ENCLOSE_STOP_BACKTRACK => self.setup_tree(t, state)?,
                    ENCLOSE_CONDITION => {
                        if en.state & NST_NAME_REF == 0
                            && self.env.num_named > 0
                            && SYNTAX_RUBY.bv(ONIG_SYN_CAPTURE_ONLY_NAMED_GROUP)
                            && self.env.option & ONIG_OPTION_CAPTURE_GROUP == 0
                        {
                            return Err(ONIGERR_NUMBERED_BACKREF_OR_CALL_NOT_ALLOWED);
                        }
                        if en.regnum > self.env.num_mem {
                            return Err(ONIGERR_INVALID_BACKREF);
                        }
                        self.setup_tree(t, state)?;
                    }
                    ENCLOSE_ABSENT => self.setup_tree(t, state)?,
                    _ => {}
                }
            }
            NT_ANCHOR => {
                let an = self.ast.anchor(node);
                match an.typ {
                    ANCHOR_PREC_READ => self.setup_tree(self.target(node)?, state)?,
                    ANCHOR_PREC_READ_NOT => self.setup_tree(self.target(node)?, state | IN_NOT)?,
                    ANCHOR_LOOK_BEHIND => {
                        let t = self.target(node)?;
                        let r = self.check_type_tree(t, ALLOWED_TYPE_IN_LB, ALLOWED_ENCLOSE_IN_LB, ALLOWED_ANCHOR_IN_LB)?;
                        if r > 0 {
                            return Err(ONIGERR_INVALID_LOOK_BEHIND_PATTERN);
                        }
                        self.setup_tree(t, state | IN_LOOK_BEHIND)?;
                        self.setup_look_behind(node)?;
                    }
                    ANCHOR_LOOK_BEHIND_NOT => {
                        let t = self.target(node)?;
                        let r = self.check_type_tree(
                            t,
                            ALLOWED_TYPE_IN_LB,
                            ALLOWED_ENCLOSE_IN_LB_NOT,
                            ALLOWED_ANCHOR_IN_LB_NOT,
                        )?;
                        if r > 0 {
                            return Err(ONIGERR_INVALID_LOOK_BEHIND_PATTERN);
                        }
                        self.setup_tree(t, state | IN_NOT | IN_LOOK_BEHIND)?;
                        self.setup_look_behind(node)?;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn setup_qtfr(&mut self, node: NodeId, state: i32) -> R<()> {
        let mut state = state;
        let target = self.target(node)?;
        // Nonempty literal alternatives need neither empty-loop checks
        // nor capture bookkeeping. Case folding can change their shape.
        if !is_ignorecase(self.options) && self.ast.ntype(target) == NT_ALT {
            let mut branch = Some(target);
            while let Some(cell) = branch {
                let item = self.ast.car(cell);
                if self.ast.ntype(item) != NT_STR || self.ast.str(item).s.is_empty() {
                    break;
                }
                self.check_limits()?;
                branch = self.ast.cdr(cell);
            }
            if branch.is_none() {
                return Ok(());
            }
        }
        let qn = self.ast.qtfr(node);
        if is_repeat_infinite(qn.upper) || qn.upper >= 1 {
            let d = self.get_min_match_length(target)?;
            if d == 0 {
                self.ast.qtfr_mut(node).target_empty_info = NQ_TARGET_IS_EMPTY;
                let r = self.quantifiers_memory_node_info(target)?;
                if r > 0 {
                    self.ast.qtfr_mut(node).target_empty_info = r;
                }
            }
        }

        let qn = self.ast.qtfr(node);
        if qn.lower != qn.upper {
            state |= IN_VAR_REPEAT;
        }
        self.setup_tree(target, state)?;

        /* expand string */
        if self.ast.ntype(target) == NT_STR {
            let qn = self.ast.qtfr(node);
            if qn.lower > 1 {
                let n = qn.lower;
                let sn = self.ast.str(target).clone();
                let len = sn.s.len();
                let np = self.ast.new_str(&sn.s);
                self.ast.str_mut(np).flag = sn.flag;

                let mut i: i32 = 1;
                while i < n && (i as usize + 1) * len <= EXPAND_STRING_MAX_LENGTH {
                    self.ast.str_mut(np).s.extend_from_slice(&sn.s);
                    i += 1;
                }
                let qn = self.ast.qtfr(node);
                if i < qn.upper || is_repeat_infinite(qn.upper) {
                    let qn = self.ast.qtfr_mut(node);
                    qn.lower -= i;
                    if !is_repeat_infinite(qn.upper) {
                        qn.upper -= i;
                    }
                    let np1 = self.ast.new_list(np, None);
                    self.ast.swap(np1, node);
                    self.list_add(Some(node), np1);
                } else {
                    self.ast.swap(np, node);
                    self.ast.nodes[np] = Node::Freed;
                }
                return Ok(());
            }
        }
        Ok(())
    }

    /// Whether a lookbehind for `node` can take fewer characters than it goes
    /// back, as one can fold to what several do.
    pub(crate) fn falls_short(&mut self, node: Option<NodeId>) -> R<bool> {
        self.check_limits()?;
        let Some(node) = node else { return Ok(false) };
        Ok(match self.ast.ntype(node) {
            NT_STR => {
                let sn = self.ast.str(node);
                let (s, end) = (&sn.s, sn.s.len());
                let mut items = [CaseFoldCodeItem::default(); ONIGENC_GET_CASE_FOLD_CODES_MAX_NUM];
                let mut p = 0;
                while sn.is_ambig() && p < end {
                    let len = self.enc.enclen(s, p, end);
                    let n = self.enc.get_case_fold_codes_by_str(self.case_fold_flag, s, p, end, &mut items);
                    if items.iter().take(usize::try_from(n).map_err(|_| n)?).any(|item| item.byte_len as usize > len) {
                        return Ok(true);
                    }
                    p += len;
                }
                false
            }
            NT_LIST | NT_ALT => {
                for cell in self.cells(node) {
                    if self.falls_short(Some(self.ast.car(cell)))? {
                        return Ok(true);
                    }
                }
                // What is called can have become longer than it was.
                self.ast.ntype(node) == NT_ALT && self.get_char_length_tree(node).is_err()
            }
            NT_QTFR | NT_CALL | NT_ENCLOSE => self.falls_short(self.ast.target(node))?,
            _ => false,
        })
    }

    pub(crate) fn look_behind_char_len(&mut self, node: NodeId) -> R<i32> {
        let an = self.ast.anchor(node);
        if an.char_len < 0 {
            let t = self.target(node)?;
            self.get_char_length_tree(t).map_err(|e| match e {
                CharLenError::Error(RB_REGEXP_STACK_OVERFLOW) => RB_REGEXP_STACK_OVERFLOW,
                _ => ONIGERR_INVALID_LOOK_BEHIND_PATTERN,
            })
        } else {
            Ok(an.char_len)
        }
    }

    // ---- optimizer ----

    fn optimize_node_left(&mut self, node: NodeId, opt: &mut NodeOptInfo, env: &mut OptEnv) -> R<()> {
        self.check_limits()?;
        opt.clear();
        opt.set_bound(env);
        let enc = self.enc;

        match self.ast.ntype(node) {
            NT_LIST => {
                let mut nenv = *env;
                let mut nopt = self.take_opt();
                let mut list = Some(node);
                while let Some(cell) = list {
                    list = self.ast.cdr(cell);
                    self.optimize_node_left(self.ast.car(cell), &mut nopt, &mut nenv)?;
                    nenv.mmd.add(&nopt.len);
                    nenv.newline |= nopt.newline;
                    opt.concat_left(enc, &mut nopt);
                }
                self.opt_pool.push(nopt);
            }
            NT_ALT => {
                self.optimize_node_left(self.ast.car(node), opt, env)?;
                let mut nopt = self.take_opt();
                let mut list = self.ast.cdr(node);
                while let Some(cell) = list {
                    list = self.ast.cdr(cell);
                    self.optimize_node_left(self.ast.car(cell), &mut nopt, env)?;
                    opt.alt_merge(&nopt, enc);
                }
                self.opt_pool.push(nopt);
            }
            NT_STR => {
                let sn = self.ast.str(node);
                let slen = sn.s.len();
                opt.newline = sn.s.contains(&b'\n');
                if !sn.is_ambig() {
                    opt.exb.concat_str(&sn.s, enc);
                    opt.exb.ignore_case = 0;
                    if slen > 0 {
                        opt.map.add_char(sn.s[0], enc);
                    }
                    opt.len.set(slen, slen);
                } else {
                    let (min, max) = if sn.is_dont_get_opt_info() {
                        let n = enc.strlen(&sn.s, 0, slen);
                        (case_fold_rem_string_min_len(enc, &sn.s), enc.max_len().saturating_mul(n))
                    } else {
                        opt.exb.concat_str(&sn.s, enc);
                        opt.exb.ignore_case = 1;
                        if slen > 0 {
                            opt.map.add_char_amb(&sn.s, enc, self.case_fold_flag)?;
                        }
                        (slen, slen)
                    };
                    opt.len.set(min, max);
                }
                if opt.exb.bytes().len() == slen {
                    opt.exb.reach_end = true;
                }
            }
            NT_CCLASS => {
                let cc = self.ast.cclass(node);
                opt.newline = is_code_in_cc(enc, 0x0a, cc);
                /* no need to check ignore case. (set in setup_tree()) */
                if cc.mbuf.is_some() || cc.is_not() {
                    opt.len.set(enc.min_len(), enc.max_len());
                } else {
                    opt.map.add_set(&cc.bs, enc);
                    opt.len.set(1, 1);
                }
            }
            NT_CTYPE => {
                opt.newline = self.ast.ctype(node).not;
                let max = enc.max_len();
                let min;
                if max == 1 {
                    min = 1;
                    let ct = self.ast.ctype(node);
                    let maxcode = if ct.ascii_range { 0x80 } else { SINGLE_BYTE_SIZE };
                    if ct.ctype == CTYPE_WORD {
                        if ct.not {
                            for i in 0..SINGLE_BYTE_SIZE {
                                if !enc.is_code_word(i) || i >= maxcode {
                                    opt.map.add_char(i as u8, enc);
                                }
                            }
                        } else {
                            for i in 0..maxcode {
                                if enc.is_code_word(i) {
                                    opt.map.add_char(i as u8, enc);
                                }
                            }
                        }
                    }
                } else {
                    min = enc.min_len();
                }
                opt.len.set(min, max);
            }
            NT_CANY => {
                opt.newline = is_multiline(env.options) || is_newline_crlf(env.options);
                opt.len.set(enc.min_len(), enc.max_len());
            }
            NT_ANCHOR => {
                let an = self.ast.anchor(node);
                if an.typ & !(ANCHOR_BEGIN_BUF | ANCHOR_BEGIN_POSITION | ANCHOR_KEEP) != 0 {
                    opt.anc.head_asserts |= an.typ;
                }
                match an.typ {
                    ANCHOR_BEGIN_BUF
                    | ANCHOR_BEGIN_POSITION
                    | ANCHOR_BEGIN_LINE
                    | ANCHOR_END_BUF
                    | ANCHOR_SEMI_END_BUF
                    | ANCHOR_END_LINE
                    | ANCHOR_LOOK_BEHIND /* just for (?<=x).* */
                    | ANCHOR_PREC_READ_NOT /* just for (?!x).* */ => opt.anc.add(an.typ),
                    ANCHOR_PREC_READ => {
                        let t = an.target.ok_or(ONIGERR_PARSER_BUG)?;
                        let mut nopt = self.take_opt();
                        self.optimize_node_left(t, &mut nopt, env)?;
                        if nopt.exb.len > 0 {
                            opt.expr = nopt.exb;
                        } else if nopt.exm.len > 0 {
                            opt.expr = nopt.exm;
                        }
                        opt.expr.reach_end = false;
                        if nopt.map.value > 0 {
                            opt.map = nopt.map.clone();
                        }
                        self.opt_pool.push(nopt);
                    }
                    _ => {}
                }
            }
            NT_BREF => {
                opt.newline = true;
                let br = self.ast.bref(node);
                if br.state & NST_RECURSION != 0 {
                    opt.len.set(0, INF);
                } else {
                    let backs = br.back.clone();
                    let first = *backs.first().ok_or(ONIGERR_PARSER_BUG)?;
                    let n0 = self.mem_node(first)?;
                    let mut min = self.get_min_match_length(n0)?;
                    let mut max = self.get_max_match_length(n0)?;
                    for &b in &backs[1..] {
                        let nb = self.mem_node(b)?;
                        let tmin = self.get_min_match_length(nb)?;
                        let tmax = self.get_max_match_length(nb)?;
                        if min > tmin {
                            min = tmin;
                        }
                        if max < tmax {
                            max = tmax;
                        }
                    }
                    if self.ast.bref(node).state & NST_FOLD_VARLEN != 0 {
                        min = min.min(self.enc.min_len());
                        max = distance_multiply(max, self.enc.max_len() as i32);
                    }
                    opt.len.set(min, max);
                }
            }
            NT_CALL => {
                if self.ast.call(node).state & NST_RECURSION != 0 {
                    opt.newline = true;
                    opt.len.set(0, INF);
                } else {
                    let t = self.target(node)?;
                    let save = env.options;
                    env.options = self.ast.enclose(t).option;
                    let r = self.optimize_node_left(t, opt, env);
                    env.options = save;
                    r?;
                }
            }
            NT_QTFR => {
                let qn = self.ast.qtfr(node).clone();
                let t = qn.target.ok_or(ONIGERR_PARSER_BUG)?;
                self.optimize_node_left(t, opt, env)?;
                let len = opt.len;
                if qn.lower == 0 {
                    // The target may be absent: only what it takes matters.
                    let newline = opt.newline;
                    opt.clear();
                    opt.set_bound(env);
                    opt.newline = newline;
                }

                if qn.lower == 0 && is_repeat_infinite(qn.upper) {
                    if env.mmd.max == 0 && self.ast.ntype(t) == NT_CANY && qn.greedy {
                        if is_multiline(env.options) {
                            /* implicit anchor: /.*a/ ==> /\A.*a/ */
                            opt.anc.add(ANCHOR_ANYCHAR_STAR_ML);
                        } else {
                            opt.anc.add(ANCHOR_ANYCHAR_STAR);
                        }
                    }
                } else if qn.lower > 0 {
                    if opt.exb.len > 0 && opt.exb.reach_end {
                        let exb = opt.exb;
                        let mut i = 2;
                        while i <= qn.lower && !opt.exb.is_full() {
                            opt.exb.concat(&exb, enc);
                            i += 1;
                        }
                        if i < qn.lower {
                            opt.exb.reach_end = false;
                        }
                    }
                    if qn.lower != qn.upper {
                        opt.exb.reach_end = false;
                        opt.exm.reach_end = false;
                    }
                    if qn.lower > 1 {
                        opt.exm.reach_end = false;
                    }
                }

                let min = distance_multiply(len.min, qn.lower);
                let max = if is_repeat_infinite(qn.upper) {
                    if len.max > 0 { INF } else { 0 }
                } else {
                    distance_multiply(len.max, qn.upper)
                };
                opt.len.set(min, max);
            }
            NT_ENCLOSE => {
                let en = self.ast.enclose(node).clone();
                match en.typ {
                    ENCLOSE_OPTION => {
                        let save = env.options;
                        env.options = en.option;
                        let r = self.optimize_node_left(en.target.ok_or(ONIGERR_PARSER_BUG)?, opt, env);
                        env.options = save;
                        r?;
                    }
                    ENCLOSE_MEMORY => {
                        let count = {
                            let e = self.ast.enclose_mut(node);
                            e.opt_count += 1;
                            e.opt_count
                        };
                        if count > MAX_NODE_OPT_INFO_REF_COUNT {
                            opt.newline = true;
                            let min = if en.state & NST_MIN_FIXED != 0 { en.min_len } else { 0 };
                            let max = if en.state & NST_MAX_FIXED != 0 { en.max_len } else { INF };
                            opt.len.set(min, max);
                        } else {
                            self.optimize_node_left(en.target.ok_or(ONIGERR_PARSER_BUG)?, opt, env)?;
                            if opt.anc.is_set(ANCHOR_ANYCHAR_STAR_MASK)
                                && bit_status_at(self.env.backrefed_mem, en.regnum)
                            {
                                opt.anc.remove(ANCHOR_ANYCHAR_STAR_MASK);
                            }
                        }
                    }
                    ENCLOSE_STOP_BACKTRACK | ENCLOSE_CONDITION => {
                        self.optimize_node_left(en.target.ok_or(ONIGERR_PARSER_BUG)?, opt, env)?;
                    }
                    ENCLOSE_ABSENT => {
                        opt.newline = true;
                        opt.len.set(0, INF);
                    }
                    _ => {}
                }
            }
            _ => return Err(ONIGERR_TYPE_BUG),
        }
        Ok(())
    }

    fn set_optimize_exact_info(&mut self, e: &OptExactInfo) -> R<()> {
        let exact = e.bytes();
        if exact.is_empty() {
            return Ok(());
        }
        let allow_reverse = self.enc.is_allowed_reverse_match(exact, 0, exact.len());
        let mut exact_len = exact.len();

        if e.ignore_case > 0 {
            if e.len >= 3 || (e.len >= 2 && allow_reverse) {
                let len = bm_skip_ic(self.enc, self.case_fold_flag, exact, &mut [0; ONIG_CHAR_TABLE_SIZE])?;
                if len >= 3 {
                    exact_len = len;
                    self.opt.optimize =
                        if allow_reverse { ONIG_OPTIMIZE_EXACT_BM_IC } else { ONIG_OPTIMIZE_EXACT_BM_NOT_REV_IC };
                } else {
                    // Even if the BM skip table cannot be built (a pattern that
                    // starts with 's' or 'k', which have multi-byte case fold
                    // variants), EXACT_IC still applies. See [Bug #21824].
                    self.opt.optimize = ONIG_OPTIMIZE_EXACT_IC;
                }
            } else {
                self.opt.optimize = ONIG_OPTIMIZE_EXACT_IC;
            }
        } else if e.len >= 3 || (e.len >= 2 && allow_reverse) {
            self.opt.optimize = if allow_reverse { ONIG_OPTIMIZE_EXACT_BM } else { ONIG_OPTIMIZE_EXACT_BM_NOT_REV };
        } else {
            self.opt.optimize = ONIG_OPTIMIZE_EXACT;
        }

        self.opt.dmin = e.mmd.min;
        self.opt.dmax = e.mmd.max;
        if self.opt.dmin != INF {
            self.opt.threshold_len = i32::try_from(self.opt.dmin.saturating_add(exact_len)).unwrap_or(i32::MAX);
        }
        self.opt.key = OptKey::Exact(exact[..exact_len].into());
        Ok(())
    }

    fn set_optimize_map_info(&mut self, m: &OptMapInfo) {
        self.opt.key = OptKey::Map(m.map);
        self.opt.optimize = ONIG_OPTIMIZE_MAP;
        self.opt.dmin = m.mmd.min;
        self.opt.dmax = m.mmd.max;
        if self.opt.dmin != INF {
            self.opt.threshold_len = i32::try_from(self.opt.dmin.saturating_add(1)).unwrap_or(i32::MAX);
        }
    }

    fn set_sub_anchor(&mut self, anc: &OptAncInfo) {
        self.opt.sub_anchor |= anc.left_anchor & ANCHOR_BEGIN_LINE;
        self.opt.sub_anchor |= anc.right_anchor & ANCHOR_END_LINE;
    }

    // An initial literal wins if the suffix offers no exact bytes,
    // anchors or more selective byte map. Use a lower bound on each
    // map's cost at distance zero, the best possible position.
    fn use_literal_prefix(&mut self, root: NodeId) -> R<bool> {
        if self.ast.ntype(root) != NT_LIST || !(self.enc.ascii_only() || self.enc.is_utf8()) {
            return Ok(false);
        }
        let first = self.ast.car(root);
        if self.ast.ntype(first) != NT_STR {
            return Ok(false);
        }
        let sn = self.ast.str(first);
        if sn.is_dont_get_opt_info() || sn.s.is_empty() || sn.s.len() > OPT_EXACT_MAXLEN {
            return Ok(false);
        }
        let mut exact = OptExactInfo::new();
        exact.concat_str(&sn.s, self.enc);
        exact.ignore_case = i32::from(sn.is_ambig());
        let mut cost = map_position_value(self.enc, sn.s[0] as usize);
        let mut tail = self.ast.cdr(root);
        while let Some(cell) = tail {
            let mut item = self.ast.car(cell);
            if self.ast.ntype(item) == NT_QTFR {
                item = self.target(item)?;
            }
            match self.ast.ntype(item) {
                NT_CCLASS => {
                    let cc = self.ast.cclass(item);
                    if cc.mbuf.is_none() && !cc.is_not() {
                        cost = cost.min(cc.bs.count() as i32);
                    }
                }
                NT_STR if self.ast.str(item).is_dont_get_opt_info() => {}
                NT_ALT => {
                    let mut branch = Some(item);
                    let mut first_byte = None;
                    let mut other = None;
                    while let Some(alt) = branch {
                        let id = self.ast.car(alt);
                        if self.ast.ntype(id) != NT_STR || self.ast.str(id).is_ambig() {
                            return Ok(false);
                        }
                        let Some(&b) = self.ast.str(id).s.first() else { return Ok(false) };
                        if *first_byte.get_or_insert(b) != b {
                            other = Some(b);
                        }
                        branch = self.ast.cdr(alt);
                    }
                    let (Some(a), Some(b)) = (first_byte, other) else { return Ok(false) };
                    cost = cost.min(map_position_value(self.enc, a as usize) + map_position_value(self.enc, b as usize));
                }
                _ => return Ok(false),
            }
            tail = self.ast.cdr(cell);
        }
        let mut map = OptMapInfo::new();
        map.value = cost;
        if exact.comp_with_map(&map) > 0 {
            return Ok(false);
        }
        self.set_optimize_exact_info(&exact)?;
        self.opt.shortest = self.get_min_match_length(root)?;
        Ok(true)
    }

    fn set_optimize_info_from_tree(&mut self, node: NodeId) -> R<()> {
        let mut env = OptEnv { mmd: MinMaxLen::default(), options: self.options, newline: false };
        let mut opt = self.take_opt();
        self.optimize_node_left(node, &mut opt, &mut env)?;

        self.opt.anchor = opt.anc.left_anchor
            & (ANCHOR_BEGIN_BUF
                | ANCHOR_BEGIN_POSITION
                | ANCHOR_ANYCHAR_STAR
                | ANCHOR_ANYCHAR_STAR_ML
                | ANCHOR_LOOK_BEHIND);
        if opt.anc.left_anchor & (ANCHOR_LOOK_BEHIND | ANCHOR_PREC_READ_NOT) != 0 {
            self.opt.anchor &= !ANCHOR_ANYCHAR_STAR_ML;
        }
        self.opt.anchor |= opt.anc.right_anchor & (ANCHOR_END_BUF | ANCHOR_SEMI_END_BUF | ANCHOR_PREC_READ_NOT);

        if self.opt.anchor & (ANCHOR_END_BUF | ANCHOR_SEMI_END_BUF) != 0 {
            self.opt.anchor_dmin = opt.len.min;
            self.opt.anchor_dmax = opt.len.max;
        }

        if opt.exb.len > 0 || opt.exm.len > 0 {
            let exm = opt.exm;
            opt.exb.select(&exm, self.enc);
            let map = opt.map.value > 0 && opt.exb.comp_with_map(&opt.map) > 0;
            if map {
                self.set_optimize_map_info(&opt.map);
                self.set_sub_anchor(&opt.map.anc);
            } else {
                self.set_optimize_exact_info(&opt.exb)?;
                self.set_sub_anchor(&opt.exb.anc);
            }
        } else if opt.map.value > 0 {
            self.set_optimize_map_info(&opt.map);
            self.set_sub_anchor(&opt.map.anc);
        } else {
            self.opt.sub_anchor |= opt.anc.left_anchor & ANCHOR_BEGIN_LINE;
            if opt.len.max == 0 {
                self.opt.sub_anchor |= opt.anc.right_anchor & ANCHOR_END_LINE;
            }
        }
        self.opt.shortest = opt.len.min.max(usize::try_from(self.opt.threshold_len).unwrap_or(0));
        self.opt_pool.push(opt);
        Ok(())
    }
}

/// Sets the skip map of `s` for Sunday's quick search. Returns how much of it
/// the map is for.
fn bm_skip_ic(enc: Enc, case_fold_flag: u32, s: &[u8], skip: &mut [u8; ONIG_CHAR_TABLE_SIZE]) -> R<usize> {
    let mut end = s.len();
    // The skips, up to `end + 1`, are stored as bytes.
    if end >= usize::from(u8::MAX) {
        return Err(ONIGERR_TYPE_BUG);
    }
    let mut items = [CaseFoldCodeItem::default(); ONIGENC_GET_CASE_FOLD_CODES_MAX_NUM];
    let mut buf = [0u8; ONIGENC_CODE_TO_MBC_MAXLEN];

    if enc.is_utf8() && crate::unicode::skip_table(s, skip) {
        return Ok(end);
    }
    let mut i = 0;
    'outer: while i < end {
        let p = i;
        let n = enc.get_case_fold_codes_by_str(case_fold_flag, s, p, end, &mut items);
        let n = usize::try_from(n).map_err(|_| n)?;
        let clen = enc.enclen(s, p, end).min(end - p);
        for item in &items[..n] {
            if item.code_len != 1 || usize::try_from(item.byte_len) != Ok(clen) {
                /* Different length isn't supported. Stop optimization at here. */
                end = p;
                break 'outer;
            }
            let flen = enc.code_to_mbc(item.code[0], &mut buf);
            if usize::try_from(flen) != Ok(clen) {
                end = p;
                break 'outer;
            }
        }
        i += clen;
    }
    let len = end;

    skip.fill((len + 1) as u8);
    let mut i = 0;
    while i < len {
        let p = i;
        let n = enc.get_case_fold_codes_by_str(case_fold_flag, s, p, end, &mut items);
        let n = usize::try_from(n).map_err(|_| n)?;
        let clen = enc.enclen(s, p, end).min(end - p);
        for j in 0..clen {
            skip[s[i + j] as usize] = (len - i - j) as u8;
            for item in &items[..n] {
                enc.code_to_mbc(item.code[0], &mut buf);
                skip[buf[j] as usize] = (len - i - j) as u8;
            }
        }
        i += clen;
    }
    Ok(len)
}

// ---- optimizer data (regcomp.c 4294-4900) ----

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MinMaxLen {
    /// min byte length
    min: usize,
    /// max byte length
    max: usize,
}

impl MinMaxLen {
    fn set(&mut self, min: usize, max: usize) {
        self.min = min;
        self.max = max;
    }
    fn add(&mut self, from: &MinMaxLen) {
        self.min = distance_add(self.min, from.min);
        self.max = distance_add(self.max, from.max);
    }
    fn alt_merge(&mut self, from: &MinMaxLen) {
        if self.min > from.min {
            self.min = from.min;
        }
        if self.max < from.max {
            self.max = from.max;
        }
    }
}

#[derive(Clone, Copy)]
struct OptEnv {
    mmd: MinMaxLen,
    options: u32,
    /// What is before the node can take a newline.
    newline: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct OptAncInfo {
    left_anchor: i32,
    right_anchor: i32,
    head_asserts: i32,
}

fn is_left_anchor(anc: i32) -> bool {
    !(anc == ANCHOR_END_BUF
        || anc == ANCHOR_SEMI_END_BUF
        || anc == ANCHOR_END_LINE
        || anc == ANCHOR_PREC_READ
        || anc == ANCHOR_PREC_READ_NOT)
}

impl OptAncInfo {
    fn concat(left: &OptAncInfo, right: &OptAncInfo, left_len: usize, right_len: usize) -> OptAncInfo {
        let mut to = OptAncInfo {
            left_anchor: left.left_anchor,
            right_anchor: right.right_anchor,
            head_asserts: left.head_asserts,
        };
        if left_len == 0 {
            let mut right_left = right.left_anchor;
            if left.head_asserts & !ANCHOR_BEGIN_LINE != 0 {
                right_left &= !ANCHOR_ANYCHAR_STAR_MASK;
            } else if left.head_asserts & ANCHOR_BEGIN_LINE != 0 {
                right_left &= !ANCHOR_ANYCHAR_STAR_ML;
            }
            to.left_anchor |= right_left;
            to.head_asserts |= right.head_asserts;
        }
        if right_len == 0 {
            to.right_anchor |= left.right_anchor;
        } else {
            to.right_anchor |= left.right_anchor & ANCHOR_PREC_READ_NOT;
        }
        to
    }
    fn is_set(&self, anc: i32) -> bool {
        (self.left_anchor & anc) != 0 || (self.right_anchor & anc) != 0
    }
    fn add(&mut self, anc: i32) {
        if is_left_anchor(anc) {
            self.left_anchor |= anc;
        } else {
            self.right_anchor |= anc;
        }
    }
    fn remove(&mut self, anc: i32) {
        if is_left_anchor(anc) {
            self.left_anchor &= !anc;
        } else {
            self.right_anchor &= !anc;
        }
    }
    fn alt_merge(&mut self, add: &OptAncInfo) {
        self.left_anchor &= add.left_anchor;
        self.right_anchor &= add.right_anchor;
        self.head_asserts |= add.head_asserts;
    }
}

fn map_position_value(enc: Enc, i: usize) -> i32 {
    const BYTE_VAL_TABLE: [i16; 128] = [
        5, 1, 1, 1, 1, 1, 1, 1, 1, 10, 10, 1, 1, 10, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 12, 4, 7, 4,
        4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 7, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 6, 5, 5, 5, 5, 6, 6, 6, 6, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 1,
    ];
    if i < BYTE_VAL_TABLE.len() {
        if i == 0 && enc.min_len() > 1 { 20 } else { BYTE_VAL_TABLE[i] as i32 }
    } else {
        4 /* Take it easy. */
    }
}

fn distance_value(mm: &MinMaxLen) -> i32 {
    /* 1000 / (min-max-dist + 1) */
    const DIST_VALS: [i16; 100] = [
        1000, 500, 333, 250, 200, 167, 143, 125, 111, 100, 91, 83, 77, 71, 67, 63, 59, 56, 53, 50, 48, 45, 43, 42, 40,
        38, 37, 36, 34, 33, 32, 31, 30, 29, 29, 28, 27, 26, 26, 25, 24, 24, 23, 23, 22, 22, 21, 21, 20, 20, 20, 19, 19,
        19, 18, 18, 18, 17, 17, 17, 16, 16, 16, 16, 15, 15, 15, 15, 14, 14, 14, 14, 14, 14, 13, 13, 13, 13, 13, 13, 12,
        12, 12, 12, 12, 12, 11, 11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10,
    ];
    if mm.max == INF {
        return 0;
    }
    mm.max.checked_sub(mm.min).and_then(|d| DIST_VALS.get(d)).map_or(1, |&v| i32::from(v))
}

fn comp_distance_value(d1: &MinMaxLen, d2: &MinMaxLen, v1: i32, v2: i32) -> i32 {
    if v2 <= 0 {
        return -1;
    }
    if v1 <= 0 {
        return 1;
    }
    let v1 = v1 * distance_value(d1);
    let v2 = v2 * distance_value(d2);
    if v2 > v1 {
        return 1;
    }
    if v2 < v1 {
        return -1;
    }
    if d2.min < d1.min {
        return 1;
    }
    if d2.min > d1.min {
        return -1;
    }
    0
}

/// The cells of a list or an alternation. Most have a few, which are kept
/// inline rather than in a vector of their own.
struct Cells {
    inline: [NodeId; 8],
    len: usize,
    more: Vec<NodeId>,
}

impl Cells {
    fn push(&mut self, id: NodeId) {
        if self.more.is_empty() && self.len < self.inline.len() {
            self.inline[self.len] = id;
            self.len += 1;
        } else {
            if self.more.is_empty() {
                self.more.extend_from_slice(&self.inline[..self.len]);
            }
            self.more.push(id);
        }
    }
}

impl std::ops::Deref for Cells {
    type Target = [NodeId];

    fn deref(&self) -> &[NodeId] {
        if self.more.is_empty() { &self.inline[..self.len] } else { &self.more }
    }
}

impl<'a> IntoIterator for &'a Cells {
    type Item = &'a NodeId;
    type IntoIter = std::slice::Iter<'a, NodeId>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for Cells {
    type Item = NodeId;
    type IntoIter = CellsIter;

    fn into_iter(self) -> CellsIter {
        CellsIter { cells: self, at: 0 }
    }
}

struct CellsIter {
    cells: Cells,
    at: usize,
}

impl Iterator for CellsIter {
    type Item = NodeId;

    fn next(&mut self) -> Option<NodeId> {
        let id = self.cells.get(self.at).copied();
        self.at += 1;
        id
    }
}

#[derive(Clone, Copy, Debug)]
struct OptExactInfo {
    /// info position
    mmd: MinMaxLen,
    anc: OptAncInfo,
    reach_end: bool,
    /// What is before it can take a newline.
    newline: bool,
    /// -1: unset, 0: case sensitive, 1: ignore case
    ignore_case: i32,
    /// Length of the string in `s`.
    len: i32,
    s: [u8; OPT_EXACT_MAXLEN],
}

impl OptExactInfo {
    fn new() -> Self {
        OptExactInfo {
            mmd: MinMaxLen::default(),
            anc: OptAncInfo::default(),
            reach_end: false,
            newline: false,
            ignore_case: -1,
            len: 0,
            s: [0; OPT_EXACT_MAXLEN],
        }
    }

    fn clear(&mut self) {
        *self = OptExactInfo::new();
    }

    fn bytes(&self) -> &[u8] {
        &self.s[..usize::try_from(self.len).unwrap_or(0)]
    }

    fn is_full(&self) -> bool {
        self.len >= OPT_EXACT_MAXLEN as i32
    }

    fn concat(&mut self, add: &OptExactInfo, enc: Enc) {
        if self.ignore_case < 0 {
            self.ignore_case = add.ignore_case;
        } else if self.ignore_case != add.ignore_case {
            return; /* avoid */
        }
        let src = add.bytes();
        let end = src.len();
        let mut p = 0;
        let mut i = self.bytes().len();
        while p < end {
            let len = enc.enclen(src, p, end);
            if i + len > OPT_EXACT_MAXLEN {
                break;
            }
            let mut j = 0;
            while j < len && p < end {
                self.s[i] = src[p];
                i += 1;
                p += 1;
                j += 1;
            }
        }
        self.len = i as i32;
        self.reach_end = if p == end { add.reach_end } else { false };

        let mut tanc = OptAncInfo::concat(&self.anc, &add.anc, 1, 1);
        if !self.reach_end {
            tanc.right_anchor = 0;
        }
        self.anc = tanc;
    }

    fn concat_str(&mut self, s: &[u8], enc: Enc) {
        let end = s.len();
        let mut i = self.bytes().len();
        let mut p = 0;
        while p < end && i < OPT_EXACT_MAXLEN {
            let len = enc.enclen(s, p, end);
            if i + len > OPT_EXACT_MAXLEN {
                break;
            }
            let mut j = 0;
            while j < len && p < end {
                self.s[i] = s[p];
                i += 1;
                p += 1;
                j += 1;
            }
        }
        self.len = i as i32;
    }

    fn alt_merge(&mut self, add: &OptExactInfo, enc: Enc) {
        if add.len == 0 || self.len == 0 {
            self.clear();
            return;
        }
        if self.mmd != add.mmd {
            self.clear();
            return;
        }

        let (to_len, add_len) = (self.bytes().len(), add.bytes().len());
        let mut i = 0;
        while i < to_len && i < add_len {
            let len = enc.enclen(&self.s[..to_len], i, to_len);
            // Bytes past `add.len` count too: a length cut by `concat_left`
            // inside a character leaves the rest of it in `add.s`.
            if self.s[i..i + len] != add.s[i..i + len] {
                break;
            }
            i += len;
        }

        if !add.reach_end || i < add_len || i < to_len {
            self.reach_end = false;
        }
        self.newline |= add.newline;
        self.len = i as i32;
        if self.ignore_case < 0 {
            self.ignore_case = add.ignore_case;
        } else if add.ignore_case >= 0 {
            self.ignore_case |= add.ignore_case;
        }

        self.anc.alt_merge(&add.anc);
        if !self.reach_end {
            self.anc.right_anchor = 0;
        }
    }

    /// `select_opt_exact_info(enc, self, alt)`
    fn select(&mut self, alt: &OptExactInfo, enc: Enc) {
        let mut v1 = self.len;
        let mut v2 = alt.len;
        if v2 == 0 {
            return;
        } else if v1 == 0 {
            *self = *alt;
            return;
        } else if v1 <= 2 && v2 <= 2 {
            /* ByteValTable[x] is big value --> low price */
            v2 = map_position_value(enc, self.s[0] as usize);
            v1 = map_position_value(enc, alt.s[0] as usize);
            if self.len > 1 {
                v1 += 5;
            }
            if alt.len > 1 {
                v2 += 5;
            }
        }
        if self.ignore_case <= 0 {
            v1 *= 2;
        }
        if alt.ignore_case <= 0 {
            v2 *= 2;
        }
        if comp_distance_value(&self.mmd, &alt.mmd, v1, v2) > 0 {
            *self = *alt;
        }
    }

    /// `comp_opt_exact_or_map_info`
    fn comp_with_map(&self, m: &OptMapInfo) -> i32 {
        const COMP_EM_BASE: i32 = 20;
        if m.value <= 0 {
            return -1;
        }
        let ve = COMP_EM_BASE * self.len * if self.ignore_case > 0 { 1 } else { 2 };
        let vm = COMP_EM_BASE * 5 * 2 / m.value;
        comp_distance_value(&self.mmd, &m.mmd, ve, vm)
    }
}

#[derive(Clone, Debug)]
struct OptMapInfo {
    /// info position
    mmd: MinMaxLen,
    anc: OptAncInfo,
    /// weighted value
    value: i32,
    map: BitSet,
}

impl OptMapInfo {
    fn new() -> Self {
        OptMapInfo { mmd: MinMaxLen::default(), anc: OptAncInfo::default(), value: 0, map: BitSet::default() }
    }

    fn add_char(&mut self, c: u8, enc: Enc) {
        if !self.map.at(u32::from(c)) {
            self.map.set(u32::from(c));
            self.value += map_position_value(enc, c as usize);
        }
    }

    fn add_set(&mut self, set: &BitSet, enc: Enc) {
        for (i, (word, &bits)) in self.map.0.iter_mut().zip(&set.0).enumerate() {
            let mut new = bits & !*word;
            *word |= bits;
            while new != 0 {
                self.value += map_position_value(enc, i * BITS_IN_ROOM + new.trailing_zeros() as usize);
                new &= new - 1;
            }
        }
    }

    fn add_char_amb(&mut self, s: &[u8], enc: Enc, case_fold_flag: u32) -> R<()> {
        let mut items = [CaseFoldCodeItem::default(); ONIGENC_GET_CASE_FOLD_CODES_MAX_NUM];
        let mut buf = [0u8; ONIGENC_CODE_TO_MBC_MAXLEN];
        self.add_char(s[0], enc);
        let flag = case_fold_flag & !INTERNAL_ONIGENC_CASE_FOLD_MULTI_CHAR;
        let n = enc.get_case_fold_codes_by_str(flag, s, 0, s.len(), &mut items);
        let n = usize::try_from(n).map_err(|_| n)?;
        for item in &items[..n] {
            enc.code_to_mbc(item.code[0], &mut buf);
            self.add_char(buf[0], enc);
        }
        Ok(())
    }

    /// `select_opt_map_info(self, alt)`
    fn select(&mut self, alt: &OptMapInfo) {
        const Z: i32 = 1 << 15; /* 32768: something big value */
        if alt.value == 0 {
            return;
        }
        if self.value == 0 {
            *self = alt.clone();
            return;
        }
        let v1 = Z / self.value;
        let v2 = Z / alt.value;
        if comp_distance_value(&self.mmd, &alt.mmd, v1, v2) > 0 {
            *self = alt.clone();
        }
    }

    fn alt_merge(&mut self, add: &OptMapInfo, enc: Enc) {
        /* if (! is_equal_mml(&to->mmd, &add->mmd)) return ; */
        if self.value == 0 {
            return;
        }
        if add.value == 0 || self.mmd.max < add.mmd.min {
            *self = OptMapInfo::new();
            return;
        }
        self.mmd.alt_merge(&add.mmd);
        self.add_set(&add.map, enc);
        self.anc.alt_merge(&add.anc);
    }
}

#[derive(Clone, Debug)]
struct NodeOptInfo {
    /// The node can take a newline.
    newline: bool,
    len: MinMaxLen,
    anc: OptAncInfo,
    /// boundary
    exb: OptExactInfo,
    /// middle
    exm: OptExactInfo,
    /// prec read (?=...)
    expr: OptExactInfo,
    /// boundary
    map: OptMapInfo,
}

impl NodeOptInfo {
    fn new() -> Self {
        NodeOptInfo {
            newline: false,
            len: MinMaxLen::default(),
            anc: OptAncInfo::default(),
            exb: OptExactInfo::new(),
            exm: OptExactInfo::new(),
            expr: OptExactInfo::new(),
            map: OptMapInfo::new(),
        }
    }

    fn clear(&mut self) {
        self.newline = false;
        self.len = MinMaxLen::default();
        self.anc = OptAncInfo::default();
        self.exb.clear();
        self.exm.clear();
        self.expr.clear();
        self.map = OptMapInfo::new();
    }

    fn set_bound(&mut self, env: &OptEnv) {
        self.exb.mmd = env.mmd;
        self.expr.mmd = env.mmd;
        self.map.mmd = env.mmd;
        self.exb.newline = env.newline;
        self.expr.newline = env.newline;
    }

    /// `concat_left_node_opt_info(enc, self, add)`
    fn concat_left(&mut self, enc: Enc, add: &mut NodeOptInfo) {
        self.anc = OptAncInfo::concat(&self.anc, &add.anc, self.len.max, add.len.max);

        if add.exb.len > 0 && self.len.max == 0 {
            add.exb.anc = OptAncInfo::concat(&self.anc, &add.exb.anc, self.len.max, add.len.max);
        }

        if add.map.value > 0 && self.len.max == 0 && add.map.mmd.max == 0 {
            add.map.anc.left_anchor |= self.anc.left_anchor;
        }

        let exb_reach = self.exb.reach_end;
        let exm_reach = self.exm.reach_end;

        if add.len.max != 0 {
            self.exb.reach_end = false;
            self.exm.reach_end = false;
        }

        if add.exb.len > 0 {
            if exb_reach {
                self.exb.concat(&add.exb, enc);
                add.exb.clear();
            } else if exm_reach {
                self.exm.concat(&add.exb, enc);
                add.exb.clear();
            }
        }
        self.exm.select(&add.exb, enc);
        self.exm.select(&add.exm, enc);

        if self.expr.len > 0 {
            if add.len.max > 0 {
                if self.expr.len as usize > add.len.max {
                    let s = self.expr.bytes();
                    let mut i = 0;
                    while i < add.len.max {
                        let len = enc.enclen(s, i, s.len());
                        if i + len > add.len.max {
                            break;
                        }
                        i += len;
                    }
                    self.expr.len = i as i32;
                }
                let expr = self.expr;
                if self.expr.mmd.max == 0 {
                    self.exb.select(&expr, enc);
                } else {
                    self.exm.select(&expr, enc);
                }
            }
        } else if add.expr.len > 0 {
            self.expr = add.expr;
        }

        self.map.select(&add.map);
        self.len.add(&add.len);
        self.newline |= add.newline;
    }

    fn alt_merge(&mut self, add: &NodeOptInfo, enc: Enc) {
        self.anc.alt_merge(&add.anc);
        self.exb.alt_merge(&add.exb, enc);
        self.exm.alt_merge(&add.exm, enc);
        self.expr.alt_merge(&add.expr, enc);
        self.map.alt_merge(&add.map, enc);
        self.len.alt_merge(&add.len);
        self.newline |= add.newline;
    }
}
