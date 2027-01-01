//! `onig_check_linear_time`: whether Onigmo matches a pattern in a time that is
//! linear in the length of the string. That is what `Regexp.linear_time?` tells,
//! though a plan does it for more patterns.

use crate::bytecode::*;
use crate::compile::Regex;
use crate::exec::char_op_len;
use crate::set::exact_len;

pub(crate) fn is_linear(reg: &Regex) -> bool {
    passes(reg, &mut 0, None, 0)
}

/// Passes the instructions from `p` up to the end of the repeat, the lookaround or
/// the atomic group that they are in. `nesting` counts the lookarounds, and is
/// negative in an atomic group.
fn passes(reg: &Regex, p: &mut usize, repeat: Option<i16>, nesting: i32) -> bool {
    let prog = Reader { p: reg.code() };
    while *p < prog.p.len() {
        let op = prog.u8(*p);
        let x = *p + 1;
        *p = x + match op {
            OP_BACKREF1..=OP_BACKREF_WITH_LEVEL | OP_REPEAT_INC_SG | OP_REPEAT_INC_NG_SG | OP_PUSH_ABSENT_POS | OP_ABSENT
            | OP_ABSENT_END | OP_CALL | OP_RETURN | OP_CONDITION => return false,
            OP_MEMORY_START..=OP_MEMORY_END_REC if nesting != 0 => return false,
            OP_MEMORY_START..=OP_MEMORY_END_REC | OP_NULL_CHECK_START..=OP_NULL_CHECK_END_MEMST_PUSH => 2,
            OP_ANYCHAR_STAR_PEEK_NEXT | OP_ANYCHAR_ML_STAR_PEEK_NEXT => 1,
            OP_PUSH | OP_JUMP | OP_LOOK_BEHIND => 4,
            OP_PUSH_OR_JUMP_EXACT1 | OP_PUSH_IF_PEEK_NEXT => 5,
            OP_REPEAT | OP_REPEAT_NG => {
                *p = x + 6;
                if repeat.is_some() || !passes(reg, p, Some(prog.i16(x)), nesting) {
                    return false;
                }
                continue;
            }
            OP_REPEAT_INC | OP_REPEAT_INC_NG => {
                *p = x + 2;
                return repeat == Some(prog.i16(x));
            }
            OP_PUSH_POS | OP_PUSH_POS_NOT | OP_PUSH_LOOK_BEHIND_NOT | OP_PUSH_STOP_BT => {
                let atomic = op == OP_PUSH_STOP_BT;
                *p = x + match op {
                    OP_PUSH_POS_NOT => 4,
                    OP_PUSH_LOOK_BEHIND_NOT => 8,
                    _ => 0,
                };
                if nesting < 0 || atomic && nesting > 0 || !passes(reg, p, repeat, if atomic { -1 } else { nesting + 1 }) {
                    return false;
                }
                continue;
            }
            OP_POP_POS | OP_FAIL_POS | OP_FAIL_LOOK_BEHIND_NOT | OP_POP_STOP_BT => {
                *p = x;
                return true;
            }
            OP_EXACT1_IC => reg.enc.enclen(prog.p, x, prog.p.len()),
            OP_EXACT2..=OP_EXACTMBN | OP_EXACTN_IC => {
                let (skip, n) = exact_len(prog, op, x);
                skip + n
            }
            _ => char_op_len(prog, op, x).unwrap_or(0),
        };
    }
    true
}