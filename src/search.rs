//! 例に合う手順を、安い順（＝これまでの経験で出やすい順）に探す。
//!
//! 1回の試行は「途中の状態に語を1つ足して、1歩進める」だけ。全ての例を同時に
//! 進めるので、例の上で区別できない状態は、先に着いた安いほうだけを残せる。

use crate::lang::{KINDS, Prim, State, Val};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "(String, String)", into = "(String, String)")]
pub struct Example {
    pub input: Vec<Val>,
    pub output: Val,
}

impl From<Example> for (String, String) {
    fn from(e: Example) -> Self {
        let input: Vec<String> = e.input.iter().map(Val::to_string).collect();
        (input.join(" "), e.output.to_string())
    }
}

impl TryFrom<(String, String)> for Example {
    type Error = String;
    fn try_from((i, o): (String, String)) -> Result<Self, String> {
        let input = crate::lang::parse_vals(&i)?;
        match crate::lang::parse_vals(&o)?.as_slice() {
            [v] => Ok(Example { input, output: v.clone() }),
            _ => Err("出力は1つの値にしてください".into()),
        }
    }
}

/// 語の番号。素子が先、その後ろに語彙が続く。
pub type Tok = u16;

/// 探索が使う形にした自己記述。
pub struct Compiled {
    /// 語 → 素子の並び
    pub bodies: Vec<Vec<Prim>>,
    /// 直前の語（最後は「先頭」）と型の種類 → 続けられる語を安い順に並べた (費用, 語)
    pub order: Vec<Vec<(u32, Tok)>>,
}

impl Compiled {
    fn next(&self, prev: Tok, kind: usize) -> &[(u32, Tok)] {
        &self.order[prev as usize * KINDS + kind]
    }
}

pub struct Found {
    pub toks: Vec<Tok>,
    pub prog: Vec<Prim>,
}

/// 状態の指紋用。速さだけが目的で、外部からの入力への耐性は要らない。
#[derive(Default)]
struct Fast(u64);

impl Hasher for Fast {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(b));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(23) ^ n).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

struct Node {
    states: Vec<State>,
    parent: u32,
    tok: Tok,
    kind: usize,
    cost: u32,
}

/// 予算の範囲で、全ての例に合う最も安い手順を探す。使った仕事量も返す。
///
/// 仕事量は、素子を実行した回数で数える（値のせいで失敗した実行も1回）。
/// 直前の語で費用が変わる場合、状態をまとめるために最安の保証は近似になる。
/// 見つかった手順が全ての例に合うことは、常に保証される。
pub fn search(c: &Compiled, examples: &[Example], budget: u64) -> (Option<Found>, u64) {
    let start = c.bodies.len() as Tok;
    let Some(first) = examples.first().map(|e| State::new(&e.input).kind()) else { return (None, 0) };
    let goal = |s: &[State]| s.iter().zip(examples).all(|(s, e)| s.result() == Some(&e.output));
    let states: Vec<State> = examples.iter().map(|e| State::new(&e.input)).collect();
    if goal(&states) {
        return (Some(Found { toks: vec![], prog: vec![] }), 0);
    }
    let mut seen: HashSet<u64, BuildHasherDefault<Fast>> = HashSet::default();
    let mark = |s: &[State]| {
        let mut h = Fast::default();
        s.iter().for_each(|s| s.fingerprint(&mut h));
        h.finish()
    };
    seen.insert(mark(&states));
    let mut nodes = vec![Node { states, parent: 0, tok: start, kind: first, cost: 0 }];
    // (費用, 節, その節で次に試す語の順位)。1つ試すたびに次の順位を積み直す。
    let mut queue = BinaryHeap::new();
    if let Some((cost, _)) = c.next(start, first).first() {
        queue.push(Reverse((*cost, 0u32, 0u16)));
    }
    let mut work = 0;
    while let Some(Reverse((cost, id, rank))) = queue.pop() {
        if work >= budget {
            break;
        }
        let node = &nodes[id as usize];
        let order = c.next(node.tok, node.kind);
        let tok = order[rank as usize].1;
        if let Some((next, _)) = order.get(rank as usize + 1) {
            queue.push(Reverse((node.cost + next, id, rank + 1)));
        }
        let mut out = Vec::with_capacity(examples.len());
        for s in &node.states {
            let mut cur: Option<State> = None;
            let mut alive = true;
            for p in &c.bodies[tok as usize] {
                work += 1;
                cur = cur.as_ref().unwrap_or(s).step(*p);
                if cur.is_none() {
                    alive = false;
                    break;
                }
            }
            match cur {
                Some(s) if alive => out.push(s),
                _ => break,
            }
        }
        if out.len() < examples.len() || !seen.insert(mark(&out)) {
            continue;
        }
        let done = goal(&out);
        let kind = out[0].kind();
        nodes.push(Node { states: out, parent: id, tok, kind, cost });
        let new = nodes.len() as u32 - 1;
        if done {
            let mut toks = Vec::new();
            let mut at = new;
            while at != 0 {
                toks.push(nodes[at as usize].tok);
                at = nodes[at as usize].parent;
            }
            toks.reverse();
            let prog = toks.iter().flat_map(|t| c.bodies[*t as usize].iter().copied()).collect();
            return (Some(Found { toks, prog }), work);
        }
        if let Some((next, _)) = c.next(tok, kind).first() {
            queue.push(Reverse((cost + next, new, 0)));
        }
    }
    (None, work)
}
