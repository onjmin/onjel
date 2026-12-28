//! 知識ベースを扱う素子。スタックを順に書き換える点と、列・値・数を「穴」として持つ点は、表（[`crate::table::lang`]）と同じ。
//!
//! ```text
//! 値の行:値 たどる:列 出す:列      ある名前のものから、ある関係でつながるものの、ある属性
//! 値の行:値 たどる:列              ある名前のものから、ある関係でつながるもの（もの1つは、その名前が答えになる）
//! ```
//!
//! 中身のない手順は作らせない。質問の同じ語は1度しか使えず（ある値で選んだものに、その値かと聞けない）、
//! 使った語句をそのまま答えることも、いくつかの中から選んだときのほかはできない。

use super::link::Links;
use super::{Base, OWN, Read, Sort, To};
use crate::domain::{Hole, Literal, ops};
use crate::table::cell::YEAR;
use crate::words::is_year;
use std::cmp::Ordering;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, OnceLock};

ops! {
    All "全行" None, Of "値の行" Value, Lit "数" Literal,
    Kind "種類で絞る" Column, And "かつ" None, Or "または" None,
    In "一致" Column, Unlike "違う" Column, Above "超える" Column, Below "下回る" Column,
    Most "最大の行" Column, Least "最小の行" Column,
    Walk "たどる" Column, Get "出す" Column, Count "数える" None, Between "間の関係" None,
    Open "事実を開く" Column, Join "間の事実" None, With "値の事実" Value, When "数の事実" Column, Back "ものに戻る" None,
    Is "その値か" Value, Same "同じか" Literal, Differ "違うか" Literal, Over "超えるか" Literal, Under "下回るか" Literal,
}

pub type Act = crate::domain::Act<Op>;

/// ものや事実の集まり。番号の小さい順に、重ねずに並べる。
pub struct Set<T> {
    pub rows: Vec<T>,
    mark: u64,
    /// どの列に値があるか。要るときに1度だけ調べる。
    has: OnceLock<Box<[u64]>>,
}

impl<T: Ord + Hash> Set<T> {
    pub fn new(mut rows: Vec<T>) -> Arc<Set<T>> {
        rows.sort_unstable();
        rows.dedup();
        let mut h = DefaultHasher::new();
        rows.hash(&mut h);
        Arc::new(Set { rows, mark: h.finish(), has: OnceLock::new() })
    }

    pub fn holds(&self, x: &T) -> bool {
        self.rows.binary_search(x).is_ok()
    }
}

/// 型
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Type {
    All,
    Rows,
    Facts,
    /// 付いた条件で絞った事実
    Picked,
    Cell,
    Number,
    Truth,
}

const TYPES: [Type; 7] = [Type::All, Type::Rows, Type::Facts, Type::Picked, Type::Cell, Type::Number, Type::Truth];
const MAX_DEPTH: usize = 3;

#[derive(Clone)]
pub enum Val {
    /// 全部のもの
    All,
    /// ものの集まり。`choice` は、いくつかの名前を並べたものと、そこから選んだもの。
    Rows {
        set: Arc<Set<u16>>,
        choice: bool,
    },
    Facts {
        set: Arc<Set<u32>>,
        picked: bool,
    },
    /// 知識ベースに書いてある値（`Base::data` の番号）
    Cell(u32),
    Count(u32),
    /// 関係（列の番号）
    Relation(u16),
    /// 質問に書いてある数や日付
    Number(u16),
    Truth(bool),
}

impl Val {
    fn kind(&self) -> Type {
        match self {
            Val::All => Type::All,
            Val::Rows { .. } => Type::Rows,
            Val::Facts { picked: false, .. } => Type::Facts,
            Val::Facts { .. } => Type::Picked,
            Val::Number(_) => Type::Number,
            Val::Truth(_) => Type::Truth,
            Val::Cell(_) | Val::Count(_) | Val::Relation(_) => Type::Cell,
        }
    }
}

#[derive(Clone, Default)]
pub struct State {
    pub stack: Vec<Val>,
    /// 値や数として使った、質問の中の位置
    used: u64,
    /// 使った語句（[`super::link::Value::id`]）
    said: u32,
}

/// その種類の状態に続けられるか。スタックの上から2つの型を調べる。
pub fn accepts(op: Op, kind: usize) -> bool {
    use Op::*;
    use Type as T;
    let (depth, top, second) = (kind / 49, TYPES[kind / 7 % 7], TYPES[kind % 7]);
    let one = |ok: &[Type]| depth >= 1 && ok.contains(&top);
    let two = |a: &[Type], b: Type| depth >= 2 && a.contains(&second) && top == b;
    match op {
        All | Of | Lit => depth < MAX_DEPTH,
        Kind => one(&[T::All, T::Rows]),
        Walk | Open | Most | Least | Count | Is => one(&[T::Rows]),
        With => one(&[T::All, T::Rows, T::Facts, T::Picked]),
        Get => one(&[T::Rows, T::Facts, T::Picked]),
        Back => one(&[T::Picked]),
        Same | Differ | Over | Under => one(&[T::Cell]),
        And | Or | Between | Join => two(&[T::Rows], T::Rows),
        In | Unlike | Above | Below => two(&[T::All, T::Rows, T::Facts, T::Picked], T::Number),
        When => two(&[T::All, T::Rows], T::Number),
    }
}

/// 値が、質問に書いてある数や日付より小さいか、同じか、大きいか。比べられなければ None。
pub fn compare(read: Read, l: &Literal) -> Option<Ordering> {
    let (x, low, high) = match (read, l.date) {
        (Read::Number { value, .. }, false) => (value, l.low, l.high),
        (Read::Date { year, .. }, false) if is_year(l.low) => (f64::from(year), l.low, l.high),
        (Read::Date { order, whole: true, .. }, true) => (order, l.low, l.high),
        // 年だけの値は、年どうしで比べる
        (Read::Date { year, .. }, true) => (f64::from(year), (l.low / YEAR).floor(), (l.high / YEAR).floor()),
        _ => return None,
    };
    Some(if x < low {
        Ordering::Less
    } else if x > high {
        Ordering::Greater
    } else {
        Ordering::Equal
    })
}

/// 比べる素子が求める関係を満たすか
fn meets(op: Op, order: Ordering) -> bool {
    match op {
        Op::Above | Op::Over => order == Ordering::Greater,
        Op::Below | Op::Under => order == Ordering::Less,
        Op::Unlike | Op::Differ => order != Ordering::Equal,
        _ => order == Ordering::Equal,
    }
}

fn things(rows: Vec<u16>, choice: bool) -> Option<Val> {
    (!rows.is_empty()).then(|| Val::Rows { set: Set::new(rows), choice })
}

fn facts(rows: Vec<u32>, picked: bool) -> Option<Val> {
    (!rows.is_empty()).then(|| Val::Facts { set: Set::new(rows), picked })
}

/// 1つに決まる値。いくつもあれば、答えにも比べる相手にもならない。
fn only(mut it: impl Iterator<Item = u32>) -> Option<u32> {
    let first = it.next()?;
    it.all(|x| x == first).then_some(first)
}

/// 両方に入っているもの
fn both(a: &[u16], b: &[u16]) -> Vec<u16> {
    let (small, large) = if a.len() < b.len() { (a, b) } else { (b, a) };
    small.iter().copied().filter(|r| large.binary_search(r).is_ok()).collect()
}

impl State {
    pub fn kind(&self) -> usize {
        let n = self.stack.len();
        let t = |i: usize| n.checked_sub(i).map_or(0, |at| self.stack[at].kind() as usize);
        n * 49 + t(1) * 7 + t(2)
    }

    pub fn fingerprint(&self, h: &mut impl Hasher) {
        self.used.hash(h);
        for v in &self.stack {
            match v {
                Val::All => 0u8.hash(h),
                Val::Rows { set, choice } => (1u8, set.mark, choice).hash(h),
                Val::Facts { set, picked } => (2u8, set.mark, picked).hash(h),
                Val::Cell(d) => (3u8, d).hash(h),
                Val::Count(n) => (4u8, n).hash(h),
                Val::Relation(c) => (5u8, c).hash(h),
                Val::Number(l) => (6u8, l).hash(h),
                Val::Truth(t) => (7u8, t).hash(h),
            }
        }
    }

    pub fn step(&self, act: Act, base: &Base, links: &Links) -> Option<State> {
        use Op::*;
        let mut stack = self.stack.clone();
        let (hole, column) = (act.hole as usize, act.hole);
        let (used, said) = match act.op.hole() {
            Hole::Value => {
                let v = &links.values[hole].1;
                (self.used | v.free(self.used)?, self.said | 1 << v.id)
            }
            Hole::Literal => (self.used | 1 << links.literals[hole].at.min(63), self.said),
            _ => (self.used, self.said),
        };
        let val = match act.op {
            All => Val::All,
            Of => Val::Rows { set: links.values[hole].1.rows.clone(), choice: false },
            Lit => Val::Number(act.hole),
            And | Or | Between | Join => {
                let (Val::Rows { set: b, choice: q }, Val::Rows { set: a, choice: p }) = (stack.pop()?, stack.pop()?)
                else {
                    return None;
                };
                let joins = |f: &u32| matches!(base.facts[*f as usize].to, To::Thing(t) if b.holds(&t));
                match act.op {
                    And if a.mark == b.mark => return None,
                    And => things(both(&a.rows, &b.rows), p || q)?,
                    Or => {
                        let all = Set::new(a.rows.iter().chain(&b.rows).copied().collect());
                        if all.mark == a.mark || all.mark == b.mark {
                            return None;
                        }
                        Val::Rows { set: all, choice: true }
                    }
                    Join => facts(a.rows.iter().flat_map(|r| base.of_one(*r)).filter(joins).collect(), false)?,
                    // 関係がいくつもあれば、データに書かれた順で初めのもの
                    _ => {
                        let first = |r: &u16| base.of_one(*r).filter(joins).min_by_key(|f| base.facts[*f as usize].at);
                        Val::Relation(base.facts[a.rows.iter().find_map(first)? as usize].column)
                    }
                }
            }
            In | Unlike | Above | Below | When => {
                let Val::Number(l) = stack.pop()? else { return None };
                let a = stack.pop()?;
                let literal = &links.literals[l as usize];
                let ok = |d: u32| compare(base.data[d as usize].read, literal).is_some_and(|o| meets(act.op, o));
                if let Val::Facts { set, .. } = &a {
                    facts(set.rows.iter().copied().filter(|f| base.under(*f, column).any(ok)).collect(), true)?
                } else {
                    let own = |f: &u32| matches!(base.facts[*f as usize].to, To::Datum(d) if ok(d));
                    let found = base.of(&a, column)?.filter(own);
                    let choice = matches!(a, Val::Rows { choice: true, .. });
                    match act.op {
                        When => facts(found.collect(), false)?,
                        _ => things(found.map(|f| base.facts[f as usize].owner).collect(), choice)?,
                    }
                }
            }
            Same | Differ | Over | Under => {
                let Val::Cell(d) = stack.pop()? else { return None };
                Val::Truth(meets(act.op, compare(base.data[d as usize].read, &links.literals[hole])?))
            }
            Back => {
                let Val::Facts { set, .. } = stack.pop()? else { return None };
                // 関係の事実なら相手に、属性の事実なら持ち主に戻る
                let to = |f: &u32| match base.facts[*f as usize].to {
                    To::Thing(t) => t,
                    To::Datum(_) => base.facts[*f as usize].owner,
                };
                things(set.rows.iter().map(to).collect(), false)?
            }
            With => {
                let v = &links.values[hole].1;
                let own = |f: &u32| base.facts[*f as usize].column == v.column;
                match stack.pop()? {
                    // ものからは、その値を持つ事実へ。事実は、その条件が付いたものに絞る
                    Val::All => facts(v.facts.rows.iter().copied().filter(own).collect(), false)?,
                    Val::Rows { set, .. } => {
                        let of = |r: &u16| base.own(*r, v.column).filter(|f| v.facts.holds(f));
                        facts(set.rows.iter().flat_map(of).collect(), false)?
                    }
                    Val::Facts { set, .. } => {
                        facts(set.rows.iter().copied().filter(|f| v.facts.holds(f)).collect(), true)?
                    }
                    _ => return None,
                }
            }
            Get => match stack.pop()? {
                a @ Val::Rows { .. } => {
                    let own = |f: u32| match base.facts[f as usize].to {
                        To::Datum(d) => Some(d),
                        To::Thing(_) => None,
                    };
                    Val::Cell(only(base.of(&a, column)?.filter_map(own))?)
                }
                Val::Facts { set, .. } => {
                    let mut own = set.rows.iter().flat_map(|f| base.under(*f, column).map(|d| (*f, d)));
                    let first = own.next()?;
                    let same = |f: u32| (base.facts[f as usize].owner, base.facts[f as usize].to);
                    let at = |f: u32| base.facts[f as usize].at;
                    // 同じ2つのものの間に事実がいくつもあれば、データに書かれた順で初めのもの
                    let one = own.try_fold(first, |a, b| {
                        let earlier = if at(b.0) < at(a.0) { b } else { a };
                        (a.1 == b.1 || same(a.0) == same(b.0)).then_some(earlier)
                    });
                    Val::Cell(one?.1)
                }
                _ => return None,
            },
            Kind => {
                let own = base.members.get(&column)?;
                match stack.pop()? {
                    Val::All => Val::Rows { set: own.clone(), choice: false },
                    Val::Rows { set, choice } => things(both(&set.rows, &own.rows), choice)?,
                    _ => return None,
                }
            }
            Walk | Open | Most | Least | Count | Is => {
                let a = stack.pop()?;
                let Val::Rows { set, choice } = &a else { return None };
                match act.op {
                    Walk => {
                        let to = |f: u32| match base.facts[f as usize].to {
                            To::Thing(t) => Some(t),
                            To::Datum(_) => None,
                        };
                        things(base.of(&a, column)?.filter_map(to).collect(), false)?
                    }
                    Open => facts(base.of(&a, column)?.collect(), false)?,
                    // 名指ししたものを数えても、答えにならない
                    Count if links.named(said).any(|v| set.rows.iter().any(|r| v.rows.holds(r))) => return None,
                    Count => Val::Count(set.rows.len() as u32),
                    Is => {
                        let v = &links.values[hole].1;
                        // その属性を持たないものには、聞く意味がない
                        base.of(&a, v.column)?.next()?;
                        Val::Truth(set.rows.iter().any(|r| v.rows.holds(r)))
                    }
                    _ => things(base.extreme(&a, column, act.op == Most)?, *choice)?,
                }
            }
        };
        stack.push(val);
        Some(State { stack, used, said })
    }

    /// 完結していれば、その値。もの1つは、その名前が答えになる。使った語句をそのまま答えるのは、選んだときだけ
    pub fn result(&self, base: &Base, links: &Links) -> Option<&Val> {
        let [v] = self.stack.as_slice() else { return None };
        let datum = match v {
            Val::Rows { set, .. } => only(set.rows.iter().map(|r| base.names[*r as usize]))?,
            Val::Cell(d) => *d,
            Val::Count(_) | Val::Relation(_) | Val::Truth(_) => return Some(v),
            _ => return None,
        };
        let choice = matches!(v, Val::Rows { choice: true, .. });
        (choice || !links.repeats(&base.data[datum as usize], self.said, self.used)).then_some(v)
    }

    pub fn shown(&self, base: &Base, links: &Links) -> Option<String> {
        Some(match self.result(base, links)? {
            Val::Rows { set, .. } => base.name(set.rows[0]).text.clone(),
            Val::Cell(d) => base.data[*d as usize].text.clone(),
            Val::Relation(c) => base.columns[*c as usize].name.clone(),
            Val::Count(n) => n.to_string(),
            Val::Truth(t) => if *t { "yes" } else { "no" }.into(),
            _ => return None,
        })
    }
}

/// 穴に入れられる列の種類
#[derive(Clone, Copy)]
enum Fits {
    Relation,
    Kind,
    /// 条件の付いた事実がある属性と関係
    Opened,
    Number,
    Date,
    /// 値を出せるもの
    Shown,
}

impl Base {
    pub fn name(&self, thing: u16) -> &super::Datum {
        &self.data[self.names[thing as usize] as usize]
    }

    /// 1つのものの事実すべて
    fn of_one(&self, thing: u16) -> std::ops::Range<u32> {
        self.starts[thing as usize]..self.starts[thing as usize + 1]
    }

    /// 集まりの中のものの、ある列の事実
    fn of<'a>(&'a self, a: &'a Val, column: u16) -> Option<Box<dyn Iterator<Item = u32> + 'a>> {
        let all = &self.by_column[column as usize];
        Some(match a {
            Val::All => Box::new(all.iter().copied()),
            // ものを1つずつ見るより、列を端から見るほうが速いとき
            Val::Rows { set, .. } if set.rows.len() * 8 > all.len() => {
                Box::new(all.iter().copied().filter(|f| set.holds(&self.facts[*f as usize].owner)))
            }
            Val::Rows { set, .. } => Box::new(set.rows.iter().flat_map(move |r| self.own(*r, column))),
            _ => return None,
        })
    }

    /// 事実に付いた条件（か、属性の値そのもの）のうち、ある列のもの
    fn under(&self, fact: u32, column: u16) -> impl Iterator<Item = u32> + '_ {
        let own = match self.facts[fact as usize].to {
            To::Datum(d) if self.own_column(d) == column => Some(d),
            _ => None,
        };
        own.into_iter().chain(self.terms(fact).iter().filter(move |t| t.0 == column).map(|t| t.1))
    }

    /// 属性の値そのものを指す列。値の読み方ごとに分ける。
    fn own_column(&self, datum: u32) -> u16 {
        (OWN + match self.data[datum as usize].read {
            Read::Text => 0,
            Read::Number { .. } => 1,
            Read::Date { .. } => 2,
        }) as u16
    }

    /// ある列の数が最も大きい（小さい）もの。単位は、最もよく使われているものにそろえる。1つしかなければ、選べない。
    fn extreme(&self, a: &Val, column: u16, most: bool) -> Option<Vec<u16>> {
        let read = |f: u32| match self.facts[f as usize].to {
            To::Datum(d) => match self.data[d as usize].read {
                Read::Number { value, unit } => Some((self.facts[f as usize].owner, value, unit)),
                _ => None,
            },
            To::Thing(_) => None,
        };
        let all: Vec<(u16, f64, u16)> = self.of(a, column)?.filter_map(read).collect();
        let first = all.first()?.0;
        if all.iter().all(|x| x.0 == first) {
            return None;
        }
        let mut units: Vec<(u16, usize)> = Vec::new();
        for (_, _, u) in &all {
            match units.iter_mut().find(|x| x.0 == *u) {
                Some(x) => x.1 += 1,
                None => units.push((*u, 1)),
            }
        }
        let unit = units.iter().max_by_key(|x| (x.1, std::cmp::Reverse(x.0)))?.0;
        let sign = if most { 1.0 } else { -1.0 };
        let own = || all.iter().filter(|x| x.2 == unit);
        let best = own().map(|x| x.1 * sign).max_by(f64::total_cmp)?;
        Some(own().filter(|x| x.1 * sign == best).map(|x| x.0).collect())
    }

    /// 値のある列（ビットの並び）
    fn has<'a>(&'a self, a: &'a Val) -> Option<&'a [u64]> {
        let wide = self.columns.len().div_ceil(64);
        let empty = || vec![0u64; wide].into_boxed_slice();
        Some(match a {
            Val::All => &self.any,
            Val::Rows { set, .. } => set.has.get_or_init(|| {
                let mut out = empty();
                for r in &set.rows {
                    let own = &self.has[*r as usize * wide..(*r as usize + 1) * wide];
                    out.iter_mut().zip(own).for_each(|(o, x)| *o |= x);
                }
                out
            }),
            Val::Facts { set, .. } => set.has.get_or_init(|| {
                let mut out = empty();
                let mut mark = |c: u16| out[c as usize / 64] |= 1 << (c % 64);
                for f in &set.rows {
                    self.terms(*f).iter().for_each(|t| mark(t.0));
                    if let To::Datum(d) = self.facts[*f as usize].to {
                        mark(self.own_column(d));
                    }
                }
                out
            }),
            _ => return None,
        })
    }

    /// 質問に書いてある数や日付と同じ値がある列
    fn equal(&self, a: &Val, l: usize, links: &Links) -> Vec<u16> {
        let same = &links.equal[l];
        let ok = |d: u32| compare(self.data[d as usize].read, &links.literals[l]) == Some(Ordering::Equal);
        let mut out: Vec<u16> = match a {
            Val::Rows { set, .. } if set.rows.len() * 16 < same.rows.len() => {
                let own = |f: &u32| matches!(self.facts[*f as usize].to, To::Datum(d) if ok(d));
                let all = set.rows.iter().flat_map(|r| self.of_one(*r)).filter(own);
                all.map(|f| self.facts[f as usize].column).collect()
            }
            Val::Rows { set, .. } => {
                let own = same.rows.iter().filter(|f| set.holds(&self.facts[**f as usize].owner));
                own.map(|f| self.facts[*f as usize].column).collect()
            }
            Val::Facts { set, .. } => {
                let own = |f: &u32| match self.facts[*f as usize].to {
                    To::Datum(d) => Some((self.own_column(d), d)),
                    To::Thing(_) => None,
                };
                let all = set.rows.iter().flat_map(|f| own(f).into_iter().chain(self.terms(*f).iter().copied()));
                all.filter(|t| ok(t.1)).map(|t| t.0).collect()
            }
            _ => same.rows.iter().map(|f| self.facts[*f as usize].column).collect(),
        };
        out.sort_unstable();
        out.dedup();
        out
    }

    /// 素子の穴に入れられる候補
    pub fn fits(&self, op: Op, state: &State, links: &Links) -> Option<Arc<[u16]>> {
        let n = state.stack.len();
        let unused = |ids: &[u16]| {
            let free = |i: &u16| links.values[*i as usize].1.free(state.used).is_some();
            Some(ids.iter().copied().filter(free).collect())
        };
        let kinds: &[Fits] = match op {
            Op::Of => return unused(&links.of),
            Op::With => return unused(&links.with),
            Op::Is => return unused(&links.is),
            _ if op.hole() == Hole::Literal => {
                let free = |i: &u16| state.used >> links.literals[*i as usize].at.min(63) & 1 == 0;
                return Some((0..links.literals.len() as u16).filter(free).collect());
            }
            Op::Walk => &[Fits::Relation],
            Op::Kind => &[Fits::Kind],
            Op::Open => &[Fits::Opened],
            Op::Most | Op::Least => &[Fits::Number],
            Op::Get => &[Fits::Shown],
            _ if op.hole() != Hole::Column => return None,
            _ => {
                let Val::Number(l) = state.stack.last()? else { return None };
                if matches!(op, Op::In | Op::When) {
                    return Some(self.equal(&state.stack[n.checked_sub(2)?], *l as usize, links).into());
                }
                match &links.literals[*l as usize] {
                    l if l.date => &[Fits::Date],
                    l if is_year(l.low) => &[Fits::Number, Fits::Date],
                    _ => &[Fits::Number],
                }
            }
        };
        let compares = matches!(op, Op::Unlike | Op::Above | Op::Below);
        let of = &state.stack[n.checked_sub(if compares { 2 } else { 1 })?];
        let has = self.has(of)?;
        // 条件で絞っていない事実の値は、ものから直に出せる
        let least = if op == Op::Get && matches!(of, Val::Facts { picked: false, .. }) { OWN as u16 + 3 } else { 0 };
        let mut out = Vec::new();
        for (i, h) in has.iter().enumerate() {
            let mut left = h & kinds.iter().fold(0, |m, f| m | self.masks[*f as usize][i]);
            while left != 0 {
                out.push((i * 64) as u16 + left.trailing_zeros() as u16);
                left &= left - 1;
            }
        }
        out.retain(|c| *c >= least);
        Some(out.into())
    }

    /// 列の種類（[`Fits`]）ごとの、当てはまる列（ビットの並び）
    pub fn masks(&self) -> [Vec<u64>; 6] {
        let of = |f: &dyn Fn(usize, Sort) -> bool| {
            let mut out = vec![0u64; self.columns.len().div_ceil(64)];
            let own = self.columns.iter().enumerate().filter(|(i, c)| f(*i, c.sort));
            own.for_each(|(i, _)| out[i / 64] |= 1 << (i % 64));
            out
        };
        let opened = |i: usize| self.by_column[i].iter().any(|f| !self.terms(*f).is_empty());
        [
            of(&|_, s| matches!(s, Sort::Forward | Sort::Backward)),
            of(&|_, s| s == Sort::Kind),
            of(&|i, _| opened(i)),
            of(&|_, s| s == Sort::Number),
            of(&|_, s| s == Sort::Date),
            of(&|_, s| matches!(s, Sort::Text | Sort::Number | Sort::Date)),
        ]
    }
}

pub fn show(prog: &[Act], base: &Base, links: &Links) -> String {
    let one = |a: &Act| {
        let i = a.hole as usize;
        match a.op.hole() {
            Hole::None => a.op.name().to_string(),
            Hole::Column => {
                let c = &base.columns[i];
                format!("{}[{}{}]", a.op.name(), if c.sort == Sort::Backward { "←" } else { "" }, c.name)
            }
            Hole::Literal => format!("{}[{}]", a.op.name(), links.literals[i].text),
            Hole::Value => {
                let v = &links.values[i].1;
                format!("{}[{}={}]", a.op.name(), base.columns[v.column as usize].name, v.phrase.join(" "))
            }
        }
    };
    prog.iter().map(one).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::words::Rarity;

    /// 試験のための、小さな知識ベース。川と町と橋の、作った事実。もの同士の関係は、本物と同じく両側に書く。
    const BASE: &str = r#"{
      "concepts": {
        "c1": {"name": "place", "instanceOf": []},
        "c2": {"name": "river", "instanceOf": ["c1"]},
        "c3": {"name": "town", "instanceOf": ["c1"]},
        "c4": {"name": "bridge", "instanceOf": []}
      },
      "entities": {
        "e1": {"name": "Aru", "instanceOf": ["c2"], "attributes": [
          {"key": "length", "value": {"type": "quantity", "value": 120, "unit": "kilometre"}, "qualifiers": {}}
        ], "relations": [
          {"predicate": "located next to", "object": "e3", "direction": "backward",
           "qualifiers": {"side": [{"type": "string", "value": "north bank"}]}}
        ]},
        "e2": {"name": "Beno", "instanceOf": ["c2"], "attributes": [
          {"key": "length", "value": {"type": "quantity", "value": 45.5, "unit": "kilometre"}, "qualifiers": {}}
        ], "relations": [
          {"predicate": "located next to", "object": "e4", "direction": "backward", "qualifiers": {}},
          {"predicate": "crosses", "object": "e5", "direction": "backward", "qualifiers": {}}
        ]},
        "e3": {"name": "Cado", "instanceOf": ["c3"], "attributes": [
          {"key": "population", "value": {"type": "quantity", "value": 900, "unit": "1"},
           "qualifiers": {"point in time": [{"type": "year", "value": 1950}]}},
          {"key": "population", "value": {"type": "quantity", "value": 1500, "unit": "1"},
           "qualifiers": {"point in time": [{"type": "year", "value": 2000}]}},
          {"key": "motto", "value": {"type": "string", "value": "Slow Water"}, "qualifiers": {}}
        ], "relations": [
          {"predicate": "located next to", "object": "e1", "direction": "forward",
           "qualifiers": {"side": [{"type": "string", "value": "north bank"}]}}
        ]},
        "e4": {"name": "Dova", "instanceOf": ["c3"], "attributes": [
          {"key": "founded", "value": {"type": "date", "value": "1630/9/7"}, "qualifiers": {}}
        ], "relations": [
          {"predicate": "located next to", "object": "e2", "direction": "forward", "qualifiers": {}}
        ]},
        "e5": {"name": "Cado", "instanceOf": ["c4"], "attributes": [], "relations": [
          {"predicate": "crosses", "object": "e2", "direction": "forward", "qualifiers": {}}
        ]}
      }
    }"#;

    /// 書いた手順を、穴の候補から1つずつ選びながら実行する。どこかで選べなければ None。
    fn run(question: &str, program: &[&str]) -> Option<String> {
        let base = Base::parse(BASE).unwrap();
        let links = Links::new(question, &base, &Rarity::new([]));
        let mut state = State::default();
        for want in program {
            let fits = |op: Op| match (op.hole(), base.fits(op, &state, &links)) {
                (Hole::None, _) => vec![0],
                (_, Some(ids)) => ids.to_vec(),
                (hole, None) => panic!("{hole:?} の候補が絞られていません"),
            };
            let able = Op::ALL.iter().filter(|op| accepts(**op, state.kind()));
            let mut acts = able.flat_map(|op| fits(*op).into_iter().map(|hole| Act { op: *op, hole }));
            state = state.step(acts.find(|a| show(&[*a], &base, &links) == *want)?, &base, &links)?;
        }
        state.shown(&base, &links)
    }

    #[test]
    fn 名前と種類から関係をたどる() {
        let q = "Which town is next to the river Aru?";
        let walk = ["値の行[name=aru]", "たどる[←located next to]"];
        assert_eq!(run(q, &walk).as_deref(), Some("Cado"));
        assert_eq!(run(q, &["全行", "種類で絞る[place]", "数える"]).as_deref(), Some("4"));
        // 名指ししたものを数えても、答えにならない
        assert_eq!(run(q, &["値の行[name=aru]", "数える"]), None);
        // 無い関係は、穴の候補に出ない
        assert_eq!(run(q, &["値の行[name=aru]", "たどる[crosses]"]), None);
    }

    #[test]
    fn 事実に付いた条件で値を選ぶ() {
        let q = "What was the population of Cado in 1950?";
        let program = ["値の行[name=cado]", "事実を開く[population]", "数[1950]", "一致[point in time]", "出す[value]"];
        assert_eq!(run(q, &program).as_deref(), Some("900"));
        // 条件で絞らなければ、値が2つあって決まらない
        assert_eq!(run(q, &["値の行[name=cado]", "出す[population]"]), None);
        let q = "On which side of Aru is Cado?";
        let join = ["値の行[name=cado]", "値の行[name=aru]", "間の事実", "出す[side]"];
        assert_eq!(run(q, &join).as_deref(), Some("north bank"));
        assert_eq!(run(q, &["値の行[name=cado]", "値の行[name=aru]", "間の関係"]).as_deref(), Some("located next to"));
    }

    #[test]
    fn 比べて選び_確かめる() {
        let q = "Which is longer, Aru or Beno?";
        let both = ["値の行[name=aru]", "値の行[name=beno]", "または"];
        assert_eq!(run(q, &[&both[..], &["最大の行[length]"]].concat()).as_deref(), Some("Aru"));
        assert_eq!(run(q, &[&both[..], &["最小の行[length]"]].concat()).as_deref(), Some("Beno"));
        let q = "Was Dova founded before 1700?";
        assert_eq!(run(q, &["値の行[name=dova]", "出す[founded]", "下回るか[1700]"]).as_deref(), Some("yes"));
        assert_eq!(run(q, &["値の行[name=dova]", "出す[founded]"]).as_deref(), Some("1630-09-07"));
    }

    #[test]
    fn 質問の語をそのまま答えない() {
        let q = "Is Slow Water the motto of Cado?";
        assert_eq!(run(q, &["値の行[name=cado]", "その値か[motto=slow water]"]).as_deref(), Some("yes"));
        assert_eq!(run(q, &["値の行[motto=slow water]", "出す[motto]"]), None);
        // 同じ語は1度しか使えない。2度書いてあれば、2度使える
        let twice = ["値の行[name=aru]", "値の行[name=aru]", "間の関係"];
        assert_eq!(run("What is Aru?", &twice), None);
        let own = ["値の行[name=aru]", "たどる[←located next to]", "値の行[name=aru]", "間の関係"];
        assert_eq!(run("How is the town by Aru related to Aru?", &own).as_deref(), Some("located next to"));
    }
}
