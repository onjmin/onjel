//! 表を扱う素子。スタックを順に書き換える点は [`crate::lang`] と同じ。
//!
//! 列・値・数を直接は書かず、「穴」として持つ。穴に入る候補は [`super::link`] が質問ごとに挙げる。
//!
//! ```text
//! 値の行:値 末尾 出す:列      ある値を持つ行のうち、最後の行の、ある列
//! ```

use super::Table;
use super::cell::{Cell, is_year};
use super::link::Links;
use super::score::{self, Value};
use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub type Rows = Arc<[u16]>;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Hole {
    None,
    Column,
    Value,
    Literal,
}

/// 型
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Type {
    Rows,
    Cells,
    Number,
}

macro_rules! ops {
    ($($id:ident $name:literal $hole:ident),* $(,)?) => {
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        #[repr(u8)]
        pub enum Op { $($id),* }

        impl Op {
            pub const ALL: &'static [Op] = &[$(Op::$id),*];

            pub fn name(self) -> &'static str {
                match self { $(Op::$id => $name),* }
            }

            pub fn hole(self) -> Hole {
                match self { $(Op::$id => Hole::$hole),* }
            }
        }
    };
}

ops! {
    All "全行" None, Of "値の行" Value, Lit "数" Literal,
    First "先頭" None, Last "末尾" None, Next "次の行" None, Prev "前の行" None,
    After "以降の行" None, Before "以前の行" None,
    Most "最大の行" Column, Least "最小の行" Column, Same "同じ値の行" Column,
    And "かつ" None, Or "または" None, Minus "除く" None,
    In "一致" Column, Above "超える" Column, Below "下回る" Column, AtLeast "以上" Column, AtMost "以下" Column,
    Get "出す" Column,
    Uniq "種類" None, Common "最も多い値" None, Rare "最も少ない値" None,
    AsNumber "数として" None, AsYear "年として" None,
    Count "数える" None, Sum "合計" None, Mean "平均" None, Max "最大" None, Min "最小" None,
    Diff "差" None, Plus "和" None,
}

/// 穴を埋めた素子
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Act {
    pub op: Op,
    pub hole: u16,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum View {
    Text,
    Number,
    Year,
}

#[derive(Clone, Debug)]
pub enum Val {
    Rows(Rows),
    Cells { column: u16, view: View, rows: Rows },
    Number { low: f64, high: f64, date: bool },
}

impl Val {
    fn kind(&self) -> Type {
        match self {
            Val::Rows(_) => Type::Rows,
            Val::Cells { .. } => Type::Cells,
            Val::Number { .. } => Type::Number,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct State {
    stack: Vec<Val>,
}

const MAX_DEPTH: usize = 3;
/// [`State::kind`] の種類の数
pub const KINDS: usize = (MAX_DEPTH + 1) * 9;

/// その型の並びに続けられるか。上から順に調べる。
fn accepts(op: Op, depth: usize, top: Type, second: Type) -> bool {
    use Op::*;
    use Type::*;
    let scalar = |t| matches!(t, Cells | Number);
    match op {
        All | Of | Lit => depth < MAX_DEPTH,
        First | Last | Next | Prev | After | Before | Most | Least | Same | Get => depth >= 1 && top == Rows,
        Count => depth >= 1 && top != Number,
        And | Or | Minus => depth >= 2 && top == Rows && second == Rows,
        In | Above | Below | AtLeast | AtMost => depth >= 2 && scalar(top) && second == Rows,
        Uniq | Common | Rare | AsNumber | AsYear | Sum | Mean | Max | Min => depth >= 1 && top == Cells,
        Diff | Plus => depth >= 2 && scalar(top) && scalar(second),
    }
}

/// 種類ごとの、続けられる素子
pub fn valid(kind: usize) -> Vec<Op> {
    let types = [Type::Rows, Type::Cells, Type::Number];
    let (depth, top, second) = (kind / 9, types[kind / 3 % 3], types[kind % 3]);
    Op::ALL.iter().copied().filter(|o| accepts(*o, depth, top, second)).collect()
}

fn number(n: f64) -> Option<Val> {
    n.is_finite().then_some(Val::Number { low: n, high: n, date: false })
}

fn rows(it: impl Iterator<Item = u16>) -> Option<Val> {
    let r: Rows = it.collect();
    (!r.is_empty()).then_some(Val::Rows(r))
}

/// 数や日付と比べるときの、マスの値
fn key(c: &Cell, low: f64, date: bool) -> Option<f64> {
    match c.date {
        Some(d) if date => Some(d.order()),
        _ if date => None,
        Some(d) if is_year(low) && d.year.is_some() => d.year.map(f64::from),
        _ => c.number,
    }
}

impl State {
    pub fn kind(&self) -> usize {
        let n = self.stack.len();
        let t = |i: usize| n.checked_sub(i).map_or(0, |at| self.stack[at].kind() as usize);
        n * 9 + t(1) * 3 + t(2)
    }

    pub fn step(&self, act: Act, table: &Table, links: &Links) -> Option<State> {
        use Op::*;
        let mut stack = self.stack.clone();
        let hole = act.hole as usize;
        let cell = |column: usize, r: u16| &table.columns[column].cells[r as usize];
        let val = match act.op {
            All => rows(0..table.rows as u16)?,
            Of => rows(links.values[hole].1.rows.iter().copied())?,
            Lit => {
                let l = &links.literals[hole];
                Val::Number { low: l.low, high: l.high, date: l.date }
            }
            Diff | Plus => {
                let (b, a) = (scalar(&stack.pop()?, table)?.0, scalar(&stack.pop()?, table)?.0);
                number(if act.op == Diff { (a - b).abs() } else { a + b })?
            }
            And | Or | Minus => {
                let (Val::Rows(b), Val::Rows(a)) = (stack.pop()?, stack.pop()?) else { return None };
                let has = |s: &Rows, r: &u16| s.binary_search(r).is_ok();
                match act.op {
                    And => rows(a.iter().copied().filter(|r| has(&b, r)))?,
                    Minus => rows(a.iter().copied().filter(|r| !has(&b, r)))?,
                    _ => rows((0..table.rows as u16).filter(|r| has(&a, r) || has(&b, r)))?,
                }
            }
            In | Above | Below | AtLeast | AtMost => {
                let (low, high, date) = match stack.pop()? {
                    Val::Number { low, high, date } => (low, high, date),
                    v => scalar(&v, table).map(|(n, date)| (n, n, date))?,
                };
                let Val::Rows(a) = stack.pop()? else { return None };
                let ok = |x: f64| match act.op {
                    In => low <= x && x <= high,
                    Above => x > high,
                    Below => x < low,
                    AtLeast => x >= low,
                    _ => x <= high,
                };
                rows(a.iter().copied().filter(|r| key(cell(hole, *r), low, date).is_some_and(ok)))?
            }
            _ => match stack.pop()? {
                Val::Rows(a) => match act.op {
                    First => rows(a.first().copied().into_iter())?,
                    Last => rows(a.last().copied().into_iter())?,
                    Next => rows(a.iter().map(|r| r + 1).filter(|r| (*r as usize) < table.rows))?,
                    Prev => rows(a.iter().filter_map(|r| r.checked_sub(1)))?,
                    After => rows(a.last()? + 1..table.rows as u16)?,
                    Before => rows(0..*a.first()?)?,
                    Most | Least => {
                        let sign = if act.op == Most { 1.0 } else { -1.0 };
                        let of = |r: &u16| cell(hole, *r).order.map(|n| n * sign);
                        let best = a.iter().filter_map(of).max_by(f64::total_cmp)?;
                        rows(a.iter().copied().filter(|r| of(r) == Some(best)))?
                    }
                    Same => {
                        let norms: Vec<&str> =
                            a.iter().map(|r| cell(hole, *r)).filter(|c| !c.is_empty()).map(|c| &*c.norm).collect();
                        rows((0..table.rows as u16).filter(|r| norms.contains(&&*cell(hole, *r).norm)))?
                    }
                    Get => {
                        let rows: Rows = a.iter().copied().filter(|r| !cell(hole, *r).is_empty()).collect();
                        if rows.is_empty() {
                            return None;
                        }
                        Val::Cells { column: act.hole, view: View::Text, rows }
                    }
                    Count => number(a.len() as f64)?,
                    _ => return None,
                },
                Val::Cells { column, view, rows } => {
                    let cell = |r: &u16| cell(column as usize, *r);
                    let numbers = || rows.iter().map(|r| cell(r).number).collect::<Option<Vec<f64>>>();
                    match act.op {
                        Count => number(rows.len() as f64)?,
                        Uniq | Common | Rare => {
                            let mut groups: Vec<(u16, usize)> = Vec::new();
                            let mut at: HashMap<&str, usize> = HashMap::new();
                            for r in rows.iter() {
                                let i = *at.entry(&cell(r).norm).or_insert(groups.len());
                                if i == groups.len() {
                                    groups.push((*r, 0));
                                }
                                groups[i].1 += 1;
                            }
                            let count = |f: fn(usize, usize) -> usize| groups.iter().map(|g| g.1).reduce(f);
                            let (low, high) = (count(usize::min)?, count(usize::max)?);
                            if act.op != Uniq && low == high {
                                return None;
                            }
                            let keep = |n: usize| match act.op {
                                Uniq => true,
                                Common => n == high,
                                _ => n == low,
                            };
                            let rows = groups.iter().filter(|g| keep(g.1)).map(|g| g.0).collect();
                            Val::Cells { column, view, rows }
                        }
                        AsNumber if view == View::Text => {
                            numbers()?;
                            Val::Cells { column, view: View::Number, rows }
                        }
                        AsYear if view == View::Text => {
                            rows.iter().map(|r| cell(r).year()).collect::<Option<Vec<_>>>()?;
                            Val::Cells { column, view: View::Year, rows }
                        }
                        // 合計の行などの空きは飛ばさず、数でないマスがあれば失敗とする
                        Sum | Mean | Max | Min if view != View::Year && rows.len() > 1 => {
                            let n = numbers()?;
                            number(match act.op {
                                Sum => n.iter().sum(),
                                Mean => n.iter().sum::<f64>() / n.len() as f64,
                                Max => n.into_iter().reduce(f64::max)?,
                                _ => n.into_iter().reduce(f64::min)?,
                            })?
                        }
                        _ => return None,
                    }
                }
                Val::Number { .. } => return None,
            },
        };
        stack.push(val);
        Some(State { stack })
    }

    /// 完結していれば、その答え
    pub fn answer(&self, table: &Table) -> Option<Vec<Value>> {
        Some(score::values(self.shown(table)?.iter().map(|s| Value::text(s))))
    }

    pub fn shown(&self, table: &Table) -> Option<Vec<String>> {
        match self.stack.as_slice() {
            [Val::Cells { column, view, rows }] => {
                let cell = |r: &u16| &table.columns[*column as usize].cells[*r as usize];
                rows.iter()
                    .map(|r| match view {
                        View::Text => Some(cell(r).text.clone()),
                        View::Number => cell(r).number.map(score::show),
                        View::Year => cell(r).year().map(score::show),
                    })
                    .collect()
            }
            [Val::Number { low, high, date: false }] if low == high => Some(vec![score::show(*low)]),
            _ => None,
        }
    }

    /// 完結していて、正解と一致するか
    pub fn hits(&self, target: &[Value], table: &Table) -> bool {
        match self.stack.as_slice() {
            [Val::Cells { column, view, rows }] => {
                let cells = &table.columns[*column as usize].cells;
                let number = |n: Option<f64>| Cow::Owned(Value::number(n.unwrap_or(f64::NAN)));
                score::matches(
                    target,
                    rows.iter().map(|r| match view {
                        View::Text => Cow::Borrowed(&cells[*r as usize].value),
                        View::Number => number(cells[*r as usize].number),
                        View::Year => number(cells[*r as usize].year()),
                    }),
                )
            }
            [Val::Number { low, high, date: false }] if low == high => {
                score::matches(target, std::iter::once(Cow::Owned(Value::number(*low))))
            }
            _ => false,
        }
    }

    /// 完結していれば、その値
    pub fn result(&self) -> Option<&Val> {
        match self.stack.as_slice() {
            [v @ Val::Cells { .. }] => Some(v),
            [v @ Val::Number { low, high, date: false }] if low == high => Some(v),
            _ => None,
        }
    }

    pub fn fingerprint(&self, h: &mut impl Hasher) {
        for v in &self.stack {
            match v {
                Val::Rows(r) => (0u8, r).hash(h),
                Val::Cells { column, view, rows } => (1u8, column, view, rows).hash(h),
                Val::Number { low, high, date } => (2u8, low.to_bits(), high.to_bits(), date).hash(h),
            }
        }
    }
}

/// 1つの数。日付なら、日付どうしを比べるための数。
fn scalar(v: &Val, table: &Table) -> Option<(f64, bool)> {
    match v {
        Val::Number { low, high, date } if low == high => Some((*low, *date)),
        Val::Cells { column, view, rows } if rows.len() == 1 => {
            let c = &table.columns[*column as usize].cells[rows[0] as usize];
            match (view, c.date) {
                (View::Year, _) => c.year().map(|y| (y, false)),
                (View::Text, Some(d)) => Some((d.order(), true)),
                _ => c.number.map(|n| (n, false)),
            }
        }
        _ => None,
    }
}

pub fn run(prog: &[Act], table: &Table, links: &Links) -> Option<State> {
    prog.iter().try_fold(State::default(), |s, a| s.step(*a, table, links))
}

/// 意味どおりの答え。中身を入れ替えた表で、手順の正しさを確かめるときに使う。
///
/// 探すときは無駄を省くため、値が1つの最大や合計を失敗とするが、ここではその値を答えとする。
pub fn run_fully(prog: &[Act], table: &Table, links: &Links) -> Option<State> {
    prog.iter().try_fold(State::default(), |mut s, a| {
        if let (Op::Sum | Op::Mean | Op::Max | Op::Min, Some(Val::Cells { column, view, rows })) =
            (a.op, s.stack.last())
            && *view != View::Year
            && rows.len() == 1
        {
            let only = number(table.columns[*column as usize].cells[rows[0] as usize].number?)?;
            *s.stack.last_mut()? = only;
            return Some(s);
        }
        s.step(*a, table, links)
    })
}

/// 手順が使う列。使う順に、重ねずに挙げる。
pub fn columns(prog: &[Act], links: &Links) -> Vec<usize> {
    let mut out = Vec::new();
    for a in prog {
        let column = match a.op.hole() {
            Hole::Column => a.hole as usize,
            Hole::Value => links.values[a.hole as usize].1.column,
            Hole::None | Hole::Literal => continue,
        };
        if !out.contains(&column) {
            out.push(column);
        }
    }
    out
}

pub fn show(prog: &[Act], table: &Table, links: &Links) -> String {
    let one = |a: &Act| {
        let i = a.hole as usize;
        match a.op.hole() {
            Hole::None => a.op.name().to_string(),
            Hole::Column => format!("{}[{}]", a.op.name(), table.columns[i].name),
            Hole::Literal => format!("{}[{}]", a.op.name(), links.literals[i].text),
            Hole::Value => {
                let v = &links.values[i].1;
                format!("{}[{}={}]", a.op.name(), table.columns[v.column].name, v.phrase.join(" "))
            }
        }
    };
    prog.iter().map(one).collect::<Vec<_>>().join(" ").replace('\n', " ")
}
