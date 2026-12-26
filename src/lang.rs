//! 最下層の素子と実行器。ここは改変対象の外にある。
//!
//! 手順は素子を左から並べたもので、スタックを順に書き換える。
//! `[` から `]map` / `]keep` までは、リストの全要素に同じ計算を並べて行う。
//!
//! ```text
//! [ 2 * ]map sum      各要素を2倍して合計する
//! ```
//!
//! 手順のどこを切り出しても1つの語にできるので、「名前を付ける」が
//! 単なる部分列の置き換えで済む。繰り返しの素子がないため、必ず止まる。

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// 資源制限。どの版も超えられない。
const MAX_LIST: usize = 64;
const MAX_INT: i64 = 1_000_000;
const MAX_DEPTH: usize = 4;
/// [`State::kind`] の種類の数
pub const KINDS: usize = 4 + (MAX_DEPTH + 1) * 4;

macro_rules! prims {
    ($($id:ident $name:literal),* $(,)?) => {
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
        #[repr(u8)]
        pub enum Prim { $($id),* }

        impl Prim {
            pub const ALL: &'static [Prim] = &[$(Prim::$id),*];

            pub fn name(self) -> &'static str {
                match self { $(Prim::$id => $name),* }
            }

            pub fn from_name(s: &str) -> Option<Prim> {
                match s { $($name => Some(Prim::$id),)* _ => None }
            }
        }
    };
}

prims! {
    N0 "0", N1 "1", N2 "2", N3 "3", N4 "4", N5 "5", N6 "6", N7 "7", N8 "8", N9 "9",
    Add "+", Sub "-", Mul "*", Div "/", Mod "%", Eq "=", Lt "<", Max "max", Min "min",
    Dup "dup", Swap "swap", Pop "pop",
    Rev "rev", Sort "sort", Uniq "uniq", Len "len", Sum "sum", Head "head", Last "last",
    Take "take", Skip "skip", Cat "cat", Iota "iota", Wrap "wrap",
    Open "[", Map "]map", Keep "]keep",
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Val {
    Int(i64),
    List(Arc<[i64]>),
}

impl fmt::Display for Val {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Val::Int(n) => write!(f, "{n}"),
            Val::List(xs) => {
                let s: Vec<String> = xs.iter().map(i64::to_string).collect();
                write!(f, "[{}]", s.join(","))
            }
        }
    }
}

/// `[` の中。`src` の各要素について、`cols` に縦に並んだスタックを持つ。
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Inner {
    src: Arc<[i64]>,
    cols: Vec<Arc<[i64]>>,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct State {
    stack: Vec<Val>,
    inner: Option<Inner>,
}

fn small(n: i64) -> Option<i64> {
    (n.abs() <= MAX_INT).then_some(n)
}

fn binary(p: Prim, a: i64, b: i64) -> Option<i64> {
    small(match p {
        Prim::Add => a + b,
        Prim::Sub => a - b,
        Prim::Mul => a * b,
        Prim::Div if b != 0 => a.div_euclid(b),
        Prim::Mod if b != 0 => a.rem_euclid(b),
        Prim::Eq => (a == b) as i64,
        Prim::Lt => (a < b) as i64,
        Prim::Max => a.max(b),
        Prim::Min => a.min(b),
        _ => return None,
    })
}

impl State {
    pub fn new(input: &[Val]) -> Self {
        State { stack: input.to_vec(), inner: None }
    }

    /// 完結していれば、その唯一の値を返す。
    pub fn result(&self) -> Option<&Val> {
        match (&self.inner, self.stack.as_slice()) {
            (None, [v]) => Some(v),
            _ => None,
        }
    }

    /// 型の並びの種類。0〜3は `[` の中、4以降は外。続けられる素子はこれで決まる。
    pub fn kind(&self) -> usize {
        let int = |v: Option<&Val>| matches!(v, Some(Val::Int(_))) as usize;
        match (&self.inner, self.stack.len()) {
            (Some(i), _) => i.cols.len() - 1,
            (None, n) => 4 + n * 4 + int(self.stack.last()) * 2 + int(n.checked_sub(2).map(|i| &self.stack[i])),
        }
    }

    /// その種類の状態に、型の上で続けられるか。実行器自身に小さな値で試させて決める。
    pub fn accepts(kind: usize, p: Prim) -> bool {
        let val = |int| if int { Val::Int(1) } else { Val::List([1].into()) };
        let sample = if kind < 4 {
            let one: Arc<[i64]> = [1].into();
            State { stack: vec![], inner: Some(Inner { src: one.clone(), cols: vec![one; kind + 1] }) }
        } else {
            let (n, types) = ((kind - 4) / 4, (kind - 4) % 4);
            let mut stack = vec![val(false); n];
            if n >= 1 {
                stack[n - 1] = val(types & 2 != 0);
            }
            if n >= 2 {
                stack[n - 2] = val(types & 1 != 0);
            }
            State { stack, inner: None }
        };
        sample.step(p).is_some()
    }

    pub fn fingerprint(&self, h: &mut impl Hasher) {
        self.hash(h);
    }

    /// 素子を1つ実行する。型が合わない・上限を超える場合は None。
    pub fn step(&self, p: Prim) -> Option<State> {
        match &self.inner {
            Some(inner) => self.step_inner(inner, p),
            None => self.step_outer(p),
        }
    }

    fn step_inner(&self, inner: &Inner, p: Prim) -> Option<State> {
        use Prim::*;
        let cols = &inner.cols;
        let n = cols.len();
        let close = |xs: Arc<[i64]>| {
            let mut stack = self.stack.clone();
            stack.push(Val::List(xs));
            Some(State { stack, inner: None })
        };
        let mut next = match p {
            Map if n == 1 => return close(cols[0].clone()),
            Keep if n == 1 => {
                let kept = inner.src.iter().zip(cols[0].iter()).filter(|(_, c)| **c != 0);
                return close(kept.map(|(x, _)| *x).collect());
            }
            Dup | N0 | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N9 if n < MAX_DEPTH => cols.clone(),
            Swap | Add | Sub | Mul | Div | Mod | Eq | Lt | Max | Min if n >= 2 => cols.clone(),
            Pop if n >= 2 => cols.clone(),
            _ => return None,
        };
        match p {
            Dup => next.push(cols[n - 1].clone()),
            Swap => next.swap(n - 1, n - 2),
            Pop => {
                next.pop();
            }
            _ if (p as u8) <= N9 as u8 => next.push(vec![p as i64; inner.src.len()].into()),
            _ => {
                let b = next.pop()?;
                let a = next.pop()?;
                let c: Option<Arc<[i64]>> = a.iter().zip(b.iter()).map(|(a, b)| binary(p, *a, *b)).collect();
                next.push(c?);
            }
        }
        Some(State { stack: self.stack.clone(), inner: Some(Inner { src: inner.src.clone(), cols: next }) })
    }

    fn step_outer(&self, p: Prim) -> Option<State> {
        use Prim::*;
        use Val::*;
        let n = self.stack.len();
        let top = self.stack.last();
        let below = n.checked_sub(2).map(|i| &self.stack[i]);
        // (取り除く数, 積む値)
        let (cut, new) = match (p, below, top) {
            (Map | Keep, ..) => return None,
            (Open, _, Some(List(xs))) => {
                let stack = self.stack[..n - 1].to_vec();
                return Some(State { stack, inner: Some(Inner { src: xs.clone(), cols: vec![xs.clone()] }) });
            }
            (Swap, Some(_), Some(_)) => {
                let mut s = self.clone();
                s.stack.swap(n - 1, n - 2);
                return Some(s);
            }
            (Pop, Some(_), _) => {
                let mut s = self.clone();
                s.stack.pop();
                return Some(s);
            }
            (Dup, _, Some(v)) => (0, v.clone()),
            (Take, Some(List(xs)), Some(Int(k))) if *k >= 0 => (2, List(xs[..xs.len().min(*k as usize)].into())),
            (Skip, Some(List(xs)), Some(Int(k))) if *k >= 0 => (2, List(xs[xs.len().min(*k as usize)..].into())),
            (Cat, Some(List(a)), Some(List(b))) => (2, List(a.iter().chain(b.iter()).copied().collect())),
            (Iota, _, Some(Int(k))) if (0..=MAX_LIST as i64).contains(k) => (1, List((0..*k).collect())),
            (Wrap, _, Some(Int(k))) => (1, List([*k].into())),
            (Rev, _, Some(List(xs))) => (1, List(xs.iter().rev().copied().collect())),
            (Sort, _, Some(List(xs))) => {
                let mut v = xs.to_vec();
                v.sort_unstable();
                (1, List(v.into()))
            }
            (Uniq, _, Some(List(xs))) => {
                let mut v: Vec<i64> = Vec::with_capacity(xs.len());
                for x in xs.iter() {
                    if !v.contains(x) {
                        v.push(*x);
                    }
                }
                (1, List(v.into()))
            }
            (Len, _, Some(List(xs))) => (1, Int(xs.len() as i64)),
            (Sum, _, Some(List(xs))) => (1, Int(small(xs.iter().sum())?)),
            (Head, _, Some(List(xs))) => (1, Int(*xs.first()?)),
            (Last, _, Some(List(xs))) => (1, Int(*xs.last()?)),
            (Max, _, Some(List(xs))) => (1, Int(*xs.iter().max()?)),
            (Min, _, Some(List(xs))) => (1, Int(*xs.iter().min()?)),
            (_, Some(Int(a)), Some(Int(b))) if (Add as u8..=Min as u8).contains(&(p as u8)) => {
                (2, Int(binary(p, *a, *b)?))
            }
            _ if (p as u8) <= N9 as u8 => (0, Int(p as i64)),
            _ => return None,
        };
        if n - cut + 1 > MAX_DEPTH || matches!(&new, List(xs) if xs.len() > MAX_LIST) {
            return None;
        }
        let mut stack = Vec::with_capacity(n - cut + 1);
        stack.extend_from_slice(&self.stack[..n - cut]);
        stack.push(new);
        Some(State { stack, inner: None })
    }
}

/// 手順を最後まで実行する。途中で失敗したか、値が1つに定まらなければ None。
pub fn run(prog: &[Prim], input: &[Val]) -> Option<Val> {
    let mut s = State::new(input);
    for p in prog {
        s = s.step(*p)?;
    }
    s.result().cloned()
}

pub fn show(prog: &[Prim]) -> String {
    prog.iter().map(|p| p.name()).collect::<Vec<_>>().join(" ")
}

pub fn parse_prog(s: &str) -> Result<Vec<Prim>, String> {
    s.split_whitespace().map(|w| Prim::from_name(w).ok_or(format!("知らない素子です: {w}"))).collect()
}

/// `[1,2]`・`5`・`"abc"`（文字コードのリスト）を空白区切りで読む。
pub fn parse_vals(s: &str) -> Result<Vec<Val>, String> {
    let mut out = Vec::new();
    let mut rest = s.trim();
    while !rest.is_empty() {
        let (val, len) = if let Some(body) = rest.strip_prefix('[') {
            let end = body.find(']').ok_or("] がありません")?;
            let xs: Result<Vec<i64>, _> =
                body[..end].split([',', ' ']).filter(|t| !t.is_empty()).map(|t| t.trim().parse()).collect();
            (Val::List(xs.map_err(|_| format!("整数のリストではありません: [{}]", &body[..end]))?.into()), end + 2)
        } else if let Some(body) = rest.strip_prefix('"') {
            let end = body.find('"').ok_or("\" が閉じていません")?;
            (Val::List(body[..end].chars().map(|c| c as i64).collect()), end + 2)
        } else {
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            (Val::Int(rest[..end].parse().map_err(|_| format!("読めない値です: {}", &rest[..end]))?), end)
        };
        let ok = match &val {
            Val::Int(n) => n.abs() <= MAX_INT,
            Val::List(xs) => xs.len() <= MAX_LIST && xs.iter().all(|n| n.abs() <= MAX_INT),
        };
        if !ok {
            return Err(format!("大きすぎます（要素は{MAX_LIST}個、数の絶対値は{MAX_INT}まで）"));
        }
        out.push(val);
        rest = rest[len..].trim_start();
    }
    if out.is_empty() { Err("値がありません".into()) } else { Ok(out) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn go(prog: &str, input: &str) -> Option<String> {
        run(&parse_prog(prog).unwrap(), &parse_vals(input).unwrap()).map(|v| v.to_string())
    }

    #[test]
    fn 素子の動作() {
        assert_eq!(go("[ 2 * ]map sum", "[1,2,3]").unwrap(), "12");
        assert_eq!(go("[ 2 % ]keep", "[1,2,3,-3]").unwrap(), "[1,3,-3]");
        assert_eq!(go("dup rev cat", "[1,2]").unwrap(), "[1,2,2,1]");
        assert_eq!(go("sort 1 skip head", "[5,3,9]").unwrap(), "5");
        assert_eq!(go("uniq len iota", "[4,4,7]").unwrap(), "[0,1]");
        assert_eq!(go("take", "[4,5,6] 2").unwrap(), "[4,5]");
        assert_eq!(go("[ dup * ]map max", "[-3,2]").unwrap(), "9");
        assert_eq!(go("7 2 -", "1"), None, "値が2つ残る");
    }

    #[test]
    fn 失敗は値にならない() {
        assert_eq!(go("head", "[]"), None);
        assert_eq!(go("[ 0 / ]map", "[1]"), None);
        assert_eq!(go("[ 1 +", "[1]"), None, "閉じていない");
        assert_eq!(go("rev", "3"), None, "型が違う");
        let grow = "dup cat ".repeat(7);
        assert_eq!(go(&grow, "[1]"), None, "長さの上限");
        let big = "dup * ".repeat(9);
        assert_eq!(go(&big, "9"), None, "大きさの上限");
    }

    #[test]
    fn 値の読み書き() {
        let v = parse_vals("[1, -2] 7 \"ab\"").unwrap();
        assert_eq!(v.iter().map(Val::to_string).collect::<Vec<_>>(), ["[1,-2]", "7", "[97,98]"]);
        assert!(parse_vals("[1").is_err() && parse_vals("x").is_err() && parse_vals("").is_err());
        for p in Prim::ALL {
            assert_eq!(Prim::from_name(p.name()), Some(*p));
        }
    }
}
