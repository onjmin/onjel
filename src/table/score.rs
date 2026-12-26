//! 答え合わせ。公式の採点（evaluator.py 1.0.2）と同じ規則。

use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Text,
    Number(f64),
    Date(i32, i32, i32),
}

/// 答えの1項目
#[derive(Clone, Debug)]
pub struct Value {
    norm: String,
    kind: Kind,
}

/// 末尾から取り除ける並びが始まる、最も左の位置
fn tail(s: &[char], one: impl Fn(&[char], usize) -> Option<usize>) -> usize {
    (0..s.len())
        .find(|&start| {
            let mut at = start;
            while at < s.len() {
                match one(s, at) {
                    Some(n) => at = n,
                    None => return false,
                }
            }
            true
        })
        .unwrap_or(s.len())
}

/// `open` から始まり、最初の `close` で終わる部分の次の位置
fn enclosed(s: &[char], at: usize, open: char, close: char) -> Option<usize> {
    (s.get(at) == Some(&open)).then(|| s[at..].iter().position(|c| *c == close).map(|n| at + n + 1))?
}

pub fn normalize(text: &str) -> String {
    let mut s: Vec<char> = text
        .nfkd()
        .filter(|c| !is_combining_mark(*c))
        .map(|c| match c {
            '‘' | '’' | '´' | '`' => '\'',
            '“' | '”' => '"',
            '‐' | '‑' | '‒' | '–' | '—' | '−' => '-',
            _ => c,
        })
        .collect();
    let trim = |s: &[char]| s.iter().collect::<String>().trim().chars().collect::<Vec<char>>();
    loop {
        let old = s.clone();
        s = trim(&s);
        s.truncate(tail(&s, |s, at| match s[at] {
            '•' | '♦' | '†' | '‡' | '*' | '#' | '+' => Some(at + 1),
            _ => enclosed(s, at, '[', ']')
                .filter(|end| at > 0 || (end - at > 2 && s[at + 1..end - 1].iter().all(|c| c.is_ascii_digit()))),
        }));
        s = trim(&s);
        let from = tail(&s, |s, at| (at > 0 && s[at] == ' ').then(|| enclosed(s, at + 1, '(', ')'))?);
        s.truncate(from);
        s = trim(&s);
        if s.len() >= 2 && s[0] == '"' && s.iter().filter(|c| **c == '"').count() == 2 && s[s.len() - 1] == '"' {
            s = s[1..s.len() - 1].to_vec();
        }
        if s == old {
            break;
        }
    }
    if s.last() == Some(&'.') {
        s.pop();
    }
    let s: String = s.into_iter().collect();
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn number(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|n| n.is_finite())
}

fn date(s: &str) -> Option<(i32, i32, i32)> {
    let s = s.to_lowercase();
    let p: Vec<&str> = s.split('-').collect();
    let [y, m, d] = p.as_slice() else { return None };
    let part = |s: &str| if s == "xx" { Some(-1) } else { s.trim().parse::<i32>().ok() };
    let (y, m, d) = (if *y == "xxxx" { -1 } else { part(y)? }, part(m)?, part(d)?);
    let ok = (m == -1 || (1..=12).contains(&m)) && (d == -1 || (1..=31).contains(&d)) && (y, m, d) != (-1, -1, -1);
    ok.then_some((y, m, d))
}

impl Value {
    /// 元の文字列と、それを数や日付として読んだ文字列
    pub fn read(raw: &str, canon: &str) -> Value {
        let canon = if canon.is_empty() { raw } else { canon };
        let kind = match (number(canon), date(canon)) {
            (Some(n), _) => Kind::Number(n),
            (None, Some((y, -1, -1))) => Kind::Number(y as f64),
            (None, Some((y, m, d))) => Kind::Date(y, m, d),
            _ => Kind::Text,
        };
        Value { norm: normalize(raw), kind }
    }

    /// 系の答え
    pub fn text(s: &str) -> Value {
        Value::read(s, s)
    }

    /// 表記をそろえた文字列
    pub fn norm(&self) -> &str {
        &self.norm
    }

    pub fn number(n: f64) -> Value {
        Value { norm: show(n), kind: Kind::Number(n) }
    }

    fn matches(&self, other: &Value) -> bool {
        self.norm == other.norm
            || match (self.kind, other.kind) {
                (Kind::Number(a), Kind::Number(b)) => (a - b).abs() < 1e-6,
                (Kind::Date(..), Kind::Date(..)) => self.kind == other.kind,
                _ => false,
            }
    }

    /// 集合として重なりを除くときの同一性。公式の実装に合わせ、種類ごとに違う。
    fn same(&self, other: &Value) -> bool {
        match (self.kind, other.kind) {
            (Kind::Text, Kind::Text) => self.norm == other.norm,
            (Kind::Number(a), Kind::Number(b)) => round(a) == round(b),
            _ => self.kind == other.kind && self.kind != Kind::Text,
        }
    }
}

fn round(n: f64) -> f64 {
    if (n - n.round()).abs() < 1e-6 { n.trunc() } else { n }
}

pub fn show(n: f64) -> String {
    if (n - n.round()).abs() < 1e-6 { format!("{}", n.round() as i64) } else { format!("{n}") }
}

/// 重なりを除いた答え
pub fn values(all: impl IntoIterator<Item = Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for v in all {
        if !out.iter().any(|o| o.same(&v)) {
            out.push(v);
        }
    }
    out
}

/// 重なりを除きながら比べる [`correct`]。外れとわかった時点でやめる。
pub fn matches<'a>(target: &[Value], predicted: impl Iterator<Item = std::borrow::Cow<'a, Value>>) -> bool {
    let mut own: Vec<std::borrow::Cow<Value>> = Vec::with_capacity(target.len());
    for v in predicted {
        if !own.iter().any(|o| o.same(&v)) {
            if own.len() == target.len() {
                return false;
            }
            own.push(v);
        }
    }
    own.len() == target.len() && target.iter().all(|t| own.iter().any(|p| t.matches(p)))
}

/// 正解か。どちらも [`values`] で重なりを除いたもの。
pub fn correct(target: &[Value], predicted: &[Value]) -> bool {
    target.len() == predicted.len() && target.iter().all(|t| predicted.iter().any(|p| t.matches(p)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 表記の揺れをそろえる() {
        for (a, b) in [
            ("Café [1]", "cafe"),
            ("\"Devakanya\" (1943)†", "devakanya"),
            ("[12]", ""),
            ("[abc]", "[abc]"),
            ("1896–97.", "1896-97"),
            ("a  b\nc", "a b c"),
            ("(?)", "(?)"),
        ] {
            assert_eq!(normalize(a), b, "{a}");
        }
    }

    #[test]
    fn 答え合わせ() {
        let t = values([Value::read("7,169", "7169.0")]);
        assert!(correct(&t, &[Value::number(7169.0)]));
        assert!(correct(&t, &[Value::text("7,169")]));
        assert!(!correct(&t, &[Value::text("7,169 people")]));
        assert!(!correct(&t, &[Value::number(7169.0), Value::number(1.0)]));
        assert_eq!(values([Value::text("A"), Value::text("a"), Value::number(2.0), Value::text("2.0")]).len(), 2);
    }
}
