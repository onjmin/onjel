//! 結び付け役。質問の語句が、表のどの列・どの値を指しそうかを、文字の一致だけで挙げる。
//!
//! 答えや、使う操作は出さない。よくある語（the など）は、質問集での珍しさで軽くする。

use super::cell::{self, Date, is_year};
use super::lang::Rows;
use super::{Column, Table};
use std::collections::{BTreeMap, HashMap, HashSet};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

/// 1つの質問から挙げる値の候補の上限
const MAX_VALUES: usize = 16;

pub fn words(text: &str) -> Vec<String> {
    let s: Vec<char> = text.nfkd().filter(|c| !is_combining_mark(*c)).flat_map(char::to_lowercase).collect();
    let mut out: Vec<String> = Vec::new();
    let mut w = String::new();
    for i in 0..=s.len() {
        let digit = |i: usize| s.get(i).is_some_and(char::is_ascii_digit);
        match s.get(i) {
            Some(c) if c.is_alphanumeric() => {
                // 「piotr's」の s は捨て、「1990's」は「1990s」と読む
                let own = *c == 's' && i >= 2 && matches!(s[i - 1], '\'' | '’') && s[i - 2].is_alphanumeric();
                if own && !s.get(i + 1).is_some_and(|c| c.is_alphanumeric()) {
                    if digit(i - 2) {
                        out.last_mut().unwrap().push('s');
                    }
                    continue;
                }
                w.push(*c)
            }
            Some(',') if i > 0 && digit(i - 1) && digit(i + 1) && digit(i + 2) && digit(i + 3) => {}
            Some('.') if i > 0 && digit(i - 1) && digit(i + 1) && !w.contains('.') => w.push('.'),
            _ if !w.is_empty() => out.push(std::mem::take(&mut w)),
            _ => {}
        }
    }
    out
}

/// 語の珍しさ（ビット）。よくある語ほど0に近い。
pub struct Rarity {
    count: HashMap<String, u32>,
    total: f64,
}

impl Rarity {
    pub fn new<'a>(texts: impl IntoIterator<Item = &'a str>) -> Rarity {
        let mut r = Rarity { count: HashMap::new(), total: 1.0 };
        for t in texts {
            r.total += 1.0;
            for w in words(t).into_iter().collect::<HashSet<_>>() {
                *r.count.entry(w).or_default() += 1;
            }
        }
        r
    }

    /// その語が現れた質問の数
    pub fn count(&self, w: &str) -> u32 {
        self.count.get(w).copied().unwrap_or(0)
    }

    pub fn bits(&self, w: &str) -> f64 {
        (self.total / (self.count(w) as f64 + 0.5)).log2().max(0.0)
    }
}

/// 同じ語か。語尾だけの違い（team / teams、italy / italian）は許す。
pub fn same(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if !a.chars().chain(b.chars()).all(char::is_alphabetic) {
        return false;
    }
    let common = a.chars().zip(b.chars()).take_while(|(a, b)| a == b).count();
    common >= 4 && a.chars().count().max(b.chars().count()) - common <= 3
}

fn holds(cell: &[String], phrase: &[String]) -> bool {
    cell.windows(phrase.len()).any(|w| w.iter().zip(phrase).all(|(a, b)| same(a, b)))
}

/// 質問の語句が指す、ある列の値
#[derive(Clone, Debug)]
pub struct Value {
    pub column: usize,
    /// 質問の中の位置
    pub at: usize,
    /// マス全体と一致したか
    pub whole: bool,
    pub phrase: Vec<String>,
    pub rows: Rows,
}

/// 質問に書かれた数や日付。範囲（1990年代など）は両端を持つ。
#[derive(Clone, Debug, PartialEq)]
pub struct Literal {
    pub text: String,
    /// 質問の中の位置
    pub at: usize,
    pub low: f64,
    pub high: f64,
    pub date: bool,
}

/// 候補と、その費用（ビット）
pub struct Links {
    pub columns: Vec<f64>,
    pub values: Vec<(f64, Value)>,
    pub literals: Vec<Literal>,
}

fn costs(weights: &[f64]) -> Vec<f64> {
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|w| (sum / w).log2()).collect()
}

impl Links {
    pub fn new(question: &str, table: &Table, rarity: &Rarity) -> Links {
        let q = words(question);
        let bits = |ws: &[String]| ws.iter().map(|w| rarity.bits(w)).sum::<f64>();
        let column = |c: &Column| {
            let hit: Vec<String> = c.words.iter().filter(|w| q.iter().any(|q| same(q, w))).cloned().collect();
            0.1 + if hit.is_empty() { 0.0 } else { bits(&hit) / bits(&c.words).max(1.0) }
        };
        let columns = costs(&table.columns.iter().map(column).collect::<Vec<_>>());

        let mut values: Vec<(f64, Value)> = Vec::new();
        for (i, c) in table.columns.iter().enumerate() {
            // 質問の中の位置と長さ → マス全体と一致したことがあるか
            let mut spans: BTreeMap<(usize, usize), bool> = BTreeMap::new();
            for cell in &c.cells {
                for (at, _) in q.iter().enumerate() {
                    for from in 0..cell.words.len() {
                        let n = q[at..].iter().zip(&cell.words[from..]).take_while(|(a, b)| same(a, b)).count();
                        let starts = at == 0 || from == 0 || !same(&q[at - 1], &cell.words[from - 1]);
                        if n > 0 && starts {
                            *spans.entry((at, n)).or_default() |= n == cell.words.len();
                        }
                    }
                }
            }
            for ((at, n), whole) in spans {
                let phrase = q[at..at + n].to_vec();
                let weight = bits(&phrase) * if whole { 1.0 } else { 0.5 };
                let v = Value { column: i, at, whole, rows: rows(i, &phrase, table), phrase };
                if weight > 0.0 && !values.iter().any(|(_, o)| o.column == i && o.phrase == v.phrase) {
                    values.push((weight, v));
                }
            }
        }
        values.sort_by(|a, b| b.0.total_cmp(&a.0));
        values.truncate(MAX_VALUES);
        let cost = costs(&values.iter().map(|v| v.0).collect::<Vec<_>>());
        values.iter_mut().zip(cost).for_each(|(v, c)| v.0 = c);
        Links { columns, values, literals: literals(&q) }
    }

    /// 同じ語句を、中身を入れ替えた表に結び付け直す。
    pub fn rebind(&self, table: &Table) -> Links {
        let bind = |v: &Value| Value { rows: rows(v.column, &v.phrase, table), ..v.clone() };
        let values = self.values.iter().map(|(c, v)| (*c, bind(v))).collect();
        Links { columns: self.columns.clone(), values, literals: self.literals.clone() }
    }
}

fn rows(column: usize, phrase: &[String], table: &Table) -> Rows {
    let cells = &table.columns[column].cells;
    (0..table.rows as u16).filter(|r| holds(&cells[*r as usize].words, phrase)).collect()
}

const NUMBERS: [&str; 13] =
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"];
const ORDINALS: [&str; 11] =
    ["zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"];

fn literals(q: &[String]) -> Vec<Literal> {
    let mut out: Vec<Literal> = Vec::new();
    let mut add = |at: usize, text: String, low: f64, high: f64, date: bool| {
        if !out.iter().any(|l| l.text == text && (l.low, l.high, l.date) == (low, high, date)) {
            out.push(Literal { text, at, low, high, date });
        }
    };
    for (i, w) in q.iter().enumerate() {
        let digits = w.trim_end_matches(char::is_alphabetic);
        if let Some(n) = NUMBERS.iter().chain(&ORDINALS).position(|x| x == w) {
            let n = (if n < NUMBERS.len() { n } else { n - NUMBERS.len() }) as f64;
            add(i, w.clone(), n, n, false);
        } else if let Ok(n) = digits.parse::<f64>() {
            if w.ends_with('s') && is_year(n) && n % 10.0 == 0.0 {
                add(i, w.clone(), n, n + 9.0, false);
                if n % 100.0 == 0.0 {
                    add(i, w.clone(), n, n + 99.0, false);
                }
            } else {
                add(i, w.clone(), n, n, false);
            }
        }
        if cell::month(w).is_some() {
            let to = (i + 3).min(q.len());
            let near = &q[i.saturating_sub(1)..to];
            if let Some(d) = cell::date(near) {
                let end = Date { day: Some(d.day.unwrap_or(31)), ..d };
                add(i, near.join(" "), d.order(), end.order(), true);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 語に分ける() {
        let w = |s: &str| words(s).join(" ");
        assert_eq!(
            w("In the 1990's, Piotr's usl a-league had 7,169.5 fans?"),
            "in the 1990s piotr usl a league had 7169.5 fans"
        );
    }

    #[test]
    fn 語句を値に結び付ける() {
        let t = Table::parse("Team\tNation\nCrettyard\tIreland\nSan Jose\tItaly\nJose\tIreland").unwrap();
        let r = Rarity::new(["who won the game", "what is the team", "the first of the two"]);
        let l = Links::new("which italian team beat san jose in the 1980s", &t, &r);
        let find = |p: &str| l.values.iter().find(|v| v.1.phrase.join(" ") == p).map(|v| v.1.rows.to_vec());
        assert_eq!(find("san jose"), Some(vec![1]));
        assert_eq!(find("jose"), Some(vec![1, 2]));
        assert_eq!(find("italian"), Some(vec![1]));
        assert!(l.columns[0] < l.columns[1]);
        assert_eq!((l.literals[0].low, l.literals[0].high), (1980.0, 1989.0));
    }
}
