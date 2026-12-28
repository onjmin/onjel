//! 結び付け役。質問の語句が、知識ベースのどの名前・値・列を指しそうかを、文字の一致だけで挙げる。
//!
//! 答えや、使う操作は出さない。名前と値は、全体が質問に現れるものだけを挙げる。

use super::lang::{Set, compare};
use super::{Base, Column, Datum, Fact, NAME, Read, To};
use crate::domain::Literal;
use crate::table::cell::Date;
use crate::table::link as table;
use crate::words::{Rarity, same, words};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// 1つの質問から挙げる値の候補の上限
const MAX_VALUES: usize = 16;
/// 質問と照らす語句の長さの上限
const MAX_PHRASE: usize = 24;

/// 「1914-11-13」の年と、日付どうしを比べるための数
pub fn date(text: &str) -> Option<(i32, f64)> {
    let (sign, rest) = text.strip_prefix('-').map_or((1, text), |r| (-1, r));
    let mut n = rest.split('-').map(|p| p.trim().parse::<i32>().ok());
    let (Some(Some(y)), Some(Some(m)), Some(Some(d)), None) = (n.next(), n.next(), n.next(), n.next()) else {
        return None;
    };
    ((1..=12).contains(&m) && (1..=31).contains(&d)).then(|| {
        let year = sign * y;
        (year, Date { year: Some(year), month: m as u32, day: Some(d as u32) }.order())
    })
}

/// ある列に、同じ語句を値として持つもの
struct Entry {
    column: u16,
    rows: Arc<Set<u16>>,
    facts: Arc<Set<u32>>,
}

/// 語句 → それを名前や値として持つもの
pub struct Index(HashMap<String, Vec<Entry>>);

impl Index {
    pub fn new(names: &[u32], facts: &[Fact], terms: &[(u16, u32)], data: &[Datum]) -> Index {
        let mut all: BTreeMap<(String, u16), (Vec<u16>, Vec<u32>)> = BTreeMap::new();
        let phrase = |i: u32| data[i as usize].words.join(" ");
        for (i, name) in names.iter().enumerate() {
            all.entry((phrase(*name), NAME as u16)).or_default().0.push(i as u16);
        }
        let text = |i: u32| data[i as usize].read == Read::Text;
        for (i, f) in facts.iter().enumerate() {
            if let To::Datum(d) = f.to
                && text(d)
            {
                let e = all.entry((phrase(d), f.column)).or_default();
                e.0.push(f.owner);
                e.1.push(i as u32);
            }
            for (column, d) in &terms[f.terms.0 as usize..f.terms.1 as usize] {
                if text(*d) {
                    all.entry((phrase(*d), *column)).or_default().1.push(i as u32);
                }
            }
        }
        let mut index: HashMap<String, Vec<Entry>> = HashMap::new();
        for ((phrase, column), (rows, facts)) in all {
            if !phrase.is_empty() {
                index.entry(phrase).or_default().push(Entry { column, rows: Set::new(rows), facts: Set::new(facts) });
            }
        }
        Index(index)
    }
}

/// 質問の語句が指す、ある列の値
pub struct Value {
    pub column: u16,
    /// 質問の中の位置。同じ語句が何度も出てくれば、いくつもある
    pub at: Vec<usize>,
    pub phrase: Vec<String>,
    /// 同じ語句の値に共通の番号
    pub id: u32,
    /// その値を持つものと、事実
    pub rows: Arc<Set<u16>>,
    pub facts: Arc<Set<u32>>,
}

/// 候補と、その費用（ビット）
pub struct Links {
    /// 名前が質問に現れる列と、その費用
    columns: Vec<(u16, f64)>,
    /// ほかの列の費用
    other: f64,
    pub values: Vec<(f64, Value)>,
    /// ものを指す候補、事実を指す候補、ものの属性の値を指す候補の番号
    pub of: Arc<[u16]>,
    pub with: Arc<[u16]>,
    pub is: Arc<[u16]>,
    pub literals: Vec<Literal>,
    /// 数・日付ごとの、同じ値を持つ属性の事実
    pub equal: Vec<Arc<Set<u32>>>,
}

impl Value {
    /// まだ使っていない位置。質問の同じ語は、1度しか使えない
    pub fn free(&self, used: u64) -> Option<u64> {
        let span = |at: &usize| (*at..(at + self.phrase.len()).min(64)).fold(0, |m, i| m | 1 << i);
        self.at.iter().map(span).find(|s| s & used == 0)
    }
}

impl Links {
    /// 使った語句のうち、ものの名前を指すもの
    pub fn named(&self, said: u32) -> impl Iterator<Item = &Value> {
        self.values.iter().map(|v| &v.1).filter(move |v| v.column as usize == NAME && said >> v.id & 1 == 1)
    }

    /// 使った語句や数を、そのまま答えているか
    pub fn repeats(&self, answer: &Datum, said: u32, used: u64) -> bool {
        let phrase = |v: &(f64, Value)| said >> v.1.id & 1 == 1 && v.1.phrase == answer.words;
        // 「1978年」から選んで「1978-04-02」と答えるのは、繰り返しではない
        let finer = |l: &Literal| matches!(answer.read, Read::Date { whole: true, .. }) && !l.date;
        let same = |l: &Literal| compare(answer.read, l) == Some(Ordering::Equal) && !finer(l);
        self.values.iter().any(phrase) || self.literals.iter().any(|l| used >> l.at.min(63) & 1 == 1 && same(l))
    }

    pub fn new(question: &str, base: &Base, rarity: &Rarity) -> Links {
        let q = words(question);
        let bits = |ws: &mut dyn Iterator<Item = &String>| ws.map(|w| rarity.bits(w)).sum::<f64>();
        // 表では一致した割合だけを見る。ここでは列が2千以上あるので、珍しい語が長く一致した名前ほど安くする
        const LEAST: f64 = 0.1;
        let weight = |c: &Column| {
            let hit = bits(&mut c.words.iter().filter(|w| q.iter().any(|q| same(q, w))));
            // 一致した割合 × 一致した語の珍しさ（5ビットを1とする）
            if hit > 0.0 { hit / bits(&mut c.words.iter()).max(1.0) * hit / 5.0 } else { 0.0 }
        };
        let hits: Vec<(u16, f64)> = base.columns.iter().enumerate().map(|(i, c)| (i as u16, weight(c))).collect();
        let sum: f64 = hits.iter().map(|h| LEAST + h.1).sum();
        let columns = hits.iter().filter(|h| h.1 > 0.0).map(|h| (h.0, (sum / (LEAST + h.1)).log2())).collect();

        let mut values: Vec<(f64, Value)> = Vec::new();
        for at in 0..q.len() {
            for n in 1..=MAX_PHRASE.min(q.len() - at) {
                let phrase = &q[at..at + n];
                for e in base.index.0.get(&phrase.join(" ")).into_iter().flatten() {
                    let weight = bits(&mut phrase.iter());
                    if weight <= 0.0 {
                        continue;
                    }
                    if let Some(old) = values.iter_mut().find(|(_, o)| o.column == e.column && o.phrase == phrase) {
                        old.1.at.push(at);
                        continue;
                    }
                    let (rows, facts, at) = (e.rows.clone(), e.facts.clone(), vec![at]);
                    values.push((weight, Value { column: e.column, at, phrase: phrase.to_vec(), id: 0, rows, facts }));
                }
            }
        }
        values.sort_by(|a, b| b.0.total_cmp(&a.0));
        values.truncate(MAX_VALUES);
        for i in 0..values.len() {
            let same = values.iter().position(|v| v.1.phrase == values[i].1.phrase);
            values[i].1.id = same.unwrap_or(i) as u32;
        }
        let sum_values: f64 = values.iter().map(|v| v.0).sum();
        values.iter_mut().for_each(|v| v.0 = (sum_values / v.0).log2());
        let literals = literals(&q, &values);
        let own = |f: fn(&Value) -> bool| (0..values.len() as u16).filter(|i| f(&values[*i as usize].1)).collect();
        let of = own(|v| !v.rows.rows.is_empty());
        let with = own(|v| !v.facts.rows.is_empty());
        let is = own(|v| v.column as usize != NAME && !v.rows.rows.is_empty());
        let equal = literals.iter().map(|l| base.same(l)).collect();
        Links { columns, other: (sum / LEAST).log2(), values, of, with, is, literals, equal }
    }

    pub fn column(&self, i: usize) -> f64 {
        self.columns.binary_search_by_key(&(i as u16), |c| c.0).map_or(self.other, |at| self.columns[at].1)
    }
}

/// 質問に書かれた数と日付。「1914-11-13」は1つの日付と読む。2語以上の名前や値の中の数は挙げない。
fn literals(q: &[String], values: &[(f64, Value)]) -> Vec<Literal> {
    let mut out = Vec::new();
    let mut taken = vec![false; q.len()];
    for at in 0..q.len().saturating_sub(2) {
        let three = &q[at..at + 3];
        let sizes = three.iter().map(String::len).eq([4, 2, 2]);
        if let Some((_, order)) = date(&three.join("-")).filter(|_| sizes) {
            out.push(Literal { text: three.join("-"), at, low: order, high: order, date: true });
            taken[at..at + 3].fill(true);
        }
    }
    for (_, v) in values.iter().filter(|v| v.1.phrase.len() > 1) {
        v.at.iter().for_each(|at| taken[*at..at + v.phrase.len()].fill(true));
    }
    out.extend(table::literals(q).into_iter().filter(|l| !taken[l.at]));
    out
}
