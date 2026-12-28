//! 知識ベース（KQA Pro）への質問に答える実験。言語モデルは使わない。
//!
//! 知識ベースは、「もの」の属性と関係を書いた事実の集まり。行がもの、列が名前・種類・属性・関係で、1つのマスに
//! 値がいくつも入る、大きな表とみなす。1つ1つの事実には、「1971年に」のような条件が付くことがある。
//! 設計と結果は research/22 にある。

pub mod lab;
pub mod lang;
pub mod link;
pub mod score;
pub mod trial;
pub mod view;

use crate::table::cell::YEAR;
use crate::words::words;
use lang::Set;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// 列に入っているものの種類。番号は、列の種類を表す手がかり（40番）の値になる。
/// 日付・数・文字は、表と同じ番号。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u64)]
pub enum Sort {
    Date = 1,
    Number = 2,
    Text = 5,
    /// 関係。事実の主から相手へ
    Forward = 6,
    /// 関係。事実の相手から主へ
    Backward = 7,
    /// 「都市である」など、種類に当てはまるか
    Kind = 8,
    Name = 9,
}

/// 列がどこに付くか
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    /// もの
    Thing,
    /// 事実に付いた条件
    Fact,
}

pub struct Column {
    pub name: String,
    pub words: Vec<String>,
    pub tags: Vec<String>,
    pub sort: Sort,
    pub place: Place,
}

/// 値の読み方
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Read {
    Text,
    Number {
        value: f64,
        unit: u16,
    },
    /// 日付どうしを比べるための数（[`crate::table::cell::Date::order`] と同じ）。年だけの値もある。
    Date {
        order: f64,
        year: i32,
        whole: bool,
    },
}

/// 名前や値
pub struct Datum {
    pub text: String,
    pub words: Vec<String>,
    pub read: Read,
}

/// 事実の相手
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum To {
    Thing(u16),
    Datum(u32),
}

/// 事実1つ。ものの属性か関係
pub struct Fact {
    pub owner: u16,
    pub column: u16,
    pub to: To,
    /// データに書かれた順
    at: u32,
    /// 付いた条件（`Base::terms` の範囲）
    terms: (u32, u32),
}

pub const NAME: usize = 0;
/// 事実の、属性の値そのもの。ここから順に、文字・数・日付
pub const OWN: usize = 1;

pub struct Base {
    pub columns: Vec<Column>,
    pub data: Vec<Datum>,
    pub units: Vec<String>,
    /// ものと種類の名前（`data` の番号）。種類は、ものの後に続く。
    pub names: Vec<u32>,
    /// 種類を除いた、ものの数
    pub things: usize,
    /// 主と列の順に並ぶ
    pub facts: Vec<Fact>,
    /// ものごとの、事実の始まり
    starts: Vec<u32>,
    /// 列ごとの事実（関係と属性だけ）
    by_column: Vec<Vec<u32>>,
    /// 値ごとの、それを値とする属性の事実
    holders: Vec<Vec<u32>>,
    terms: Vec<(u16, u32)>,
    /// 種類の列ごとの、当てはまるもの
    members: HashMap<u16, std::sync::Arc<Set<u16>>>,
    /// ものごとの、値のある列（ビットの並び）と、そのどれかにあるもの
    has: Vec<u64>,
    any: Vec<u64>,
    /// 素子の穴に入れられる列
    masks: [Vec<u64>; 6],
    index: link::Index,
}

#[derive(Deserialize)]
struct RawValue {
    r#type: String,
    value: serde_json::Value,
    #[serde(default)]
    unit: String,
}

type RawTerms = BTreeMap<String, Vec<RawValue>>;

#[derive(Deserialize)]
struct RawAttribute {
    key: String,
    value: RawValue,
    qualifiers: RawTerms,
}

#[derive(Deserialize)]
struct RawRelation {
    predicate: String,
    object: String,
    direction: String,
    qualifiers: RawTerms,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawThing {
    name: String,
    instance_of: Vec<String>,
    #[serde(default)]
    attributes: Vec<RawAttribute>,
    #[serde(default)]
    relations: Vec<RawRelation>,
}

#[derive(Deserialize)]
struct Raw {
    concepts: BTreeMap<String, RawThing>,
    entities: BTreeMap<String, RawThing>,
}

/// 名前や値を、重ねずにためる
#[derive(Default)]
struct Data {
    all: Vec<Datum>,
    at: HashMap<(String, u8), u32>,
    units: Vec<String>,
}

impl Data {
    fn add(&mut self, text: String, read: Read) -> u32 {
        let key = (text, matches!(read, Read::Number { .. }) as u8 + 2 * matches!(read, Read::Date { .. }) as u8);
        if let Some(i) = self.at.get(&key) {
            return *i;
        }
        let i = self.all.len() as u32;
        self.all.push(Datum { words: words(&key.0), text: key.0.clone(), read });
        self.at.insert(key, i);
        i
    }

    fn read(&mut self, v: &RawValue) -> Result<u32, String> {
        let bad = || format!("読めない値があります：{} {}", v.r#type, v.value);
        match v.r#type.as_str() {
            "string" => Ok(self.add(v.value.as_str().ok_or_else(bad)?.into(), Read::Text)),
            "quantity" => {
                let value = v.value.as_f64().ok_or_else(bad)?;
                let unit = self.units.iter().position(|u| *u == v.unit).unwrap_or_else(|| {
                    self.units.push(v.unit.clone());
                    self.units.len() - 1
                });
                let shown = score::number(value);
                let text = if v.unit == "1" { shown } else { format!("{shown} {}", v.unit) };
                Ok(self.add(text, Read::Number { value, unit: unit as u16 }))
            }
            "year" => {
                let year = v.value.as_i64().ok_or_else(bad)? as i32;
                Ok(self.add(year.to_string(), Read::Date { order: year as f64 * YEAR, year, whole: false }))
            }
            "date" => {
                // 「1630/9/7」を、答えと同じ「1630-09-07」の形にする
                let part: Option<Vec<i32>> =
                    v.value.as_str().ok_or_else(bad)?.split('/').map(|p| p.parse().ok()).collect();
                let Some([y, m, d]) = part.as_deref() else { return Err(bad()) };
                let text = format!("{y:04}-{m:02}-{d:02}");
                let (year, order) = link::date(&text).ok_or_else(bad)?;
                Ok(self.add(text, Read::Date { order, year, whole: true }))
            }
            _ => Err(bad()),
        }
    }
}

impl Base {
    pub fn load(path: &Path) -> Result<Base, String> {
        let fail = |e: String| format!("{}: {e}", path.display());
        Base::parse(&std::fs::read_to_string(path).map_err(|e| fail(e.to_string()))?).map_err(fail)
    }

    pub fn parse(json: &str) -> Result<Base, String> {
        Base::build(serde_json::from_str(json).map_err(|e| e.to_string())?)
    }

    fn build(raw: Raw) -> Result<Base, String> {
        let ids: Vec<(&String, &RawThing)> = raw.entities.iter().chain(&raw.concepts).collect();
        let at: HashMap<&str, u16> = ids.iter().enumerate().map(|(i, (id, _))| (id.as_str(), i as u16)).collect();
        let things = raw.entities.len();
        let mut data = Data::default();

        // 列。名前の順に並べ、番号がファイルの読み方に左右されないようにする
        let mut columns: Vec<Column> = Vec::new();
        let mut column = |name: &str, sort: Sort, place: Place| {
            let own = words(name);
            let mut tags = own.clone();
            // 向きは、データに書いてある区別
            if sort == Sort::Backward {
                tags.extend(own.iter().map(|w| format!("←{w}")));
            }
            columns.push(Column { name: name.into(), words: own, tags, sort, place });
            columns.len() as u16 - 1
        };
        column("name", Sort::Name, Place::Thing);
        [Sort::Text, Sort::Number, Sort::Date].map(|s| column("value", s, Place::Fact));
        let sort = |v: &RawValue| match v.r#type.as_str() {
            "quantity" => Sort::Number,
            "string" => Sort::Text,
            _ => Sort::Date,
        };
        let (mut attributes, mut terms, mut relations) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        for t in raw.entities.values() {
            for (value, q) in t
                .attributes
                .iter()
                .map(|a| (Some(a), &a.qualifiers))
                .chain(t.relations.iter().map(|r| (None, &r.qualifiers)))
            {
                if let Some(a) = value {
                    attributes.entry(a.key.as_str()).or_insert(sort(&a.value));
                }
                q.iter().filter(|q| !q.1.is_empty()).for_each(|(k, v)| {
                    terms.entry(k.as_str()).or_insert(sort(&v[0]));
                });
            }
            t.relations.iter().for_each(|r| {
                relations.insert(r.predicate.as_str(), ());
            });
        }
        let attributes: HashMap<&str, u16> =
            attributes.into_iter().map(|(k, s)| (k, column(k, s, Place::Thing))).collect();
        let forward: HashMap<&str, u16> =
            relations.keys().map(|k| (*k, column(k, Sort::Forward, Place::Thing))).collect();
        let backward: HashMap<&str, u16> =
            relations.keys().map(|k| (*k, column(k, Sort::Backward, Place::Thing))).collect();
        let terms: HashMap<&str, u16> = terms.into_iter().map(|(k, s)| (k, column(k, s, Place::Fact))).collect();
        let kinds: BTreeMap<&str, ()> = raw.concepts.values().map(|c| (c.name.as_str(), ())).collect();
        let kinds: HashMap<&str, u16> = kinds.keys().map(|k| (*k, column(k, Sort::Kind, Place::Thing))).collect();

        // 事実
        let mut facts: Vec<Fact> = Vec::new();
        let mut add = |owner: u16, column: u16, to: To, terms: (u32, u32)| {
            let at = facts.len() as u32;
            facts.push(Fact { owner, column, to, at, terms });
        };
        let mut all_terms: Vec<(u16, u32)> = Vec::new();
        let mut put = |data: &mut Data, q: &RawTerms| -> Result<(u32, u32), String> {
            let from = all_terms.len() as u32;
            for (k, vs) in q {
                for v in vs {
                    all_terms.push((terms[k.as_str()], data.read(v)?));
                }
            }
            Ok((from, all_terms.len() as u32))
        };
        for (i, (_, t)) in ids.iter().enumerate() {
            for a in &t.attributes {
                let to = To::Datum(data.read(&a.value)?);
                let terms = put(&mut data, &a.qualifiers)?;
                add(i as u16, attributes[a.key.as_str()], to, terms);
            }
            for r in &t.relations {
                let object = *at.get(r.object.as_str()).ok_or(format!("{} がありません", r.object))?;
                let terms = put(&mut data, &r.qualifiers)?;
                let (own, other) = if r.direction == "forward" { (&forward, &backward) } else { (&backward, &forward) };
                let p = r.predicate.as_str();
                add(i as u16, own[p], To::Thing(object), terms);
                // 種類を相手とする関係は片側にしか書かれていないので、逆の向きを足す
                if object as usize >= things {
                    add(object, other[p], To::Thing(i as u16), terms);
                }
            }
        }
        facts.sort_by_key(|f| (f.owner, f.column));
        let starts = (0..=ids.len()).map(|i| facts.partition_point(|f| (f.owner as usize) < i) as u32).collect();
        let mut by_column: Vec<Vec<u32>> = vec![vec![]; columns.len()];
        let mut holders: Vec<Vec<u32>> = vec![vec![]; data.all.len()];
        for (i, f) in facts.iter().enumerate() {
            by_column[f.column as usize].push(i as u32);
            if let To::Datum(d) = f.to {
                holders[d as usize].push(i as u32);
            }
        }

        // 種類。上位の種類にも当てはまる
        let mut members: HashMap<u16, Vec<u16>> = HashMap::new();
        for (i, (_, t)) in ids.iter().enumerate().take(things) {
            let mut open: Vec<&String> = t.instance_of.iter().collect();
            let mut seen: Vec<&String> = Vec::new();
            while let Some(k) = open.pop() {
                if !seen.contains(&k) {
                    seen.push(k);
                    let c = raw.concepts.get(k).ok_or(format!("{k} がありません"))?;
                    members.entry(kinds[c.name.as_str()]).or_default().push(i as u16);
                    open.extend(&c.instance_of);
                }
            }
        }
        let wide = columns.len().div_ceil(64);
        let mut has = vec![0u64; ids.len() * wide];
        let mut mark = |i: usize, c: usize| has[i * wide + c / 64] |= 1 << (c % 64);
        facts.iter().for_each(|f| mark(f.owner as usize, f.column as usize));
        (0..ids.len()).for_each(|i| mark(i, NAME));
        members.iter().for_each(|(c, m)| m.iter().for_each(|i| mark(*i as usize, *c as usize)));

        let names: Vec<u32> = ids.iter().map(|(_, t)| data.add(t.name.clone(), Read::Text)).collect();
        holders.resize(data.all.len(), vec![]);
        let index = link::Index::new(&names, &facts, &all_terms, &data.all);
        let any = (0..wide).map(|i| has.iter().skip(i).step_by(wide).fold(0, |m, h| m | h)).collect();
        let mut base = Base {
            columns,
            data: data.all,
            units: data.units,
            names,
            things,
            facts,
            starts,
            by_column,
            holders,
            terms: all_terms,
            members: members.into_iter().map(|(c, m)| (c, Set::new(m))).collect(),
            has,
            any,
            masks: Default::default(),
            index,
        };
        base.masks = base.masks();
        Ok(base)
    }

    /// ものの、ある列の事実
    pub fn own(&self, thing: u16, column: u16) -> std::ops::Range<u32> {
        let (from, to) = (self.starts[thing as usize], self.starts[thing as usize + 1]);
        let part = &self.facts[from as usize..to as usize];
        let low = part.partition_point(|f| f.column < column) as u32;
        let high = part.partition_point(|f| f.column <= column) as u32;
        from + low..from + high
    }

    /// 質問に書いてある数や日付と同じ値を持つ、属性の事実
    fn same(&self, l: &crate::domain::Literal) -> std::sync::Arc<Set<u32>> {
        let ok = |d: &u32| lang::compare(self.data[*d as usize].read, l) == Some(std::cmp::Ordering::Equal);
        let data = (0..self.data.len() as u32).filter(ok);
        Set::new(data.flat_map(|d| self.holders[d as usize].iter().copied()).collect())
    }

    pub fn terms(&self, fact: u32) -> &[(u16, u32)] {
        let (from, to) = self.facts[fact as usize].terms;
        &self.terms[from as usize..to as usize]
    }
}
