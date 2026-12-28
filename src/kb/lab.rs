//! 作る用の問題に付いている正しい手順（KoPL）を、onjel の素子で書き直せるかを調べる。
//!
//! 素子と道具が足りているかを見るためのもので、学ぶときにも答えるときにも使わない。

use super::lang::{Act, Op, State, Val, accepts, show};
use super::link::{Links, date};
use super::score::Answer;
use super::view::{Question, Task, View};
use super::{Base, Column, NAME, OWN, Place, Sort};
use crate::domain::{Domain, Literal};
use crate::guide::{Guide, Limit, Model, Trace};
use crate::learn::{Config, Version, learn};
use crate::words::{Rarity, words};
use rayon::prelude::*;
use serde_json::{Value as Json, json};
use std::path::Path;

type Program = Vec<Act>;

/// 正しい手順の操作1つ
struct Step<'a> {
    name: &'a str,
    given: Vec<&'a str>,
    from: Vec<usize>,
}

struct Writer<'a> {
    base: &'a Base,
    links: &'a Links,
    steps: Vec<Step<'a>>,
}

fn act(op: Op, hole: usize) -> Act {
    Act { op, hole: hole as u16 }
}

fn join<const N: usize>(parts: [Program; N]) -> Program {
    parts.into_iter().flatten().collect()
}

impl<'a> Writer<'a> {
    fn new(base: &'a Base, links: &'a Links, program: &'a [Json]) -> Writer<'a> {
        let step = |f: &'a Json| Step {
            name: f["function"].as_str().unwrap_or_default(),
            given: f["inputs"].as_array().into_iter().flatten().filter_map(Json::as_str).collect(),
            from: f["dependencies"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|d| d.as_u64().unwrap_or(0) as usize)
                .collect(),
        };
        Writer { base, links, steps: program.iter().map(step).collect() }
    }

    fn column(&self, name: &str, ok: impl Fn(&Column) -> bool) -> Result<usize, String> {
        let own = self.base.columns.iter().enumerate().skip(OWN + 3).find(|(_, c)| c.name == name && ok(c));
        own.map(|c| c.0).ok_or(format!("列がない {name}"))
    }

    fn attribute(&self, name: &str) -> Result<usize, String> {
        self.column(name, |c| c.place == Place::Thing && matches!(c.sort, Sort::Number | Sort::Date | Sort::Text))
    }

    fn term(&self, name: &str) -> Result<usize, String> {
        self.column(name, |c| c.place == Place::Fact)
    }

    fn relation(&self, name: &str, direction: &str) -> Result<usize, String> {
        let sort = if direction == "forward" { Sort::Forward } else { Sort::Backward };
        self.column(name, |c| c.sort == sort)
    }

    /// 属性や条件の値そのものを指す列
    fn own(&self, column: usize) -> usize {
        OWN + match self.base.columns[column].sort {
            Sort::Text => 0,
            Sort::Number => 1,
            _ => 2,
        }
    }

    fn value(&self, column: usize, text: &str) -> Result<usize, String> {
        let phrase = words(text);
        let own = |v: &(f64, super::link::Value)| v.1.column as usize == column && v.1.phrase == phrase;
        self.links.values.iter().position(own).ok_or("値の候補にない".into())
    }

    fn literal(&self, text: &str) -> Result<usize, String> {
        let first = text.split_whitespace().next().unwrap_or_default();
        let near = |l: &Literal, n: f64| (n - l.low).abs() < 1e-9 * n.abs().max(1.0);
        let own = |l: &Literal| match date(first) {
            Some((_, order)) => l.date && l.low == order,
            None => !l.date && l.low == l.high && first.parse::<f64>().is_ok_and(|n| near(l, n)),
        };
        self.links.literals.iter().position(own).ok_or("数の候補にない".into())
    }

    /// 数や日付で絞る
    fn compare(&self, text: &str, op: &str, column: usize) -> Result<Program, String> {
        let op = match op {
            "=" => Op::In,
            ">" => Op::Above,
            "<" => Op::Below,
            _ => Op::Unlike,
        };
        Ok(vec![act(Op::Lit, self.literal(text)?), act(op, column)])
    }

    /// 絞っても変わらないなら、素子は使わない
    fn narrow(&self, before: Program, more: Program) -> Program {
        let rows = |p: &[Act]| match self.run(p)?.stack.pop()? {
            Val::Rows { set, .. } => Some(set.rows.clone()),
            _ => None,
        };
        let after = [before.clone(), more.clone()].concat();
        let (all, few, own) = (rows(&before), rows(&after), rows(&more[..more.len() - 1]));
        // 2つの集まりが同じなら、「かつ」は要らない
        if all.is_some() && (all == few || all == own) { before } else { after }
    }

    /// 条件の付いた事実まで。`i` は、事実を選ぶ操作
    fn facts(&self, i: usize) -> Result<Program, String> {
        let Step { name, given: x, from } = &self.steps[i];
        let below = self.write(from[0])?;
        Ok(match *name {
            "Relate" => join([below, vec![act(Op::Open, self.relation(x[0], x[1])?)]]),
            "FilterStr" => join([below, vec![act(Op::With, self.value(self.attribute(x[0])?, x[1])?)]]),
            _ if x[2] == "=" => {
                join([below, vec![act(Op::Lit, self.literal(x[1])?), act(Op::When, self.attribute(x[0])?)]])
            }
            _ => {
                let column = self.attribute(x[0])?;
                join([below, vec![act(Op::Open, column)], self.compare(x[1], x[2], self.own(column))?])
            }
        })
    }

    /// 事実を、付いた条件で絞る
    fn picked(&self, term: &str, text: &str, op: &str) -> Result<Program, String> {
        let column = self.term(term)?;
        if self.base.columns[column].sort == Sort::Text {
            return Ok(vec![act(Op::With, self.value(column, text)?)]);
        }
        self.compare(text, op, column)
    }

    /// `i` 番目の操作までを、素子の並びに書き直す
    fn write(&self, i: usize) -> Result<Program, String> {
        let Step { name, given: x, from } = &self.steps[i];
        let before = |k: usize| self.write(from[k]);
        let everything = |k: usize| self.steps[from[k]].name == "FindAll";
        Ok(match *name {
            "FindAll" => vec![act(Op::All, 0)],
            "Find" => vec![act(Op::Of, self.value(NAME, x[0])?)],
            "FilterConcept" => {
                let kind = self.column(x[0], |c| c.sort == Sort::Kind)?;
                self.narrow(before(0)?, vec![act(Op::Kind, kind)])
            }
            "FilterStr" => {
                let own = vec![act(Op::Of, self.value(self.attribute(x[0])?, x[1])?)];
                if everything(0) { own } else { self.narrow(before(0)?, join([own, vec![act(Op::And, 0)]])) }
            }
            "FilterNum" | "FilterYear" | "FilterDate" => {
                self.narrow(before(0)?, self.compare(x[1], x[2], self.attribute(x[0])?)?)
            }
            "QFilterStr" | "QFilterNum" | "QFilterYear" | "QFilterDate" => {
                let op = x.get(2).copied().unwrap_or("=");
                join([self.facts(from[0])?, self.picked(x[0], x[1], op)?, vec![act(Op::Back, 0)]])
            }
            "Relate" => join([before(0)?, vec![act(Op::Walk, self.relation(x[0], x[1])?)]]),
            "And" => self.narrow(before(0)?, join([before(1)?, vec![act(Op::And, 0)]])),
            "Or" => {
                let (a, b) = (before(0)?, before(1)?);
                match (self.run(&a), self.run(&b)) {
                    (None, Some(_)) => b,
                    (Some(_), None) => a,
                    _ => join([a, b, vec![act(Op::Or, 0)]]),
                }
            }
            "What" | "QueryName" => before(0)?,
            "Count" => join([before(0)?, vec![act(Op::Count, 0)]]),
            "SelectBetween" | "SelectAmong" => {
                let op = if matches!(x[1], "greater" | "largest") { Op::Most } else { Op::Least };
                let pick = vec![act(op, self.attribute(x[0])?)];
                if *name == "SelectAmong" {
                    join([before(0)?, pick])
                } else {
                    join([before(0)?, before(1)?, vec![act(Op::Or, 0)], pick])
                }
            }
            "QueryAttr" => join([before(0)?, vec![act(Op::Get, self.attribute(x[0])?)]]),
            "QueryAttrUnderCondition" => {
                let column = self.attribute(x[0])?;
                let get = vec![act(Op::Get, self.own(column))];
                join([before(0)?, vec![act(Op::Open, column)], self.picked(x[1], x[2], "=")?, get])
            }
            "QueryAttrQualifier" => {
                let column = self.attribute(x[0])?;
                let open = if self.base.columns[column].sort == Sort::Text {
                    vec![act(Op::With, self.value(column, x[1])?)]
                } else {
                    vec![act(Op::Lit, self.literal(x[1])?), act(Op::When, column)]
                };
                join([before(0)?, open, vec![act(Op::Get, self.term(x[2])?)]])
            }
            "QueryRelation" => join([before(0)?, before(1)?, vec![act(Op::Between, 0)]]),
            "QueryRelationQualifier" => {
                join([before(0)?, before(1)?, vec![act(Op::Join, 0), act(Op::Get, self.term(x[1])?)]])
            }
            "VerifyStr" => {
                let g = &self.steps[from[0]];
                if g.name != "QueryAttr" {
                    return Err("文字を比べる素子がない".into());
                }
                let own = self.value(self.attribute(g.given[0])?, x[0])?;
                join([self.write(g.from[0])?, vec![act(Op::Is, own)]])
            }
            "VerifyNum" | "VerifyYear" | "VerifyDate" => {
                let op = match x[1] {
                    "=" => Op::Same,
                    "!=" => Op::Differ,
                    ">" => Op::Over,
                    _ => Op::Under,
                };
                join([before(0)?, vec![act(op, self.literal(x[0])?)]])
            }
            _ => return Err(format!("知らない操作 {name}")),
        })
    }

    fn run(&self, p: &[Act]) -> Option<State> {
        p.iter().try_fold(State::default(), |s, a| {
            let fits = self.base.fits(a.op, &s, self.links).is_none_or(|f| f.contains(&a.hole));
            if accepts(a.op, s.kind()) && fits { s.step(*a, self.base, self.links) } else { None }
        })
    }
}

/// 手順の、段ごとの費用（ビット）
fn path(trace: &Trace<View>, p: &[Act], base: &Base, links: &Links) -> Json {
    let (mut at, mut out) = (0u32, Vec::new());
    for a in p {
        let next = |i: &usize| trace.ways[*i].iter().any(|w| w.0 == at && w.1 == *a);
        let Some(i) = (0..trace.nodes.len()).find(next) else {
            out.push(json!([show(&[*a], base, links), "見つからない"]));
            return out.into();
        };
        let bits = f64::from(trace.nodes[i].cost.saturating_sub(trace.nodes[at as usize].cost)) / 256.0;
        out.push(json!([show(&[*a], base, links), (bits * 10.0).round() / 10.0]));
        at = i as u32;
    }
    let stop = trace.stops.iter().find(|s| s.1 == at).map(|s| f64::from(s.0 - trace.nodes[at as usize].cost) / 256.0);
    out.push(json!(["止まる", stop.map(|s| (s * 10.0).round() / 10.0)]));
    out.into()
}

/// 書き直した手順が正解を出すか、出さないなら何が足りないかを、1問ずつ書き出す。
///
/// 経験なしの探索が正解に着くかと、書き直した手順の費用が、最も安い「正解に着く手順」より何ビット高いかも添える。
///
/// `learned` があれば、それで学んだ後の費用を見る。
pub fn gold(base: &Base, learned: Option<&Path>, list: &Path, dump: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(list).map_err(|e| format!("{}: {e}", list.display()))?;
    let all: Vec<Json> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let texts: Vec<&str> = all.iter().map(|q| q["question"].as_str().unwrap_or_default()).collect();
    let config = Config::default();
    let version = match learned {
        Some(path) => {
            let given = super::trial::read(path)?;
            learn(&given.iter().map(|question| Task { question, base }).collect::<Vec<_>>(), &config, 1).0
        }
        None => Version { rarity: Rarity::new(texts.iter().copied()), ..Version::blank::<Op>() },
    };
    let one = |(q, text): (&Json, &&str)| {
        let answer = q["answer"].as_str().map(Answer::read);
        let question = Question { id: String::new(), text: text.to_string(), answer };
        let task = Task { question: &question, base };
        let scene = version.scene(&task);
        let links = &scene.domain.links;
        let steps = q["program"].as_array().cloned().unwrap_or_default();
        let w = Writer::new(base, links, &steps);
        let mut guide = Guide::new(&version.model, &scene);
        let start = std::time::Instant::now();
        let trace = guide.search(Limit { budget: config.budget, margin: config.margins.0 }, true);
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let found = trace.programs(config.programs);
        let kind = steps.last().map(|f| &f["function"]);
        let mut line = json!({
            "id": q["id"], "question": text, "answer": q["answer"], "kind": kind, "ms": ms, "work": trace.work,
            "first": trace.hits.first().map(|h| h.0), "values": links.values.len(), "literals": links.literals.len(),
            "found": found.iter().take(5).map(|p| show(&p.1, base, links)).collect::<Vec<_>>(),
        });
        match w.write(steps.len() - 1) {
            Err(e) => line["lack"] = e.into(),
            Ok(p) => {
                line["program"] = show(&p, base, links).into();
                line["steps"] = p.len().into();
                line["rank"] = found.iter().position(|f| f.1 == p).into();
                match w.run(&p).and_then(|s| s.shown(base, links)) {
                    None => line["lack"] = "動かない".into(),
                    Some(s) if View::correct(&question.answer, &Some(Answer::read(&s))) => {
                        if let Some(first) = found.first() {
                            let share = guide.shares(&[first.1.clone(), p]);
                            line["above"] = (share[0] / share[1]).log2().into();
                        }
                    }
                    Some(s) => line["lack"] = format!("答えが違う {s}").into(),
                }
                if learned.is_some() {
                    // 部品を外し、段ごとの費用を見る
                    let model = Model { parts: vec![], ..version.model.clone() };
                    let mut guide = Guide::new(&model, &scene);
                    let trace = guide.search(Limit { budget: 100_000, margin: 40.0 }, true);
                    line["path"] = path(&trace, &w.write(steps.len() - 1).unwrap_or_default(), base, links);
                    let blind = version.blind(&task);
                    let limit = Limit { budget: config.budget, margin: config.margins.1 };
                    let answers = Guide::new(&version.model, &blind).search(limit, false).candidates(&blind.domain);
                    if let Some(c) = answers.first() {
                        line["pred"] = c.shown.first().cloned().into();
                        line["chosen"] = path(&trace, &c.program, base, links);
                    }
                }
            }
        }
        line
    };
    let lines: Vec<Json> = all.par_iter().zip(&texts).map(one).collect();
    let rate = |f: &dyn Fn(&Json) -> bool| 100.0 * lines.iter().filter(|l| f(l)).count() as f64 / lines.len() as f64;
    println!("{}問\t正しい手順を書き直せて、正解になる {:.1}%", lines.len(), rate(&|l| l["lack"].is_null()));
    println!("経験なしの探索が正解に着く {:.1}%", rate(&|l| !l["first"].is_null()));
    println!("書き直した手順が、初めに集める{}個に入る {:.1}%", config.programs, rate(&|l| !l["rank"].is_null()));
    println!("探索 1問 {:.0}ミリ秒", lines.iter().filter_map(|l| l["ms"].as_f64()).sum::<f64>() / lines.len() as f64);
    let out: Vec<String> = lines.iter().map(Json::to_string).collect();
    std::fs::write(dump, out.join("\n") + "\n").map_err(|e| format!("{dump}: {e}"))
}
