//! 段3の問い1と問い2：一度も見せていない操作の組合せを、組み替えて解けるかを測る。
//!
//! 同じ問題数で学んだ、次の版を比べる。設計は research/11 の 11.5。
//!
//! - A：取り置いた組合せの質問を除いて学ぶ
//! - Ax：さらに、見つけた手順のうち、その組合せを含むものも学習から外す（試すときは選べる）
//! - B：取り置かずに学ぶ
//!
//! 手順の正しさは、書き出したものを SQL と突き合わせて、onjel の外で判定する。

use super::guide::{Guide, Limit, Model, Scene, segment};
use super::lab::record;
use super::lang::{Act, Op};
use super::learn::{Config, Task, Version, answer, learn};
use super::score::correct;
use super::trial::{Data, Setup};
use crate::rng::Rng;
use rayon::prelude::*;
use serde_json::json;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::Path;

/// 学ぶ問題の数
const SIZES: [usize; 2] = [1600, 7500];

/// 行の選び方と使い方。`wtq_combos.py` の分け方に合わせる。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pick {
    All,
    Compare,
    Other,
}

/// 手順の中で、どう選んだ行を、どう使ったか
fn pairs(prog: &[Act]) -> Vec<(Pick, Op)> {
    use Op::*;
    // スタックの各段について、その行を選んだ操作の集まり。数だけの段は空。
    let mut stack: Vec<Vec<Pick>> = Vec::new();
    let mut out = Vec::new();
    for act in prog {
        match act.op {
            All => stack.push(vec![Pick::All]),
            Of => stack.push(vec![Pick::Other]),
            Lit => stack.push(vec![]),
            In | Above | Below | AtLeast | AtMost => {
                stack.pop();
                let mut rows = stack.pop().unwrap_or_default();
                rows.retain(|p| *p != Pick::All);
                rows.push(if act.op == In { Pick::Other } else { Pick::Compare });
                stack.push(rows);
            }
            And | Or | Minus => {
                let b = stack.pop().unwrap_or_default();
                let mut a = stack.pop().unwrap_or_default();
                a.extend(b);
                a.retain(|p| *p != Pick::All);
                a.push(Pick::Other);
                stack.push(a);
            }
            Diff | Plus => {
                stack.pop();
                stack.pop();
                stack.push(vec![]);
            }
            First | Last | Most | Least | Next | Prev | After | Before | Same => {
                let rows = stack.pop().unwrap_or_default();
                out.extend(rows.iter().map(|p| (*p, act.op)));
                stack.push(match act.op {
                    // 「全行 最大の行 先頭」は、元が全行だけなので、絞った行とはみなさない
                    First | Last | Most | Least if rows == [Pick::All] => rows,
                    // 「〜より前は何人か」は、大小でも以前の行でも解ける
                    After | Before => vec![Pick::Compare],
                    _ => vec![Pick::Other],
                });
            }
            Count | Sum | Mean | Max | Min | Common | Rare => {
                out.extend(stack.pop().unwrap_or_default().into_iter().map(|p| (p, act.op)));
                stack.push(vec![]);
            }
            Get | Uniq | AsNumber | AsYear => {}
        }
    }
    out
}

/// 「大小 × 数える」を含む手順
fn compare_count(prog: &[Act]) -> bool {
    pairs(prog).iter().any(|(p, u)| *p == Pick::Compare && *u == Op::Count)
}

/// 「絞った行 × 端」を含む手順
fn picked_edge(prog: &[Act]) -> bool {
    use Op::*;
    pairs(prog).iter().any(|(p, u)| *p != Pick::All && matches!(u, First | Last | Most | Least | Max | Min))
}

fn held(combo: &str) -> Result<fn(&[Act]) -> bool, String> {
    match combo {
        "大小×数える" => Ok(compare_count),
        "絞った行×端" => Ok(picked_edge),
        _ => Err(format!("{combo} という組合せはありません")),
    }
}

/// 取り置きの一覧。1行に、質問の番号・組合せ・役割・表の5分割の番号。1問が複数の行を持つことがある。
struct Split {
    /// 表の分割の番号（質問ごと）
    fold: HashMap<String, usize>,
    /// 組合せがわからず、どの版の学習にも使わない質問
    unknown: HashSet<String>,
    /// (組合せ, 役割) ごとの質問
    role: BTreeMap<(String, String), HashSet<String>>,
}

fn split(path: &str) -> Result<Split, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut s = Split { fold: HashMap::new(), unknown: HashSet::new(), role: BTreeMap::new() };
    for line in text.lines() {
        let [id, combo, role, fold] = line.split('\t').collect::<Vec<_>>()[..] else {
            return Err(format!("{path}: 読めない行があります：{line}"));
        };
        s.fold.insert(id.into(), fold.parse().map_err(|_| format!("{path}: 分割の番号が読めません：{line}"))?);
        if combo == "不明" {
            s.unknown.insert(id.into());
        } else if role != "学ぶ" {
            s.role.entry((combo.into(), role.into())).or_default().insert(id.into());
        }
    }
    Ok(s)
}

/// 質問ごとに決まった入れ替え方をするための種
pub fn number(id: &str) -> u64 {
    id.bytes().filter(u8::is_ascii_digit).fold(0, |n, b| n * 10 + u64::from(b - b'0'))
}

struct Files {
    chosen: std::fs::File,
    reach: std::fs::File,
    parts: std::fs::File,
}

fn put(file: &mut std::fs::File, lines: &[String]) -> Result<(), String> {
    lines.iter().try_for_each(|l| writeln!(file, "{l}")).map_err(|e| e.to_string())
}

/// 正解を見ずに選んだ手順。中身を入れ替えた表での答えを添える。
fn chosen(v: &Version, tasks: &[Task], config: &Config, tag: &serde_json::Value) -> (Vec<String>, f64) {
    let limit = Limit { budget: config.budget, margin: config.margins.1 };
    let out: Vec<(String, bool)> = tasks
        .par_iter()
        .map(|t| {
            let q = t.question;
            let scene = Scene::new(&q.text, &[], t.table, &v.rarity);
            let trace = Guide::new(&v.model, &scene).search(limit, false);
            let right = correct(&q.answer, &trace.best(t.table).unwrap_or_default());
            let prog = trace.chosen(t.table);
            let used = prog.as_ref().is_some_and(|p| segment(p, &v.model.parts).iter().any(|s| s.1 > 1));
            let found: Vec<(u32, Vec<Act>)> = prog.into_iter().map(|p| (0, p)).collect();
            let mut line = record(q, t.table, &scene.links, None, &found, number(&q.id));
            let programs = line["programs"].take();
            let mut line = tag.clone();
            line["id"] = q.id.clone().into();
            line["correct"] = right.into();
            line["used_part"] = used.into();
            line["chosen"] = programs;
            (line.to_string(), right)
        })
        .collect();
    let rate = out.iter().filter(|o| o.1).count() as f64 / out.len().max(1) as f64;
    (out.into_iter().map(|o| o.0).collect(), rate)
}

/// 正解に着いた手順の一覧。上限の計算量で、正しい手順に届いたかを調べるのに使う。
fn reached(v: &Version, tasks: &[Task], config: &Config, tag: &serde_json::Value) -> Vec<String> {
    let limit = Limit { budget: config.budget, margin: 1e6 };
    tasks
        .par_iter()
        .map(|t| {
            let scene = v.scene(t);
            let trace = Guide::new(&v.model, &scene).search(limit, true);
            let mut r = record(t.question, t.table, &scene.links, None, &trace.programs(1000), number(&t.question.id));
            let mut line = tag.clone();
            line["id"] = t.question.id.clone().into();
            line["programs"] = r["programs"].take();
            line.to_string()
        })
        .collect()
}

fn names(m: &Model) -> Vec<String> {
    let name = |p: &Vec<_>| p.iter().map(|t| Op::ALL[*t as usize].name()).collect::<Vec<_>>().join(" ");
    m.parts.iter().map(name).collect()
}

/// 1つの種について、2つの組合せ・5分割・A と B・部品の有無・2つの問題数を測る。
pub fn run(data: &Path, path: &str, setup: &Setup, dump: &str) -> Result<(), String> {
    let all = Data::load(data)?;
    let split = split(path)?;
    let role = if setup.pilot { "試運転" } else { "試す" };
    let open = |name: &str| {
        let fold = setup.fold.map_or(String::new(), |f| format!("-f{f}"));
        let path = format!("{dump}-{}{fold}-{name}.jsonl", setup.seed);
        std::fs::File::create(&path).map_err(|e| format!("{path}: {e}"))
    };
    let mut files = Files { chosen: open("chosen")?, reach: open("reach")?, parts: open("parts")? };
    let combos: Vec<&String> = split.role.keys().filter(|k| k.1 == role).map(|k| &k.0).collect();
    let folds = split.fold.values().max().ok_or("学ぶ質問がありません")? + 1;

    // 入れ替え方は質問だけで決まるので、1度だけ書き出す
    let every: Vec<String> = all
        .tasks(|q| combos.iter().any(|c| split.role[&((*c).clone(), role.into())].contains(&q.id)))
        .iter()
        .map(|t| {
            let none = super::link::Links::new("", t.table, &super::link::Rarity::new([]));
            let r = record(t.question, t.table, &none, None, &[], number(&t.question.id));
            json!({ "id": r["id"], "context": r["context"], "orders": r["orders"] }).to_string()
        })
        .collect();
    put(&mut open("orders")?, &every)?;

    let mut table: HashMap<&str, usize> = HashMap::new();
    for q in &all.questions {
        let fold = *split.fold.get(&q.id).ok_or(format!("{path}: {} がありません", q.id))?;
        if *table.entry(&q.context).or_insert(fold) != fold {
            return Err(format!("{path}: 同じ表が別の分割に入っています（{}）", q.context));
        }
    }
    // 取り置きと関係のない問題。学び方が変わっていないかを見るため、試運転のときだけ測る。
    let main: HashSet<&str> = {
        let own = split.role.iter().filter(|r| r.0.1 == "試す").flat_map(|r| r.1);
        let own: HashSet<&String> = own.collect();
        all.questions.iter().filter(|q| own.contains(&q.id)).map(|q| q.context.as_str()).collect()
    };
    let held_out: HashSet<&String> = split.role.values().flatten().chain(&split.unknown).collect();
    for combo in combos {
        let gone = &split.role[&(combo.clone(), "除く".into())];
        let tested = &split.role[&(combo.clone(), role.into())];
        let held = held(combo)?;
        for fold in (0..folds).filter(|f| setup.fold.is_none_or(|own| own == *f)) {
            let here = |q: &super::Question| table.get(q.context.as_str()) == Some(&fold);
            let test = all.tasks(|q| tested.contains(&q.id) && here(q));
            let plain = |q: &super::Question| !held_out.contains(&q.id) && !main.contains(q.context.as_str());
            let plain = all.tasks(|q| setup.pilot && here(q) && plain(q));
            // A は B と同じ並びから、取り置いた質問だけを飛ばして取る
            let mut pool = all.tasks(|q| !split.unknown.contains(&q.id) && !here(q));
            Rng::new(setup.seed).shuffle(&mut pool);
            let clean: Vec<Task> = pool.iter().filter(|t| !gone.contains(&t.question.id)).copied().collect();
            let tag = |arm: &str, parts: bool, size: usize| json!({ "combo": combo, "arm": arm, "parts": parts, "size": size, "seed": setup.seed, "fold": fold });
            put(&mut files.chosen, &chosen(&Version::blank(), &test, &setup.config, &tag("blank", false, 0)).0)?;
            for (arm, from) in [("A", &clean), ("Ax", &clean), ("B", &pool)] {
                for size in SIZES {
                    if size > setup.tasks || size < setup.least {
                        continue;
                    }
                    if from.len() < size {
                        return Err(format!("学ぶ質問が{size}問に足りません（{}問）", from.len()));
                    }
                    for parts in [true, false] {
                        let forbid = arm == "Ax";
                        let config = Config { parts, watch: Some(held), forbid, ..setup.config.clone() };
                        let (v, log) = learn(&from[..size], &config, setup.seed);
                        let tag = tag(arm, parts, size);
                        let (lines, rate) = chosen(&v, &test, &config, &tag);
                        put(&mut files.chosen, &lines)?;
                        if arm != "B" && setup.seed == 1 {
                            put(&mut files.reach, &reached(&v, &test, &config, &tag))?;
                        }
                        let leak: Vec<f64> = log.iter().map(|p| (p.leak * 1e4).round() / 1e4).collect();
                        let bad = v.model.parts.iter().filter(|p| {
                            let acts: Vec<Act> = p.iter().map(|t| Act { op: Op::ALL[*t as usize], hole: 0 }).collect();
                            held(&acts)
                        });
                        let mut line = tag.clone();
                        let other: Vec<_> = plain.iter().zip(answer(&v, &plain, &config)).collect();
                        let right = other.iter().filter(|o| o.1.correct).count();
                        line["plain"] = json!([right, other.len()]);
                        line["leak"] = json!(leak);
                        line["held_parts"] = bad.count().into();
                        line["names"] = json!(names(&v.model));
                        put(&mut files.parts, &[line.to_string()])?;
                        println!(
                            "{combo}\t分割{fold}\t{arm}\t{size}問\t{}\t正答率 {:.1}%（{}問）\t関係のない問題 {right}/{}\t漏れ {:.1}%→{:.1}%",
                            if parts { "部品あり" } else { "統計だけ" },
                            rate * 100.0,
                            test.len(),
                            other.len(),
                            leak[0] * 100.0,
                            leak[leak.len() - 1] * 100.0,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 取り置いた組合せを見分ける() {
        use Op::*;
        let p = |ops: &[Op]| ops.iter().map(|op| Act { op: *op, hole: 0 }).collect::<Vec<_>>();
        assert!(compare_count(&p(&[All, Lit, Above, Count])));
        assert!(compare_count(&p(&[All, Lit, Above, Of, And, Get, Uniq, Count])));
        assert!(!compare_count(&p(&[All, Lit, Above, Get])));
        assert!(!compare_count(&p(&[Of, Count])));
        assert!(!compare_count(&p(&[All, Lit, Above, First, Count])));
        assert!(compare_count(&p(&[Of, After, Count])));
        assert!(picked_edge(&p(&[Of, Most, Get])));
        assert!(picked_edge(&p(&[Of, Of, Or, Get, Max])));
        assert!(!picked_edge(&p(&[All, Most, Get])));
        assert!(!picked_edge(&p(&[All, Most, First, Get])));
        assert!(picked_edge(&p(&[All, Most, Next, First, Get])));
        assert!(!picked_edge(&p(&[All, Get, Max, Of, Get, Diff])));
    }
}
