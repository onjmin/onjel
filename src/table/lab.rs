//! 段1：言語モデルも経験も使わずに、正解に着く手順がどれだけ見つかるかを測る。

use super::lang::{Act, run_fully, show};
use super::link::Links;
use super::score::correct;
use super::search::{Reach, search};
use super::{Question, Table, questions, table};
use crate::rng::Rng;
use crate::words::Rarity;
use rayon::prelude::*;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::path::Path;

const TASKS: usize = 300;
const BUDGETS: [u64; 5] = [1_000, 5_000, 20_000, 50_000, 100_000];
/// 手順の正しさを調べるために、中身を入れ替えた表を何枚作るか
const SHUFFLES: usize = 16;
/// 1問について書き出す手順の数
const PROGRAMS: usize = 1000;

/// 中身を入れ替えた表の作り方。列ごとに、どの行の値を並べるかを返す。
///
/// 半分は並べ替えるだけで、値の種類を保ったまま組合せを変える。残りの半分は重複を許して選び、
/// 行数も変える。並べ替えだけでは、数える手順の答えが変わらないため。
fn shuffles(rows: usize, columns: usize, seed: u64) -> Vec<Vec<Vec<usize>>> {
    let mut rng = Rng::new(seed);
    let mut one = |i: usize| -> Vec<Vec<usize>> {
        if i % 2 == 0 {
            let mut order: Vec<usize> = (0..rows).collect();
            let mut next = || {
                rng.shuffle(&mut order);
                order.clone()
            };
            return (0..columns).map(|_| next()).collect();
        }
        let n = rng.range(rows.div_ceil(2) as i64, rows as i64);
        (0..columns).map(|_| (0..n).map(|_| rng.below(rows)).collect()).collect()
    };
    (0..SHUFFLES).map(&mut one).collect()
}

/// 中身を入れ替えた表それぞれでの答え。動かなければ None。
type Outs = Vec<Option<Vec<String>>>;

struct Case {
    table: Table,
    links: Links,
    reach: Reach,
}

/// 1問の結果。探索の記録は大きいので、必要なものだけを取り出して捨てる。
struct Outcome {
    /// 最初に正解に着いたときの仕事量
    first: Option<u64>,
    /// 書き出す内容
    line: Option<String>,
}

fn solve(data: &Path, qs: &[&Question], rarity: &Rarity, budget: u64, dump: bool) -> Result<Vec<Outcome>, String> {
    qs.par_iter()
        .enumerate()
        .map(|(i, q)| {
            let c = case(data, q, rarity, budget)?;
            let first = c.reach.goals.first().map(|g| g.0);
            Ok(Outcome {
                first,
                line: dump
                    .then(|| record(q, &c.table, &c.links, first, &c.reach.programs(PROGRAMS), i as u64).to_string()),
            })
        })
        .collect()
}

fn case(data: &Path, q: &Question, rarity: &Rarity, budget: u64) -> Result<Case, String> {
    let table = table(data, &q.context)?;
    let links = Links::new(&q.text, &table, rarity);
    let reach = search(&table, &links, &q.answer, budget);
    Ok(Case { table, links, reach })
}

/// 見つけた手順と、中身を入れ替えた表での答え。手順の正しさを、後から調べるのに使う。
pub fn record(
    q: &Question,
    table: &Table,
    links: &Links,
    first: Option<u64>,
    found: &[(u32, Vec<Act>)],
    seed: u64,
) -> serde_json::Value {
    let orders = shuffles(table.rows, table.width(), seed);
    let tables: Vec<(Table, Links)> = orders
        .iter()
        .map(|o| {
            let t = table.rearranged(o);
            let l = links.rebind(&t);
            (t, l)
        })
        .collect();
    // どの表でも同じ答えを出す手順は、最も安いものにまとめて数だけ残す
    let mut groups: Vec<(u32, String, Outs, usize, usize)> = Vec::new();
    let mut at: HashMap<Outs, usize> = HashMap::new();
    for (cost, p) in found {
        let outs: Outs = tables.iter().map(|(t, l)| run_fully(p, t, l).and_then(|s| s.shown(t))).collect();
        let i = *at.entry(outs.clone()).or_insert(groups.len());
        if i == groups.len() {
            groups.push((*cost, show(p, table, links), outs, 0, p.len()));
        }
        groups[i].3 += 1;
    }
    let programs: Vec<_> = groups
        .into_iter()
        .map(|(cost, text, outs, n, steps)| json!({ "cost": cost as f64 / 256.0, "text": text, "outs": outs, "count": n, "steps": steps }))
        .collect();
    json!({
        "id": q.id, "question": q.text, "context": q.context,
        "first": first, "orders": orders, "programs": programs,
    })
}

fn report(name: &str, cases: &[Outcome], budget: u64) {
    let n = cases.len() as f64;
    println!("■ {name}（{}問）", cases.len());
    print!("  仕事量の上限");
    let budgets: Vec<u64> = BUDGETS.into_iter().filter(|b| *b < budget).chain([budget]).collect();
    budgets.iter().for_each(|b| print!("\t{b}"));
    print!("\n  正解に着いた割合");
    for b in budgets {
        let hit = cases.iter().filter(|c| c.first.is_some_and(|w| w <= b)).count();
        print!("\t{:.1}%", hit as f64 / n * 100.0);
    }
    println!();
}

pub fn reach(data: &Path, budget: u64, dump: Option<&str>) -> Result<(), String> {
    let all = questions(data, "training.tagged")?;
    let rarity = Rarity::new(all.iter().map(|q| q.text.as_str()));
    let (look, rest) = all.split_at(TASKS);
    let look: Vec<&Question> = look.iter().collect();
    // 測定用は、素子を作るときに中身を見た表を含まない問題から選ぶ
    let looked: HashSet<&str> = look.iter().map(|q| q.context.as_str()).collect();
    let mut rest: Vec<&Question> = rest.iter().filter(|q| !looked.contains(q.context.as_str())).collect();
    Rng::new(1).shuffle(&mut rest);
    let found = solve(data, &look, &rarity, budget, dump.is_some())?;
    report("素子を作るときに見た問題", &found, budget);
    if let Some(path) = dump {
        let lines: Vec<&str> = found.iter().filter_map(|o| o.line.as_deref()).collect();
        std::fs::write(path, lines.join("\n") + "\n").map_err(|e| format!("{path}: {e}"))?;
    }
    report("見ていない問題（測定）", &solve(data, &rest[..TASKS], &rarity, budget, false)?, budget);
    let wrong: Vec<Question> = rest[..TASKS].iter().filter_map(|q| misplaced(q, &all)).collect();
    let found = solve(data, &wrong.iter().collect::<Vec<_>>(), &rarity, budget, false)?;
    report("同じ問題で、同じ表への別の質問の正解を狙った場合（対照）", &found, budget);
    Ok(())
}

/// 正解を、同じ表への別の質問の正解と取り替えた問題。たまたま着く割合を測るのに使う。
pub fn misplaced(q: &Question, all: &[Question]) -> Option<Question> {
    let near = all.iter().filter(|o| o.context == q.context && !correct(&q.answer, &o.answer));
    let other = near.max_by_key(|o| o.id.bytes().rev().collect::<Vec<_>>())?;
    Some(Question { answer: other.answer.clone(), id: q.id.clone(), text: q.text.clone(), context: q.context.clone() })
}
