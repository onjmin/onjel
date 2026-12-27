//! 小さな言語モデルと比べるための評価の版（M1）で、段2の設定のまま測る。版の作り方は `wtq_versions.py`。

use super::guide::{Guide, Limit, Scene};
use super::lang::{Val, columns, run as replay, show};
use super::learn::{Answered, Config, Task, Version, answer, learn};
use super::score::{Value, correct, values};
use super::trial::{Data, hits, ids, percent, rate};
use super::{Question, Table};
use crate::rng::Rng;
use rayon::prelude::*;
use serde_json::{Value as Json, json};
use std::path::Path;
use std::time::Instant;

const VERSIONS: [&str; 5] = ["dev", "base", "columns", "rows", "fewer"];

fn read(path: &Path) -> Result<Vec<(Question, Table)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines()
        .map(|line| {
            let q: Json = serde_json::from_str(line).map_err(|e| format!("{}: {e}", path.display()))?;
            let text = |key: &str| q[key].as_str().map(String::from).ok_or(format!("{key} がありません：{line}"));
            let list = |key: &str| -> Vec<String> {
                q[key].as_array().into_iter().flatten().filter_map(|v| v.as_str().map(String::from)).collect()
            };
            let at = text("table")?;
            let table = std::fs::read_to_string(&at).map_err(|e| format!("{at}: {e}"))?;
            let answer = values(list("answer").iter().zip(&list("canon")).map(|(r, c)| Value::read(r, c)));
            let question = Question { id: text("id")?, text: text("question")?, context: text("context")?, answer };
            Ok((question, Table::parse(&table).ok_or(format!("{at}: 表が空です"))?))
        })
        .collect()
}

/// 書き出す次点の数
const OTHERS: usize = 4;

/// 1問の答えと、選んだ手順、次点の候補。書き出した手順を実行し直して、同じ答えになることも確かめる。
///
/// - `program`：その答えになる手順のうち、最もありそうなもの。答えは、同じ答えになる手順の確からしさを足して選ぶ。
/// - `columns`・`answer_column`：使った列と、答えを取り出した列。[元の表で左から何番目（0から）, 名前]。
///   名前の「の2つ目」は、「3-1」のような列の2つ目の数。数えた結果などでは、答えを取り出した列は無し。
/// - `share`：見つかった候補の確からしさの合計に占める割合。
/// - `rank`：正解が候補の何番目にあったか（1から）。見つけた範囲に無ければ無し。採点と同じく、答えた後に正解と比べる。
fn detail(version: &Version, t: &Task, a: &Answered, config: &Config) -> Result<String, String> {
    let scene = Scene::new(&t.question.text, &[], t.table, &version.rarity);
    let limit = Limit { budget: config.budget, margin: config.margins.1 };
    let found = Guide::new(&version.model, &scene).search(limit, false).candidates(t.table);
    if found.first().map(|c| &c.shown).into_iter().flatten().ne(&a.shown) {
        return Err(format!("{}: 選んだ手順の答えが、測ったときの答えと違います", t.question.id));
    }
    let right = |shown: &[String]| correct(&t.question.answer, &values(shown.iter().map(|s| Value::text(s))));
    let name = |c: usize| json!([t.table.columns[c].source, t.table.columns[c].name.replace('\n', " ")]);
    let mut lines = Vec::new();
    for c in found.iter().take(1 + OTHERS) {
        let state = replay(&c.program, t.table, &scene.links).filter(|s| s.shown(t.table).as_ref() == Some(&c.shown));
        let state = state.ok_or(format!("{}: 手順を実行し直すと、答えが違います", t.question.id))?;
        let from = match state.result() {
            Some(Val::Cells { column, .. }) => name(*column as usize),
            _ => Json::Null,
        };
        lines.push(json!({
            "pred": c.shown,
            "correct": right(&c.shown),
            "program": show(&c.program, t.table, &scene.links),
            "columns": columns(&c.program, &scene.links).into_iter().map(name).collect::<Vec<_>>(),
            "answer_column": from,
            "share": (c.share * 1e4).round() / 1e4,
        }));
    }
    let mut line = if lines.is_empty() { json!({}) } else { lines.remove(0) };
    line["id"] = t.question.id.as_str().into();
    line["pred"] = json!(a.shown);
    line["correct"] = a.correct.into();
    line["others"] = lines.into();
    line["rank"] = found.iter().position(|c| right(&c.shown)).map(|i| i + 1).into();
    Ok(line.to_string())
}

/// 学習は `experiment dev` と同じ。答えるときの時間は、1つのスレッドだけで測る。
pub fn run(data: &Path, versions: &Path, config: &Config, dump: &str) -> Result<(), String> {
    let all = Data::load(data)?;
    let own = ids(data, "random-split-1-train.tsv")?;
    let mut train = all.tasks(|q| own.contains(&q.id));
    Rng::new(8).shuffle(&mut train);
    let start = Instant::now();
    let (version, _) = learn(&train, config, 1);
    println!("学習 {}問\t{:.1}秒（全スレッド）", train.len(), start.elapsed().as_secs_f64());

    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().map_err(|e| e.to_string())?;
    for name in VERSIONS {
        let start = Instant::now();
        let given = read(&versions.join(format!("{name}.jsonl")))?;
        let reading = start.elapsed().as_secs_f64();
        let tasks: Vec<Task> = given.iter().map(|(question, table)| Task { question, table }).collect();
        let start = Instant::now();
        let answers = one.install(|| answer(&version, &tasks, config));
        let each = 1000.0 / tasks.len().max(1) as f64;
        println!(
            "{name}\t{}問\t正答率 {}\t1問あたり 答える {:.2}ミリ秒、表を読む {:.2}ミリ秒（1スレッド）",
            tasks.len(),
            percent(rate(&tasks, &hits(&answers))),
            start.elapsed().as_secs_f64() * each,
            reading * each,
        );
        let lines: Vec<String> =
            tasks.par_iter().zip(&answers).map(|(t, a)| detail(&version, t, a, config)).collect::<Result<_, _>>()?;
        let path = format!("{dump}-{name}.jsonl");
        std::fs::write(&path, lines.join("\n") + "\n").map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}
