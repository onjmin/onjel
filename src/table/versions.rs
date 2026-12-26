//! 小さな言語モデルと比べるための評価の版（M1）で、段2の設定のまま測る。版の作り方は `wtq_versions.py`。

use super::learn::{Config, Task, answer, learn};
use super::score::{Value, values};
use super::trial::{Data, hits, ids, percent, rate};
use super::{Question, Table};
use crate::rng::Rng;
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
        let lines: Vec<String> = tasks
            .iter()
            .zip(&answers)
            .map(|(t, a)| json!({ "id": t.question.id, "pred": a.shown, "correct": a.correct }).to_string())
            .collect();
        let path = format!("{dump}-{name}.jsonl");
        std::fs::write(&path, lines.join("\n") + "\n").map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}
