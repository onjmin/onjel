//! 学ぶ問題と測る問題を一覧で指定して、学ばせて測る。表の [`crate::table::versions::train`] と同じやり方。

use super::Base;
use super::lang::{Op, show};
use super::score::Answer;
use super::view::{Question, Task};
use crate::guide::{Guide, Limit};
use crate::learn::{Answered, Config, Version, answer, learn};
use rayon::prelude::*;
use serde_json::{Value as Json, json};
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

/// 問題の一覧（`m4_split.py` が作る）。質問と正解だけを読む。
pub fn read(path: &Path) -> Result<Vec<Question>, String> {
    let fail = |e: String| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| fail(e.to_string()))?;
    text.lines()
        .map(|line| {
            let q: Json = serde_json::from_str(line).map_err(|e| fail(e.to_string()))?;
            let text = |key: &str| q[key].as_str().map(String::from).ok_or(fail(format!("{key} がありません：{line}")));
            Ok(Question { id: text("id")?, text: text("question")?, answer: Some(Answer::read(&text("answer")?)) })
        })
        .collect()
}

/// 1問の答えと、選んだ手順
fn detail(version: &Version, t: &Task, a: &Answered, config: &Config) -> String {
    let scene = version.blind(t);
    let limit = Limit { budget: config.budget, margin: config.margins.1 };
    let found = Guide::new(&version.model, &scene).search(limit, false).candidates(&scene.domain);
    let chosen = found.iter().find(|c| c.shown == a.shown);
    json!({
        "id": t.question.id, "pred": a.shown.first(), "correct": a.correct, "work": a.work,
        "program": chosen.map(|c| show(&c.program, t.base, &scene.domain.links)),
        "share": chosen.map(|c| (c.share * 1e4).round() / 1e4),
    })
    .to_string()
}

/// 学ぶ問題と測る問題を読む。同じ問題があれば、読まない。
fn pair(learned: &Path, list: &Path) -> Result<(Vec<Question>, Vec<Question>), String> {
    let (given, asked) = (read(learned)?, read(list)?);
    let known: HashSet<&str> = given.iter().map(|q| q.id.as_str()).collect();
    if let Some(q) = asked.iter().find(|q| known.contains(q.id.as_str())) {
        return Err(format!("測る問題と学ぶ問題に、同じ問題があります（{}）", q.id));
    }
    Ok((given, asked))
}

fn tasks<'a>(all: &'a [Question], base: &'a Base) -> Vec<Task<'a>> {
    all.iter().map(|question| Task { question, base }).collect()
}

/// 比べる相手の網（[`crate::rival`]）に、同じ問題を同じ素子で探させる
pub fn rival(base: &Base, learned: &Path, list: &Path, config: &Config) -> Result<(), String> {
    let (given, asked) = pair(learned, list)?;
    let names: Vec<String> = given.iter().chain(&asked).map(|q| q.id.clone()).collect();
    let ops: Vec<&str> = Op::ALL.iter().map(|o| o.name()).collect();
    crate::rival::serve(&tasks(&given, base), &tasks(&asked, base), &names, &ops, config)
}

/// 学ぶ順は一覧の順。`dump`.jsonl と `dump`.summary.json を書き出す。
pub fn train(base: &Base, learned: &Path, list: &Path, config: &Config, seed: u64, dump: &str) -> Result<(), String> {
    let (given, asked) = pair(learned, list)?;
    let (given, asked) = (tasks(&given, base), tasks(&asked, base));
    let start = Instant::now();
    let (version, log) = learn(&given, config, seed);
    let learning = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let answers = answer(&version, &asked, config);
    let solving = start.elapsed().as_secs_f64();
    let right = answers.iter().filter(|a| a.correct).count() as f64 / answers.len().max(1) as f64;
    let found: Vec<f64> = log.iter().map(|p| (p.found * 1e3).round() / 1e3).collect();
    println!(
        "学ぶ {}問 {learning:.0}秒\t測る {}問 {solving:.0}秒\t正答率 {:.1}%\t学ぶときに正解へ着いた割合 {found:?}\t部品 {}",
        given.len(),
        asked.len(),
        100.0 * right,
        version.model.parts.len(),
    );
    let lines: Vec<String> = asked.par_iter().zip(&answers).map(|(t, a)| detail(&version, t, a, config)).collect();
    let write = |path: String, text: String| std::fs::write(&path, text).map_err(|e| format!("{path}: {e}"));
    write(format!("{dump}.jsonl"), lines.join("\n") + "\n")?;
    let summary = json!({
        "learned": given.len(), "seed": seed, "learn_seconds": learning, "answer_seconds": solving,
        "threads": rayon::current_num_threads(), "parts": version.model.parts.len(), "found": found,
        "work": log.iter().map(|p| p.work).collect::<Vec<_>>(), "config": format!("{config:?}"),
    });
    write(format!("{dump}.summary.json"), summary.to_string() + "\n")
}
