//! 段2と段3：経験から学んだ版を、経験していない表の質問で測る。

use super::lab::{misplaced, record};
use super::lang::Op;
use super::score::{self, correct};
use super::sheet::{Sheet, Task};
use super::{Question, Table, questions, table};
use crate::domain::Domain;
use crate::guide::{Guide, Limit};
use crate::learn::{Answered, Config, Version, answer, learn};
use crate::rng::Rng;
use crate::search::Tok;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

/// 学習用の質問と、その表。公式の試験用は読まない。
pub struct Data {
    pub questions: Vec<Question>,
    tables: HashMap<String, Table>,
}

impl Data {
    pub fn load(data: &Path) -> Result<Data, String> {
        let questions = questions(data, "training.tagged")?;
        let names: BTreeSet<&String> = questions.iter().map(|q| &q.context).collect();
        let names: Vec<&String> = names.into_iter().collect();
        let tables = names.par_iter().map(|c| Ok(((*c).clone(), table(data, c)?))).collect::<Result<_, String>>()?;
        Ok(Data { questions, tables })
    }

    /// 正解を、別の質問のものと入れ替える。学べるはずのない対照。
    fn scramble(&mut self) {
        let mut answers: Vec<_> = self.questions.iter().map(|q| q.answer.clone()).collect();
        Rng::new(9).shuffle(&mut answers);
        self.questions.iter_mut().zip(answers).for_each(|(q, a)| q.answer = a);
    }

    pub fn tasks(&self, keep: impl Fn(&Question) -> bool) -> Vec<Task<'_>> {
        let own = self.questions.iter().filter(|q| keep(q));
        own.map(|question| Task { question, table: &self.tables[&question.context] }).collect()
    }
}

/// 公式の分け方のファイルに載っている、質問の番号
pub fn ids(data: &Path, file: &str) -> Result<HashSet<String>, String> {
    let path = data.join("data").join(file);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(text.lines().skip(1).filter_map(|l| l.split('\t').next()).map(String::from).collect())
}

/// 正答率と、その誤差（標準誤差）。同じ表の質問は似るので、表をひとまとまりとして見積もる。
pub fn rate(tasks: &[Task], hits: &[f64]) -> (f64, f64) {
    let n = hits.len().max(1) as f64;
    let mean = hits.iter().sum::<f64>() / n;
    let mut by_table: BTreeMap<&str, f64> = BTreeMap::new();
    for (t, h) in tasks.iter().zip(hits) {
        *by_table.entry(&t.question.context).or_default() += h - mean;
    }
    (mean, by_table.values().map(|d| d * d).sum::<f64>().sqrt() / n)
}

pub fn hits(answers: &[Answered]) -> Vec<f64> {
    answers.iter().map(|a| f64::from(a.correct)).collect()
}

pub fn percent((mean, error): (f64, f64)) -> String {
    format!("{:.1}% ±{:.1}", mean * 100.0, error * 100.0)
}

fn work(answers: &[Answered]) -> f64 {
    answers.iter().map(|a| a.work as f64).sum::<f64>() / answers.len().max(1) as f64
}

/// 学んで、測って、1行で示す
fn round(name: &str, train: &[Task], test: &[Task], config: &Config) -> (Version, Vec<Answered>) {
    let start = Instant::now();
    let (version, log) = learn(train, config, 1);
    let learned = start.elapsed().as_secs_f64();
    let answers = answer(&version, test, config);
    let found: Vec<String> = log.iter().map(|p| format!("{:.0}%", p.found * 100.0)).collect();
    println!(
        "{name}\t正答率 {}\t仕事量 {:.0}\t部品 {}\t学習中に正解へ着いた割合 {}\t{learned:.0}秒＋{:.0}秒",
        percent(rate(test, &hits(&answers))),
        work(&answers),
        version.model.parts.len(),
        found.join("→"),
        start.elapsed().as_secs_f64() - learned,
    );
    (version, answers)
}

/// 学び方の調整用に取り置く表（2割）
fn tuning<'a>(tasks: &[Task<'a>]) -> HashSet<&'a str> {
    let names: BTreeSet<&str> = tasks.iter().map(|t| t.question.context.as_str()).collect();
    let mut names: Vec<&str> = names.into_iter().collect();
    Rng::new(7).shuffle(&mut names);
    names.truncate(names.len() / 5);
    names.into_iter().collect()
}

/// 学び方の調整に使う。公式の学習用1の中から、表ごと取り置いた2割で測る。
pub fn tune(data: &Path, setup: &Setup, dump: Option<&str>) -> Result<(), String> {
    let Setup { config, tasks: limit, scramble, .. } = setup;
    let mut all = Data::load(data)?;
    if *scramble {
        all.scramble();
    }
    let own = ids(data, "random-split-1-train.tsv")?;
    let tasks = all.tasks(|q| own.contains(&q.id));
    let held = tuning(&tasks);
    let (test, mut train): (Vec<Task>, Vec<Task>) =
        tasks.into_iter().partition(|t| held.contains(t.question.context.as_str()));
    Rng::new(8).shuffle(&mut train);
    train.truncate(*limit);
    println!("調整用：学ぶ {}問、測る {}問", train.len(), test.len());
    let (_, answers) = round("学んだ版", &train, &test, config);
    if let Some(path) = dump {
        save(path, &test, &answers)?;
    }
    Ok(())
}

fn values(a: &Answered) -> Vec<score::Value> {
    Sheet::read(&a.shown)
}

/// 答えを、公式の採点プログラムが読む形で書き出す
fn save(path: &str, tasks: &[Task], answers: &[Answered]) -> Result<(), String> {
    let line = |(t, a): (&Task, &Answered)| {
        let own = values(a);
        let own = own.iter().map(|v| v.norm().to_string());
        std::iter::once(t.question.id.clone()).chain(own).collect::<Vec<_>>().join("\t")
    };
    let lines: Vec<String> = tasks.iter().zip(answers).map(line).collect();
    std::fs::write(path, lines.join("\n") + "\n").map_err(|e| format!("{path}: {e}"))
}

/// 答えが、同じ表への別の質問の正解とも一致する割合。質問を読まずに当たる割合の目安になる。
fn chance(all: &Data, tasks: &[Task], answers: &[Answered]) -> (f64, f64) {
    let other = |t: &Task| misplaced(t.question, &all.questions);
    let pairs: Vec<(Task, f64)> = tasks
        .par_iter()
        .zip(answers)
        .filter_map(|(t, a)| Some((*t, f64::from(correct(&other(t)?.answer, &values(a))))))
        .collect();
    let (tasks, hits): (Vec<Task>, Vec<f64>) = pairs.into_iter().unzip();
    rate(&tasks, &hits)
}

/// 段2：公式の学習用1で学び、公式の開発用1で測る。
pub fn dev(data: &Path, config: &Config, dump: Option<&str>) -> Result<(), String> {
    let all = Data::load(data)?;
    let own = ids(data, "random-split-1-train.tsv")?;
    let held = ids(data, "random-split-1-dev.tsv")?;
    let mut train = all.tasks(|q| own.contains(&q.id));
    Rng::new(8).shuffle(&mut train);
    let test = all.tasks(|q| held.contains(&q.id));
    println!("段2：学ぶ {}問、測る {}問（公式の分け方1）", train.len(), test.len());
    let blank = answer(&Version::blank::<Op>(), &test, config);
    println!("経験なし\t正答率 {}\t仕事量 {:.0}", percent(rate(&test, &hits(&blank))), work(&blank));
    let (version, answers) = round("学んだ版", &train, &test, config);
    let names = |p: &Vec<Tok>| p.iter().map(|t| Op::ALL[*t as usize].name()).collect::<Vec<_>>().join(" ");
    let parts: Vec<String> = version.model.parts.iter().map(names).collect();
    println!("　部品：{}", parts.join("／"));
    println!(
        "　うち、同じ表への別の質問の正解と一致した割合（偶然の目安）\t{}",
        percent(chance(&all, &test, &answers))
    );
    // 素子を作るときに見た表は、甘い数字になりうるので除いた値も示す
    let looked = ids(data, "training-before300.tsv")?;
    let looked: HashSet<&str> =
        all.questions.iter().filter(|q| looked.contains(&q.id)).map(|q| q.context.as_str()).collect();
    let fresh = |i: &usize| !looked.contains(test[*i].question.context.as_str());
    let keep: Vec<usize> = (0..test.len()).filter(fresh).collect();
    let part: Vec<Task> = keep.iter().map(|i| test[*i]).collect();
    let part_hits: Vec<f64> = keep.iter().map(|i| f64::from(answers[*i].correct)).collect();
    println!("　うち、素子を作るときに見ていない表の{}問\t正答率 {}", part.len(), percent(rate(&part, &part_hits)));

    // 手順の正しさは、人が手順を付けた300問で調べる。その表の質問をすべて除いて学び直す。
    if let Some(path) = dump {
        let train = all.tasks(|q| !looked.contains(q.context.as_str()));
        let first = ids(data, "training-before300.tsv")?;
        let test = all.tasks(|q| first.contains(&q.id));
        let (version, _) = round("手順を調べる版", &train, &test, config);
        let lines = records(&version, &test, config, config.margins.0);
        std::fs::write(path, lines.join("\n") + "\n").map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}

/// 正解に着いた手順を、ありそうな順に書き出す（wtq_gold.py で正しさを調べる）
/// `margin` は、最初の正解より何ビット高い費用まで探すか。
fn records(version: &Version, tasks: &[Task], config: &Config, margin: f64) -> Vec<String> {
    let limit = Limit { budget: config.budget, margin };
    tasks
        .par_iter()
        .enumerate()
        .map(|(i, t)| {
            let scene = version.scene(t);
            let trace = Guide::new(&version.model, &scene).search(limit, true);
            let first = trace.hits.first().map(|h| h.0);
            let links = &scene.domain.links;
            let mut line = record(t.question, t.table, links, first, &trace.programs(1000), i as u64);
            // 正解を見ずに選んだ手順も添える
            let blind = version.blind(t);
            let trace = Guide::new(&version.model, &blind).search(Limit { margin: config.margins.1, ..limit }, false);
            let chosen = trace.chosen(&blind.domain).map(|p| (0, p));
            let values = trace.best(&blind.domain).unwrap_or_default();
            line["correct"] = correct(&t.question.answer, &values).into();
            let links = &blind.domain.links;
            line["chosen"] = record(t.question, t.table, links, None, chosen.as_slice(), i as u64)["programs"].take();
            line.to_string()
        })
        .collect()
}

/// 段3で経験させる質問の数
const SIZES: [usize; 5] = [400, 800, 1600, 3200, 6000];

/// 段3：未経験の分野で測る。結果は1問ごとに書き出し、集計は wtq_stage3.py で行う。
///
/// - `across`：試験の分野を除いた4分野で学ぶ。部品ありと、出やすさの統計だけの2通り。
/// - `within`：同じ問題数で、試験の分野も含めて学ぶ（問題の半分まで）。試験の表は見せない。
pub fn topics(data: &Path, topics: &str, config: &Config, seed: u64, dump: &str) -> Result<(), String> {
    let all = Data::load(data)?;
    let text = std::fs::read_to_string(topics).map_err(|e| format!("{topics}: {e}"))?;
    let topic: HashMap<&str, &str> = text.lines().filter_map(|l| l.split_once('\t')).collect();
    let names: BTreeSet<&str> = topic.values().copied().collect();
    let of = |q: &Question| topic.get(q.context.as_str()).copied().unwrap_or_default();

    // 試験には、素子を作るときに見た表と、学び方の調整に使った表を入れない
    let first = ids(data, "training-before300.tsv")?;
    let own = ids(data, "random-split-1-train.tsv")?;
    let mut seen: HashSet<&str> =
        all.questions.iter().filter(|q| first.contains(&q.id)).map(|q| q.context.as_str()).collect();
    seen.extend(tuning(&all.tasks(|q| own.contains(&q.id))));

    let save = |name: &str, lines: &[String]| {
        let path = format!("{dump}-{seed}-{name}.jsonl");
        std::fs::write(&path, lines.join("\n") + "\n").map_err(|e| format!("{path}: {e}"))
    };
    let (mut lines, mut gold): (Vec<String>, BTreeMap<String, Vec<String>>) = Default::default();
    for name in names {
        let mut tables: Vec<&str> = topic.iter().filter(|t| *t.1 == name).map(|t| *t.0).collect();
        tables.sort_unstable();
        Rng::new(11).shuffle(&mut tables);
        let quota = (tables.len() * 3).div_ceil(10);
        let held: HashSet<&str> = tables.into_iter().filter(|t| !seen.contains(t)).take(quota).collect();
        let test = all.tasks(|q| held.contains(q.context.as_str()));
        let known = all.tasks(|q| of(q) == name && first.contains(&q.id));
        let mut others = all.tasks(|q| of(q) != name);
        let mut same = all.tasks(|q| of(q) == name && !held.contains(q.context.as_str()));
        Rng::new(seed).shuffle(&mut others);
        Rng::new(seed + 100).shuffle(&mut same);
        let most = SIZES[SIZES.len() - 1];
        same.truncate(most / 2);
        let mut note = |kind: &str, parts: bool, size: usize, version: &Version| {
            for (t, a) in test.iter().zip(answer(version, &test, config)) {
                let line = serde_json::json!({
                    "topic": name, "kind": kind, "parts": parts, "size": size, "seed": seed,
                    "id": t.question.id, "table": t.question.context, "correct": a.correct, "work": a.work,
                });
                lines.push(line.to_string());
            }
        };
        note("across", true, 0, &Version::blank::<Op>());
        for parts in [true, false] {
            let config = Config { parts, ..config.clone() };
            for size in SIZES {
                let version = learn(&others[..size.min(others.len())], &config, seed).0;
                note("across", parts, size, &version);
                let key = format!("gold-{}-{size}", if parts { "parts" } else { "plain" });
                gold.entry(key).or_default().extend(records(&version, &known, &config, 1e6));
            }
        }
        let mut mixed: Vec<Task> = same.clone();
        mixed.extend(&others[..most - same.len()]);
        Rng::new(seed + 200).shuffle(&mut mixed);
        note("within", true, most, &learn(&mixed, config, seed).0);
        println!(
            "{name}：測る {}問（表{}枚）、ほかの分野 {}問、同じ分野 {}問",
            test.len(),
            held.len(),
            others.len(),
            same.len()
        );
    }
    save("answers", &lines)?;
    gold.iter().try_for_each(|(k, v)| save(k, v))
}

/// 「名前=値,…」で学び方を変える
pub struct Setup {
    pub config: Config,
    /// 学ぶ問題の数の上限
    pub tasks: usize,
    pub scramble: bool,
    pub seed: u64,
    /// holdout で、試運転の質問だけを測るか
    pub pilot: bool,
    /// holdout で、この分割だけを測る
    pub fold: Option<usize>,
    /// 学ぶ問題の数の下限
    pub least: usize,
}

pub fn configure(text: &str) -> Result<Setup, String> {
    let (mut c, mut tasks, mut scramble, mut seed, mut pilot) = (Config::default(), usize::MAX, false, 1, false);
    let (mut fold, mut least) = (None, 0);
    for pair in text.split(',').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').ok_or("--set は「名前=値,…」の形にしてください")?;
        let bad = |_| format!("{k} の値が読めません");
        let n: f64 = v.parse().map_err(bad)?;
        match k {
            "parts" => c.parts = n != 0.0,
            "budget" => c.budget = n as u64,
            "rounds" => c.rounds = n as usize,
            "epochs" => c.epochs = n as usize,
            "rate" => c.rate = n as f32,
            "decay" => c.decay = n as f32,
            "programs" => c.programs = n as usize,
            "learn_margin" => c.margins.0 = n,
            "margin" => c.margins.1 = n,
            "words" => c.learner.max_words = n as usize,
            "len" => c.learner.max_len = n as usize,
            "gain" => c.learner.min_gain = n,
            "tasks" => tasks = n as usize,
            "seed" => seed = n as u64,
            "pilot" => pilot = n != 0.0,
            "fold" => fold = Some(n as usize),
            "least" => least = n as usize,
            "scramble" => scramble = n != 0.0,
            _ => return Err(format!("{k} という設定はありません")),
        }
    }
    Ok(Setup { config: c, tasks, scramble, seed, pilot, fold, least })
}
