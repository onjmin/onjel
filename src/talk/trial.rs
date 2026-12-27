//! 返事選びの実験。学ぶ対話の先頭から決まった数だけを経験し、問題に答えて、正解の割合を出す。
//!
//! 学ぶ対話と問題は、research/prototypes/talk_split.py が作る。

use super::clue::{Memory, Said, Scene};
use super::learn::{Config, GREETING, learn, wrong};
use super::{Question, Talk};
use crate::rng::Rng;
use rayon::prelude::*;
use serde::de::DeserializeOwned;
use serde_json::json;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn read<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>, String> {
    let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| fail(&e))?;
    text.lines().map(|l| serde_json::from_str(l).map_err(|e| fail(&e))).collect()
}

/// 学び方と、経験する対話の数、種
pub fn configure(text: &str) -> Result<(Config, usize, u64), String> {
    let (mut c, mut talks, mut seed) = (Config::default(), usize::MAX, 1);
    for pair in text.split(',').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').ok_or("--set は「名前=値,…」の形にしてください")?;
        let n: f64 = v.parse().map_err(|_| format!("{k} の値が読めません"))?;
        match k {
            "talks" => talks = n as usize,
            "seed" => seed = n as u64,
            "echo" => c.using.echo = n != 0.0,
            "shape" => c.using.shape = n != 0.0,
            "pairs" => c.using.pairs = n as u8,
            "topic" => c.using.topic = n != 0.0,
            "recall" => c.using.recall = n as usize,
            "epochs" => c.epochs = n as usize,
            "rate" => c.rate = n as f32,
            "decay" => c.decay = n as f32,
            "doubt" => c.doubt = n as f32,
            "others" => c.others = n as usize,
            "later" => c.later = n as usize,
            "slots" => c.slots = n as u32,
            "first" => c.first = n as f32,
            "batch" => c.batch = n as usize,
            "wide" => c.net.wide = n as usize,
            "long" => c.net.long = n as u8,
            "least" => c.net.least = n as u32,
            "net-epochs" => c.net.epochs = n as usize,
            "net-batch" => c.net.batch = n as usize,
            "pace" => c.net.pace = n as f32,
            "drop" => c.net.drop = n as f32,
            "mates" => c.net.mates = n as f32,
            "trust" => c.net.trust = n as f32,
            _ => return Err(format!("{k} という設定はありません")),
        }
    }
    Ok((c, talks, seed))
}

pub fn run(learned: &Path, questions: &Path, set: &str, dump: Option<&str>) -> Result<(), String> {
    let (config, most, seed) = configure(set)?;
    let mut talks: Vec<Talk> = read(learned)?;
    talks.truncate(most);
    let questions: Vec<Question> = read(questions)?;
    let start = Instant::now();
    let version = learn(&talks, &config, seed);
    let learning = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let picks: Vec<(usize, Vec<f32>)> = questions.par_iter().map(|q| version.choose(q)).collect();
    let answering = start.elapsed().as_secs_f64();
    let right = |kind: &str| {
        let own: Vec<bool> =
            questions.iter().zip(&picks).filter(|(q, _)| q.kind == kind).map(|(q, p)| p.0 == q.answer).collect();
        100.0 * own.iter().filter(|r| **r).count() as f64 / own.len().max(1) as f64
    };
    let (other, same) = (right("other"), right("same"));
    println!(
        "{}対話 網{}\t別の対話 {other:.1}%\t同じ対話 {same:.1}%\t平均 {:.1}%\t学習 {learning:.1}秒\t回答 {:.2}ミリ秒/問（{}スレッド）\t{set}",
        talks.len(),
        version.net.as_ref().map_or(0, |n| n.size()),
        (other + same) / 2.0,
        answering * 1000.0 / questions.len().max(1) as f64,
        rayon::current_num_threads(),
    );
    if let Some(dump) = dump {
        let line = |(q, p): (&Question, &(usize, Vec<f32>))| {
            json!({ "id": q.id, "kind": q.kind, "answer": q.answer, "pick": p.0, "scores": p.1 }).to_string() + "\n"
        };
        let text: String = questions.iter().zip(&picks).map(line).collect();
        std::fs::write(dump, text).map_err(|e| format!("{dump}: {e}"))?;
    }
    Ok(())
}

/// 網が一度に読む対話の数。混ぜる返事をこの中から選ぶと、網は発言を1回ずつ読めば済む。
const TOGETHER: usize = 16;

/// 比べる相手の網に、onjel と同じ手がかりを渡すために書き出す。
///
/// - `.learn.i32`：1場面に1行。本物の返事、別の対話の返事、同じ対話の後の返事の、学ぶ対話の先頭から数えた発言の番号。足りなければ -1
/// - `.learn.f32`：上の候補ごとの手がかり
/// - `.ask.f32`：問題の候補ごとの手がかり
pub fn clues(learned: &Path, questions: &Path, set: &str, dump: &str) -> Result<(), String> {
    let (config, most, seed) = configure(set)?;
    let mut talks: Vec<Talk> = read(learned)?;
    talks.truncate(most);
    let questions: Vec<Question> = read(questions)?;
    let memory = Memory::new(&talks, config.using);
    let spots: Vec<(usize, usize)> =
        memory.talks.iter().enumerate().flat_map(|(t, r)| (r.start + GREETING..r.end).map(move |i| (t, i))).collect();
    let row = |sums: &mut Vec<f32>, (t, at): &(usize, usize)| {
        let own = &memory.talks[*t];
        let among = &memory.talks[t / TOGETHER * TOGETHER..(t / TOGETHER * TOGETHER + TOGETHER).min(talks.len())];
        let like = memory.recall(&memory.said[at - 1], config.using.recall, own, sums);
        let scene = Scene::new(&memory, &memory.said[own.start..*at], &like, config.using, config.slots);
        let [mut far, mut near] = wrong(among, own, *at, &config, Rng::new(seed ^ ((*at as u64) << 8)))
            .map(|w| w.into_iter().map(|i| i as i32).collect::<Vec<_>>());
        far.resize(config.others, -1);
        near.resize(config.later, -1);
        let all: Vec<i32> = [*at as i32].into_iter().chain(far).chain(near).collect();
        let wide = scene.numbers(&memory.said[*at]).len();
        let numbers = |i: &i32| usize::try_from(*i).map_or(vec![0.0; wide], |i| scene.numbers(&memory.said[i]));
        (all.iter().flat_map(numbers).collect::<Vec<f32>>(), all)
    };
    let fail = |e: std::io::Error| format!("{dump}: {e}");
    let open = |name: &str| std::fs::File::create(format!("{dump}.{name}")).map(std::io::BufWriter::new).map_err(fail);
    let floats = |f: &mut dyn Write, v: &[f32]| v.iter().try_for_each(|x| f.write_all(&x.to_le_bytes()));
    let (mut places, mut values, mut asked) = (open("learn.i32")?, open("learn.f32")?, open("ask.f32")?);
    for some in spots.chunks(4096) {
        let rows: Vec<(Vec<f32>, Vec<i32>)> = some.par_iter().map_init(Vec::new, row).collect();
        for (v, all) in rows {
            all.iter().try_for_each(|i| places.write_all(&i.to_le_bytes())).map_err(fail)?;
            floats(&mut values, &v).map_err(fail)?;
        }
    }
    let ask = |q: &Question| {
        let context: Vec<Said> = q.context.iter().map(|t| memory.hear(t)).collect();
        let like = memory.recall(&context[context.len() - 1], config.using.recall, &(0..0), &mut Vec::new());
        let scene = Scene::new(&memory, &context, &like, config.using, config.slots);
        q.choices.iter().flat_map(|c| scene.numbers(&memory.hear(c))).collect::<Vec<f32>>()
    };
    let rows: Vec<Vec<f32>> = questions.par_iter().map(ask).collect();
    rows.iter().try_for_each(|v| floats(&mut asked, v)).map_err(fail)?;
    println!("{}場面、{}問、手がかり{}個", spots.len(), questions.len(), rows[0].len() / questions[0].choices.len());
    Ok(())
}
