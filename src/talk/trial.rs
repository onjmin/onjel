//! 返事選びの実験。学ぶ対話の先頭から決まった数だけを経験し、問題に答えて、正解の割合を出す。
//!
//! 学ぶ対話と問題は、research/prototypes/talk_split.py が作る。

use super::chat::Chat;
use super::clue::{Memory, Said, Scene};
use super::learn::{Config, GREETING, learn, wrong};
use super::speak::{self, Look, Phrases, Practice, Reply, Voice};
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

/// 学び方と、自分で返事を作ってみる量、経験する対話の数、種
pub fn configure(text: &str) -> Result<(Config, Practice, usize, u64), String> {
    let (mut c, mut practice, mut talks, mut seed) = (Config::default(), Practice::default(), usize::MAX, 1);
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
            "rounds" => practice.rounds = n as usize,
            "spots" => practice.spots = n as usize,
            "short" => practice.short[0] = n as f32,
            "short-tries" => practice.short[1] = n as f32,
            "keep" => practice.keep = n as f32,
            "each" => practice.each = n as usize,
            "akin" => practice.akin = n as usize,
            "usual" => practice.config.usual = n as f32,
            "beam" => practice.config.beam = n as usize,
            _ => return Err(format!("{k} という設定はありません")),
        }
    }
    Ok((c, practice, talks, seed))
}

pub fn run(learned: &Path, questions: &Path, set: &str, dump: Option<&str>) -> Result<(), String> {
    let (config, _, most, seed) = configure(set)?;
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

/// 対話から学び、学んだものをファイルに残す
pub fn study(learned: &Path, set: &str, to: &Path) -> Result<(), String> {
    let (config, practice, most, seed) = configure(set)?;
    let mut talks: Vec<Talk> = read(learned)?;
    talks.truncate(most);
    let start = Instant::now();
    let bytes =
        Voice::learn(&talks, &config, &practice, seed, |s| println!("{:.0}秒 {s}", start.elapsed().as_secs_f64()))
            .to_bytes();
    let fail = |e: std::io::Error| format!("{}: {e}", to.display());
    to.parent().map_or(Ok(()), std::fs::create_dir_all).map_err(fail)?;
    std::fs::write(to, &bytes).map_err(fail)?;
    let seconds = start.elapsed().as_secs_f64();
    println!("{}対話から学びました（{seconds:.0}秒、{}MB）", talks.len(), bytes.len() / 1_000_000);
    Ok(())
}

pub fn load(from: &Path) -> Result<Voice, String> {
    let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", from.display());
    Voice::from_bytes(&std::fs::read(from).map_err(|e| fail(&e))?).map_err(|e| fail(&e))
}

/// 会話の続きを作らせて読む。問題の一覧（JSONL）なら `step` 個おきに本物の返事と並べ、話しかけの一覧なら全部に返事をする
pub fn say(from: &Path, questions: &Path, set: &str, learned: Option<&Path>) -> Result<(), String> {
    let mut c = speak::Config::default();
    let (mut step, mut show, mut words) = (1usize, 1usize, false);
    for pair in set.split(',').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').ok_or("--set は「名前=値,…」の形にしてください")?;
        let n: f32 = v.parse().map_err(|_| format!("{k} の値が読めません"))?;
        match k {
            "window" => c.window = n as usize,
            "people" => c.people = n as usize,
            "usual" => c.usual = n,
            "blur" => c.blur = n,
            "beam" => c.beam = n as usize,
            "most" => c.most = n as usize,
            "step" => step = n as usize,
            "show" => show = n as usize,
            "words" => words = n != 0.0,
            _ => return Err(format!("{k} という設定はありません")),
        }
    }
    let mut voice = load(from)?;
    if let Some(learned) = learned {
        // 選び方はそのままで、言い回しだけを数えなおす
        voice.phrases = Phrases::new(&read::<Talk>(learned)?);
    }
    let asks: Vec<(Vec<String>, Option<String>)> = if questions.extension().is_some_and(|e| e == "jsonl") {
        let all: Vec<Question> = read(questions)?;
        let own = all.into_iter().filter(|q| q.kind == "other").step_by(step);
        own.map(|q| (q.context, Some(q.choices[q.answer].clone()))).collect()
    } else {
        let text = std::fs::read_to_string(questions).map_err(|e| format!("{}: {e}", questions.display()))?;
        text.lines().step_by(step).map(|l| (vec![l.to_string()], None)).collect()
    };
    let start = Instant::now();
    // 話しかけの一覧には、それぞれ初めて話す相手として返事をする
    let answer = |look: &mut Look, (context, real): &(Vec<String>, Option<String>)| match real {
        Some(_) => voice.say(context, &c, look),
        None => Chat::default().ideas(&voice, &c, &context[0]),
    };
    let replies: Vec<Vec<Reply>> = asks.par_iter().map_init(Look::default, answer).collect();
    let time = start.elapsed().as_secs_f64();
    for ((context, real), replies) in asks.iter().zip(&replies) {
        let from = if real.is_some() { context.len().saturating_sub(2) } else { context.len() - 1 };
        context[from..].iter().for_each(|s| println!("　{s}"));
        if words {
            println!(
                "使えそうな言葉 {:?}",
                voice.phrases.words(&speak::tidy(&context[context.len() - 1]), &mut Default::default())
            );
        }
        for r in replies.iter().take(show) {
            println!("→ {}　（点 {:.1}、出やすさ {:.1}）", r.text, r.score, r.usual);
        }
        real.iter().for_each(|r| println!("本物 {r}"));
        println!();
    }
    println!(
        "{}個、1個あたり {:.2}秒（{}スレッド）",
        asks.len(),
        time * rayon::current_num_threads() as f64 / asks.len().max(1) as f64,
        rayon::current_num_threads()
    );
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
    let (config, _, most, seed) = configure(set)?;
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
        let context: Vec<&Said> = memory.said[own.start..*at].iter().collect();
        let scene = Scene::new(&memory, &context, &like, &[], config.using, config.slots);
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
        let context: Vec<&Said> = context.iter().collect();
        let scene = Scene::new(&memory, &context, &like, &[], config.using, config.slots);
        q.choices.iter().flat_map(|c| scene.numbers(&memory.hear(c))).collect::<Vec<f32>>()
    };
    let rows: Vec<Vec<f32>> = questions.par_iter().map(ask).collect();
    rows.iter().try_for_each(|v| floats(&mut asked, v)).map_err(fail)?;
    println!("{}場面、{}問、手がかり{}個", spots.len(), questions.len(), rows[0].len() / questions[0].choices.len());
    Ok(())
}
