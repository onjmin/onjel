//! 雑談の実験。学ぶ対話は research/prototypes/talk_split.py が、直しの試験は talk_teach.py が作る。

use super::Talk;
use super::chat::{Taught, lessons, reply};
use super::decide::{Rule, Scene};
use super::lines::shown;
use super::voice::{Config, Voice};
use super::weigh::fit;
use rayon::prelude::*;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::json;
use std::collections::HashSet;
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
        let n: f32 = v.parse().map_err(|_| format!("{k} の値が読めません"))?;
        match k {
            "talks" => talks = n as usize,
            "seed" => seed = n as u64,
            "wide" => c.net.wide = n as usize,
            "least" => c.net.least = n as u32,
            "epochs" => c.net.epochs = n as usize,
            "batch" => c.net.batch = n as usize,
            "pace" => c.net.pace = n,
            "drop" => c.net.drop = n,
            "mates" => c.net.mates = n,
            "marks" => c.marks = n as usize,
            "more" => c.weigh.more = n,
            "share" => c.weigh.share = n,
            _ => return Err(format!("{k} という設定はありません")),
        }
    }
    Ok((c, talks, seed))
}

/// 対話から学び、学んだものをファイルに残す
pub fn study(learned: &Path, set: &str, to: &Path) -> Result<(), String> {
    let (config, most, seed) = configure(set)?;
    let mut talks: Vec<Talk> = read(learned)?;
    talks.truncate(most);
    let start = Instant::now();
    let tell = |s: &str| println!("{:.0}秒 {s}", start.elapsed().as_secs_f64());
    let bytes = Voice::learn(&talks, &config, seed, tell).to_bytes();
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

/// 話しかけの一覧に、それぞれ初めて話す相手として返事をする。`corrections` に直しがあれば使う
pub fn say(from: &Path, questions: &Path, set: &str, corrections: &Path) -> Result<(), String> {
    let mut voice = load(from)?;
    voice.weigh = configure(set)?.0.weigh;
    let text = std::fs::read_to_string(questions).map_err(|e| format!("{}: {e}", questions.display()))?;
    let none = HashSet::new();
    let taught = Taught::new(&voice, lessons(corrections)?);
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        let before = [l.trim().to_string()];
        let r = reply(&voice, &taught, &before, &none);
        let scene = voice.read(&before, &[]);
        let marks: Vec<String> = scene.marks.iter().take(4).map(|k| shown(&voice.names[*k])).collect();
        let more: Vec<String> = voice.ideas(&scene, l, &[], &none).into_iter().take(5).map(|i| i.text).collect();
        let by = r.habit.map_or(String::new(), |h| {
            format!("　〔「{}」に教わった〕", taught.lessons[taught.habits[h].lessons[0]].before.concat())
        });
        println!("{l}\n　→ {}{by}\n　　印: {}　他の案: {}", r.text, marks.join(" / "), more.join(" / "));
    }
    Ok(())
}

/// 文を選ぶ重みを、開発用の対話の本物の返事から求める
pub fn weigh(from: &Path, questions: &Path) -> Result<(), String> {
    #[derive(Deserialize)]
    struct Ask {
        kind: String,
        context: Vec<String>,
        choices: Vec<String>,
        answer: usize,
    }
    let voice = load(from)?;
    let asks: Vec<Ask> = read(questions)?;
    let own = asks.into_iter().filter(|a| a.kind == "other");
    let asks: Vec<(Vec<String>, String)> = own.map(|a| (a.context, a.choices[a.answer].clone())).collect();
    let lines = fit(&voice, &asks);
    let share = |x: f64| format!("{:.1}%", 100.0 * x);
    println!(
        "{}場面のうち、持ち合わせの文を言った {} 場面。対数 {:.3}、1位 {}、5位まで {}\n文の重み {:.2?}",
        asks.len(),
        lines.scenes,
        lines.log,
        share(lines.first),
        share(lines.fifth),
        lines.weights
    );
    Ok(())
}

/// 直しの試験の1行。`use` は teach（見せる例）か ask（問題）
#[derive(Deserialize)]
struct Row {
    r#use: String,
    draw: Option<usize>,
    talk: u32,
    said: Vec<String>,
    kind: usize,
    real: String,
}

/// 「数回の直しで、教えていない似た場面も直るか」の試験（research/21 の 21.12）。印から決める方式と、
/// 同じ網の近さだけで決める方式に、同じ例を見せて、どの返し方をするかを当てさせる
pub fn teach(learned: &Path, questions: &Path, set: &str, dump: Option<&str>) -> Result<(), String> {
    let (config, most, seed) = configure(set)?;
    let mut talks: Vec<Talk> = read(learned)?;
    talks.truncate(most);
    let start = Instant::now();
    let voice = Voice::learn(&talks, &config, seed, |_| ());
    let learning = start.elapsed().as_secs_f64();
    let rows: Vec<serde_json::Value> = read(questions)?;
    let rows: Vec<Row> = rows.into_iter().filter_map(|r| serde_json::from_value(r).ok()).collect();
    let kinds = rows.iter().map(|r| r.kind + 1).max().ok_or("問題がありません")?;
    let scenes: Vec<Scene> = rows.par_iter().map(|r| voice.read(&r.said, &[])).collect();
    let leans: Vec<Vec<f32>> = rows.par_iter().map(|r| voice.lean(&r.real)).collect();
    let wide = voice.net.wide;
    let mean: Vec<f32> =
        (0..wide).map(|i| voice.seen.iter().map(|s| s.asked[i]).sum::<f32>() / voice.seen.len() as f32).collect();
    let unit = |v: Vec<f32>| {
        let size = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        v.into_iter().map(|x| x / size).collect::<Vec<f32>>()
    };
    let place = |s: &Scene| unit(s.asked.iter().zip(&mean).map(|(a, m)| a - m).collect());
    let asks: Vec<usize> = (0..rows.len()).filter(|i| rows[*i].r#use == "ask").collect();
    let draws = rows.iter().filter_map(|r| r.draw).max().map_or(0, |d| d + 1);
    let shots = [1usize, 2, 5, 10];
    // 直しの数と、例の取り方ごとに、問題への答え
    let answer = |(k, draw): (usize, usize)| -> [Vec<Vec<f32>>; 2] {
        let own = |c: usize| -> Vec<usize> {
            let fits = |i: &usize| rows[*i].draw == Some(draw) && rows[*i].kind == c;
            (0..rows.len()).filter(fits).take(k).collect()
        };
        let lessons: Vec<Vec<usize>> = (0..kinds).map(own).collect();
        let rule = |l: &Vec<usize>| {
            Rule::new(&voice.form, &l.iter().map(|i| (&scenes[*i], &leans[*i])).collect::<Vec<_>>(), &voice.seen)
        };
        let rules: Vec<Rule> = lessons.iter().map(rule).collect();
        let near = |l: &Vec<usize>| {
            let all: Vec<Vec<f32>> = l.iter().map(|i| place(&scenes[*i])).collect();
            unit((0..wide).map(|d| all.iter().map(|v| v[d]).sum::<f32>()).collect())
        };
        let places: Vec<Vec<f32>> = lessons.iter().map(near).collect();
        let marks = asks.iter().map(|i| rules.iter().map(|r| r.score(&scenes[*i])).collect()).collect();
        let close = asks.iter().map(|i| {
            let p = place(&scenes[*i]);
            places.iter().map(|q| p.iter().zip(q).map(|(a, b)| a * b).sum()).collect()
        });
        [marks, close.collect()]
    };
    let work: Vec<(usize, usize)> = shots.iter().flat_map(|k| (0..draws).map(move |d| (*k, d))).collect();
    let points: Vec<[Vec<Vec<f32>>; 2]> = work.par_iter().map(|w| answer(*w)).collect();
    let best = |s: &Vec<f32>| (0..kinds).max_by(|a, b| s[*a].total_cmp(&s[*b])).unwrap();
    let picks: Vec<[Vec<usize>; 2]> = points.iter().map(|p| [0, 1].map(|m| p[m].iter().map(best).collect())).collect();
    let truth: Vec<usize> = asks.iter().map(|i| rows[*i].kind).collect();
    let even = |p: &[usize]| {
        let right = |c: usize| {
            let own: Vec<bool> = truth.iter().zip(p).filter(|x| *x.0 == c).map(|x| x.0 == x.1).collect();
            own.iter().filter(|x| **x).count() as f64 / own.len().max(1) as f64
        };
        100.0 * (0..kinds).map(right).sum::<f64>() / kinds as f64
    };
    println!(
        "{}対話、学習 {learning:.0}秒、印 {}、文 {}、問題 {}\t{set}",
        talks.len(),
        voice.names.len(),
        voice.lines.len(),
        asks.len()
    );
    for (m, name) in ["印から決める", "近さだけ"].iter().enumerate() {
        let of = |k: usize| {
            let own: Vec<f64> = work.iter().zip(&picks).filter(|x| x.0.0 == k).map(|x| even(&x.1[m])).collect();
            format!("{k}例 {:.1}%", own.iter().sum::<f64>() / own.len() as f64)
        };
        println!("{name}\t{}", shots.map(of).join("\t"));
    }
    if let Some(dump) = dump {
        let line = |j: usize| {
            let of = |m: usize| -> serde_json::Map<String, serde_json::Value> {
                let own =
                    |k: &usize| work.iter().zip(&picks).filter(|x| x.0.0 == *k).map(|x| x.1[m][j]).collect::<Vec<_>>();
                shots.iter().map(|k| (k.to_string(), json!(own(k)))).collect()
            };
            // 5例のときの、返し方ごとの点。ほかの系の点と足し合わせて試すのに使う
            let five: Vec<Vec<f32>> = work
                .iter()
                .zip(&points)
                .filter(|x| x.0.0 == 5)
                .map(|x| x.1[0][j].iter().map(|v| (v * 1000.0).round() / 1000.0).collect())
                .collect();
            json!({ "talk": rows[asks[j]].talk, "kind": truth[j], "marks": of(0), "near": of(1), "points": five })
                .to_string()
                + "\n"
        };
        std::fs::write(dump, (0..asks.len()).map(line).collect::<String>()).map_err(|e| format!("{dump}: {e}"))?;
    }
    Ok(())
}
