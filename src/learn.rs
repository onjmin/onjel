//! 経験から学ぶ。使うのは質問と正解だけで、正しい手順は教わらない。
//!
//! 1. いまの重みで、正解に着く手順を探す
//! 2. 着いた手順に、確からしさに応じて重みを配る（他の質問でも使われる手順ほど確からしくなる）
//! 3. 繰り返し現れる並びに名前を付けて部品にし、重みを直す
//!
//! これを数回繰り返したものが1つの版になる。

use crate::domain::{Act, Domain, Op};
use crate::guide::{Guide, Limit, Model, Scene, WEIGHTS};
use crate::mind::Learner;
use crate::rng::Rng;
use crate::search::Tok;
use crate::words::Rarity;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Config {
    /// 部品を作るか。作らなければ、出やすさの統計だけを使う。
    pub parts: bool,
    pub learner: Learner,
    /// 1問の探索で素子を実行できる回数。学ぶときも試すときも同じ。
    pub budget: u64,
    /// 1から3を繰り返す回数
    pub rounds: usize,
    /// 1回の中で、重みを直すために経験を見直す回数
    pub epochs: usize,
    pub rate: f32,
    /// 使われない重みを0に近づける強さ
    pub decay: f32,
    /// 1問から集める手順の数
    pub programs: usize,
    /// 最初の答えより何ビット高い費用まで探すか（学ぶとき、試すとき）
    pub margins: (f64, f64),
    /// 取り置いた組合せを含む手順（素子の番号の並び）を見分けるもの。学び方は変えず、漏れの割合を数えるのに使う。
    pub watch: Option<fn(&[Tok]) -> bool>,
    /// 見分けた手順を、学ぶ対象から外すか
    pub forbid: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            parts: true,
            learner: crate::mind::Mind::default().learner,
            budget: 10_000,
            rounds: 4,
            epochs: 3,
            rate: 0.03,
            decay: 0.01,
            programs: 30,
            margins: (12.0, 6.0),
            watch: None,
            forbid: false,
        }
    }
}

/// 学ぶ問題。正しい手順は持たない。
pub trait Problem: Sync {
    type Domain: Domain;
    fn text(&self) -> &str;
    /// この質問から見た領域
    fn domain(&self, rarity: &Rarity) -> Self::Domain;
    fn answer(&self) -> &<Self::Domain as Domain>::Answer;
}

/// 学んだもの。語の珍しさも、経験した質問だけから数える。
pub struct Version {
    pub model: Model,
    pub rarity: Rarity,
}

impl Version {
    pub fn blank<O: Op>() -> Version {
        Version { model: Model::blank::<O>(), rarity: Rarity::new([]) }
    }

    /// 正解を添えた問題
    pub fn scene<'a, P: Problem>(&self, p: &'a P) -> Scene<'a, P::Domain> {
        Scene::new(p.text(), p.domain(&self.rarity), Some(p.answer()), &self.rarity)
    }

    /// 正解を伏せた問題
    pub fn blind<P: Problem>(&self, p: &P) -> Scene<'_, P::Domain> {
        Scene::new(p.text(), p.domain(&self.rarity), None, &self.rarity)
    }
}

/// 学習の途中経過
#[derive(Clone, Debug)]
pub struct Progress {
    pub found: f64,
    pub work: f64,
    pub parts: usize,
    /// 着いた手順のうち、取り置いた組合せを含むものに配られた確からしさの平均
    pub leak: f64,
}

/// 1問について、見つけた手順と仕事量、最も確からしい手順の番号、漏れの割合
type Found<O> = (Vec<Vec<Act<O>>>, u64, usize, f64);

fn ops<O: Op>(prog: &[Act<O>]) -> Vec<Tok> {
    prog.iter().map(|a| a.op.number() as Tok).collect()
}

pub fn learn<P: Problem>(tasks: &[P], config: &Config, seed: u64) -> (Version, Vec<Progress>) {
    let blank = Version::blank::<<P::Domain as Domain>::Op>();
    let mut log = Vec::new();
    if tasks.is_empty() {
        return (blank, log);
    }
    let mut version = Version { rarity: Rarity::new(tasks.iter().map(P::text)), ..blank };
    let scenes: Vec<Scene<P::Domain>> = tasks.par_iter().map(|t| version.scene(t)).collect();
    let limit = Limit { budget: config.budget, margin: config.margins.0 };
    let mut squares = vec![0.0f32; WEIGHTS];
    let mut rng = Rng::new(seed);
    for _ in 0..config.rounds {
        // 正解に着く手順を探す
        let model = &version.model;
        let found: Vec<Found<<P::Domain as Domain>::Op>> = scenes
            .par_iter()
            .map(|s| {
                let mut g = Guide::new(model, s);
                let t = g.search(limit, true);
                let mut progs: Vec<Vec<Act<_>>> = t.programs(config.programs).into_iter().map(|p| p.1).collect();
                let mut share = g.shares(&progs);
                let mut leak = 0.0;
                if let Some(held) = config.watch {
                    leak = progs.iter().zip(&share).filter(|p| held(&ops(p.0))).map(|p| f64::from(*p.1)).sum();
                    if config.forbid {
                        progs.retain(|p| !held(&ops(p)));
                        share = g.shares(&progs);
                    }
                }
                let best = (0..progs.len()).max_by(|a, b| share[*a].total_cmp(&share[*b])).unwrap_or(0);
                (progs, t.work, best, leak)
            })
            .collect();
        // 最も確からしい手順の中で、繰り返す並びに名前を付ける
        if config.parts {
            let texts = found.iter().filter(|f| !f.0.is_empty()).map(|f| ops(&f.0[f.2])).collect();
            version.model.parts = config.learner.name_repeats(<P::Domain as Domain>::Op::ALL.len(), texts).0;
        }
        let mut order: Vec<usize> = (0..scenes.len()).filter(|i| !found[*i].0.is_empty()).collect();
        log.push(Progress {
            found: order.len() as f64 / scenes.len() as f64,
            work: found.iter().map(|f| f.1 as f64).sum::<f64>() / scenes.len() as f64,
            parts: version.model.parts.len(),
            leak: found.iter().map(|f| f.3).sum::<f64>()
                / found.iter().filter(|f| f.3 > 0.0 || !f.0.is_empty()).count().max(1) as f64,
        });
        for _ in 0..config.epochs {
            rng.shuffle(&mut order);
            for batch in order.chunks(64) {
                let model = &version.model;
                let slopes: Vec<HashMap<u32, f32>> = batch
                    .par_iter()
                    .map(|i| {
                        let mut sum: HashMap<u32, f32> = HashMap::new();
                        for (at, d) in Guide::new(model, &scenes[*i]).slope(&found[*i].0) {
                            *sum.entry(at).or_default() += d;
                        }
                        sum
                    })
                    .collect();
                // 足す順で丸めが変わらないよう、場所の順にそろえる
                let mut all: Vec<(u32, f32)> = slopes.into_iter().flatten().collect();
                all.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
                for group in all.chunk_by(|a, b| a.0 == b.0) {
                    let at = group[0].0 as usize;
                    let w = &mut version.model.weights[at];
                    let d = group.iter().map(|g| g.1).sum::<f32>() - config.decay * *w;
                    squares[at] += d * d;
                    *w += config.rate * d / (squares[at].sqrt() + 1e-6);
                }
            }
        }
    }
    (version, log)
}

/// 正解を見ずに答えた結果
pub struct Answered {
    /// 答えの、元のままの文字
    pub shown: Vec<String>,
    pub correct: bool,
    pub work: u64,
}

pub fn answer<P: Problem>(version: &Version, tasks: &[P], config: &Config) -> Vec<Answered> {
    let limit = Limit { budget: config.budget, margin: config.margins.1 };
    tasks
        .par_iter()
        .map(|t| {
            // 正解は渡さない。採点にだけ使う。
            let scene = version.blind(t);
            let trace = Guide::new(&version.model, &scene).search(limit, false);
            let shown = trace.shown(&scene.domain).unwrap_or_default();
            Answered { correct: P::Domain::correct(t.answer(), &P::Domain::read(&shown)), shown, work: trace.work }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{Question, Table, lang, score::Value, sheet::Task};

    /// 「how many」が数えることだと、質問と答えだけから覚え、見ていない表で使える。同じ種なら同じ版になる。
    #[test]
    fn 言葉と操作の対応を覚える() {
        let table = |seed: u64| {
            let mut rng = Rng::new(seed);
            let cities = ["paris", "rome", "oslo", "lima", "cairo"];
            let rows: Vec<String> = (0..rng.range(6, 12))
                .map(|i| format!("{}\t{}\t{}", 1990 + i, cities[rng.below(5)], rng.range(20, 90)))
                .collect();
            (Table::parse(&format!("year\tcity\tpoints\n{}", rows.join("\n"))).unwrap(), cities)
        };
        let mut data = Vec::new();
        for seed in 0..60 {
            let (t, cities) = table(seed);
            for city in cities {
                let n = t.columns[1].cells.iter().filter(|c| c.words == [city]).count();
                if n > 0 {
                    let q = |text: String, a: String| Question {
                        id: String::new(),
                        text,
                        context: String::new(),
                        answer: vec![Value::text(&a)],
                    };
                    data.push((seed, q(format!("how many times was {city} listed?"), n.to_string())));
                }
            }
            data.push((
                seed,
                Question {
                    id: String::new(),
                    text: "what is the last city?".into(),
                    context: String::new(),
                    answer: vec![Value::text(&t.columns[1].cells[t.rows - 1].text)],
                },
            ));
        }
        let tables: Vec<Table> = (0..60).map(|s| table(s).0).collect();
        let tasks: Vec<Task> = data.iter().map(|(s, q)| Task { question: q, table: &tables[*s as usize] }).collect();
        let cut = data.iter().position(|(s, _)| *s == 45).unwrap();
        let config = Config { rounds: 2, budget: 2000, ..Config::default() };
        let score = |v: &Version| {
            let a = answer(v, &tasks[cut..], &config);
            a.iter().filter(|a| a.correct).count() as f64 / a.len() as f64
        };
        let (version, _) = learn(&tasks[..cut], &config, 1);
        assert!(score(&version) > 0.9, "{}", score(&version));
        assert!(score(&Version::blank::<lang::Op>()) < 0.5);
        assert!(version.model.weights == learn(&tasks[..cut], &config, 1).0.model.weights);
    }
}
