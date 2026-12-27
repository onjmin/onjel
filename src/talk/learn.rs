//! 経験した対話だけから、手がかりの重みを学ぶ。
//!
//! 対話の途中で止め、本物の返事を、ほかの返事に混ぜて当てる。混ぜる返事は、試験と同じ2通りの取り方で、
//! 経験した対話の中から選ぶ。外れた分だけ重みを直すのは、表の実験の [`crate::table::learn`] と同じ。

use super::clue::{Memory, Said, Scene, Use, when};
use super::net::{self, Net, dot};
use super::{Question, Talk};
use crate::rng::Rng;
use rayon::prelude::*;
use std::ops::Range;

/// 挨拶の発話の数。試験と同じく、当てる対象にも、混ぜる返事にもしない
pub const GREETING: usize = 2;
/// これより小さい外れ方は、直さない
const SMALL: f32 = 0.01;
/// 重みを分けて同時に直すときの、分け方の数
const PARTS: usize = 64;

#[derive(Clone, Debug)]
pub struct Config {
    pub using: Use,
    /// 経験を見直す回数
    pub epochs: usize,
    pub rate: f32,
    /// 使われない重みを0に近づける強さ
    pub decay: f32,
    /// まれにしか出ない特徴の重みを、動きにくくする強さ
    pub doubt: f32,
    /// 1つの返事に混ぜる返事の数（別の対話から、同じ対話から）
    pub others: usize,
    pub later: usize,
    /// 重みの置き場所の数（2の何乗か）
    pub slots: u32,
    /// 経験がないときの、一致の重み
    pub first: f32,
    pub batch: usize,
    pub net: net::Config,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            using: Use { echo: true, shape: true, pairs: 2, recall: 32, topic: true },
            epochs: 6,
            rate: 0.03,
            decay: 1e-4,
            doubt: 0.1,
            others: 9,
            later: 9,
            slots: 22,
            first: 0.02,
            batch: 128,
            net: net::Config::default(),
        }
    }
}

/// 学んだもの
pub struct Version {
    pub memory: Memory,
    pub weights: Vec<f32>,
    pub net: Option<Net>,
    pub config: Config,
}

pub fn chances(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|x| x / sum).collect()
}

/// 混ぜる返事を選ぶ。`talks` のうちの別の対話からと、同じ対話の同じ話者の後のほうから。試験の問題の作り方と同じ。
pub fn wrong(talks: &[Range<usize>], own: &Range<usize>, at: usize, config: &Config, mut rng: Rng) -> [Vec<usize>; 2] {
    let mut far = Vec::with_capacity(config.others);
    while far.len() < config.others && talks.len() > 1 {
        let r = &talks[rng.below(talks.len())];
        if r != own && r.len() > GREETING {
            far.push(r.start + GREETING + rng.below(r.len() - GREETING));
        }
    }
    let mut near: Vec<usize> = (at + 2..own.end).step_by(2).collect();
    rng.shuffle(&mut near);
    near.truncate(config.later);
    [far, near]
}

pub fn learn(talks: &[Talk], config: &Config, seed: u64) -> Version {
    let memory = Memory::new(talks, config.using);
    let slots = 1usize << config.slots;
    let mut weights = vec![0.0f32; slots];
    Scene::first(config.slots, config.first).for_each(|(at, w)| weights[at as usize] = w);
    // 重みごとの、これまでに直した量の二乗の和と、いまの組で直す量
    let mut cells = vec![(config.doubt, 0.0f32); slots];
    let home: Vec<usize> = memory.talks.iter().enumerate().flat_map(|(t, r)| r.clone().map(move |_| t)).collect();
    // 似た発言を思い出すのは、1つの発言に1回でよい
    let recall = |sums: &mut Vec<f32>, i: usize| {
        memory.recall(&memory.said[i], config.using.recall, &memory.talks[home[i]], sums)
    };
    let like: Vec<Vec<(u32, f32)>> = (0..memory.said.len()).into_par_iter().map_init(Vec::new, recall).collect();
    let mut order: Vec<usize> = memory.talks.iter().flat_map(|r| r.start + GREETING..r.end).collect();
    let mut rng = Rng::new(seed);
    for epoch in 0..config.epochs {
        rng.shuffle(&mut order);
        for batch in order.chunks(config.batch) {
            let slopes = |some: &[usize]| {
                let mut parts: Vec<Vec<(u32, f32)>> = vec![Vec::new(); PARTS];
                for at in some {
                    let own = &memory.talks[home[*at]];
                    let scene =
                        Scene::new(&memory, &memory.said[own.start..*at], &like[*at - 1], config.using, config.slots);
                    let look = |i: usize| {
                        let view = scene.view(&memory.said[i]);
                        let mut score = 0.0;
                        scene.each(&view, |s, v| score += weights[s as usize] * v);
                        (view, score)
                    };
                    let right = look(*at);
                    let rng = Rng::new(seed ^ ((epoch as u64) << 40) ^ ((*at as u64) << 8));
                    for wrong in wrong(&memory.talks, own, *at, config, rng).iter().filter(|w| !w.is_empty()) {
                        let seen: Vec<_> = wrong.iter().map(|i| look(*i)).collect();
                        let p = chances(&[&right].into_iter().chain(&seen).map(|x| x.1).collect::<Vec<_>>());
                        let gone = [1.0 - p[0]].into_iter().chain(p[1..].iter().map(|p| -p));
                        for ((view, _), d) in [&right].into_iter().chain(&seen).zip(gone).filter(|x| x.1.abs() > SMALL)
                        {
                            scene.each(view, |s, v| parts[s as usize * PARTS / slots].push((s, d * v)));
                        }
                    }
                }
                parts
            };
            let found: Vec<Vec<Vec<(u32, f32)>>> = batch.par_chunks(8).map(slopes).collect();
            // 足す順で丸めが変わらないよう、置き場所を分け、どの分け方でも場面の順に足す
            let size = slots / PARTS;
            weights.par_chunks_mut(size).zip(cells.par_chunks_mut(size)).enumerate().for_each(
                |(k, (weights, cells))| {
                    let mut touched = Vec::new();
                    for (s, d) in found.iter().flat_map(|f| &f[k]) {
                        let at = *s as usize - k * size;
                        if cells[at].1 == 0.0 {
                            touched.push(at);
                        }
                        cells[at].1 += d;
                    }
                    for at in touched {
                        let (square, slope) = &mut cells[at];
                        let d = std::mem::take(slope) - config.decay * weights[at];
                        *square += d * d;
                        weights[at] += config.rate * d / square.sqrt();
                    }
                },
            );
        }
    }
    let net = (config.net.wide > 0).then(|| net::learn(&memory, config, seed));
    Version { memory, weights, net, config: config.clone() }
}

impl Version {
    /// 候補ごとの点。高いほど、ありそうな返事。
    pub fn weigh(&self, context: &[String], choices: &[String]) -> Vec<f32> {
        let context: Vec<Said> = context.iter().map(|t| self.memory.hear(t)).collect();
        let Config { using, slots, .. } = self.config;
        let like = context.last().map(|l| self.memory.recall(l, using.recall, &(0..0), &mut Vec::new()));
        let like = like.unwrap_or_default();
        let scene = Scene::new(&self.memory, &context, &like, using, slots);
        let asked = self.net.as_ref().map(|n| (n, n.asked(&context, when(context.len()) as usize)));
        let score = |t: &String| {
            let said = self.memory.hear(t);
            let mut score = asked.as_ref().map_or(0.0, |(n, u)| self.config.net.trust * dot(u, &n.reply(&said)));
            scene.each(&scene.view(&said), |s, v| score += self.weights[s as usize] * v);
            score
        };
        choices.iter().map(score).collect()
    }

    /// 選んだ候補の番号と、候補ごとの点。同じ点なら先のもの。
    pub fn choose(&self, q: &Question) -> (usize, Vec<f32>) {
        let scores = self.weigh(&q.context, &q.choices);
        let best = (0..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
        (best, scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 好きなものを聞き、答えに出た物の名前を返す対話。物はよく出る8つと、一度きりのもの。
    /// 一度きりの物には前例がないので、前例だけでは当てられず、同じ文字の並びが返ることを学ぶ必要がある。
    fn talks(n: usize, seed: u64) -> Vec<Talk> {
        let things = ["りんご", "みかん", "ぶどう", "いちご", "すいか", "メロン", "バナナ", "レモン"];
        let kana: Vec<char> = "あいうえおかきくけこさしすせそたちつてとなにぬねのまみむめも".chars().collect();
        let mut rng = Rng::new(seed);
        let talk = |id| {
            let mut text = vec!["こんにちは".to_string(), "どうも".to_string()];
            for _ in 0..4 {
                let thing: String = match rng.below(2) {
                    0 => rng.pick(&things).to_string(),
                    _ => (0..3).map(|_| *rng.pick(&kana)).collect(),
                };
                text.push(format!("{thing}が好きです"));
                text.push(format!("{thing}はおいしいですね"));
            }
            Talk { id, text }
        };
        (0..n as u32).map(talk).collect()
    }

    fn config() -> Config {
        Config { slots: 18, ..Config::default() }
    }

    #[test]
    fn learns_to_pick_the_reply_that_fits() {
        let v = learn(&talks(60, 1), &config(), 1);
        let q = |said: &str, choices: &[&str]| {
            let own = |s: &[&str]| s.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            v.choose(&Question {
                id: String::new(),
                kind: "other".into(),
                context: own(&["こんにちは", "どうも", said]),
                choices: own(choices),
                answer: 0,
            })
            .0
        };
        assert_eq!(
            q("すいかが好きです", &["りんごはおいしいですね", "すいかはおいしいですね", "メロンはおいしいですね"]),
            1
        );
        // 経験していない物でも、同じ文字の並びが返ってくることを手がかりにできる
        assert_eq!(
            q("たけのこが好きです", &["りんごはおいしいですね", "みかんはおいしいですね", "たけのこはおいしいですね"]),
            2
        );
    }

    #[test]
    fn same_seed_gives_the_same_weights() {
        let (a, b) = (learn(&talks(20, 2), &config(), 3), learn(&talks(20, 2), &config(), 3));
        assert!(a.weights == b.weights);
    }
}
