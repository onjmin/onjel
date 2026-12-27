//! 経験した対話だけから、手がかりの重みを学ぶ。
//!
//! 対話の途中で止め、本物の返事を、ほかの返事に混ぜて当てる。混ぜる返事は、試験と同じ2通りの取り方で、
//! 経験した対話の中から選ぶ。外れた分だけ重みを直すのは、表の実験の [`crate::table::learn`] と同じ。

use super::clue::{Memory, Said, Scene, Use, Word, when};
use super::net::{self, Net, Teach, dot};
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
            using: Use { echo: true, shape: true, pairs: 2, recall: 32, topic: true, frame: false },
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

/// 返事をする場面。経験した会話の途中か、その直前の発言の最後の文だけを、話し始めに言われたことにした場面
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Spot {
    pub at: usize,
    pub short: bool,
}

/// 学んでいる途中。1周ずつ進める。
pub struct Study {
    pub version: Version,
    /// 重みごとの、これまでに直した量の二乗の和と、いまの組で直す量
    cells: Vec<(f32, f32)>,
    pub home: Vec<usize>,
    /// 似た発言を思い出すのは、1つの発言に1回でよい
    like: Vec<Vec<(u32, f32)>>,
    /// 発言ごとの、最後の文だけにしたもの（`memory.said` の番号）と、話し始めの挨拶
    last: Vec<usize>,
    hello: Vec<usize>,
    /// 発言ごとの、返事で使えそうな言葉（`last` のものも）と、同じ言葉を含む発言
    pub words: Vec<Vec<Word>>,
    pub akin: Vec<Vec<usize>>,
    order: Vec<usize>,
    /// 話し始めの場面で学ぶ割合
    pub short: f32,
    rng: Rng,
    epoch: usize,
    teach: Option<Teach>,
    /// 自分で返事を作ってみた場面と、その返事（経験した発言の後ろに足した番号）
    tried: Vec<(Spot, Vec<usize>)>,
    seed: u64,
}

pub fn learn(talks: &[Talk], config: &Config, seed: u64) -> Version {
    let mut study = Study::new(talks, config, seed);
    (0..config.epochs).for_each(|_| study.weights());
    (0..config.net.epochs).for_each(|_| study.net());
    study.version
}

impl Study {
    pub fn new(talks: &[Talk], config: &Config, seed: u64) -> Study {
        let memory = Memory::new(talks, config.using);
        let slots = 1usize << config.slots;
        let mut weights = vec![0.0f32; slots];
        Scene::first(config.slots, config.first).for_each(|(at, w)| weights[at as usize] = w);
        let home: Vec<usize> = memory.talks.iter().enumerate().flat_map(|(t, r)| r.clone().map(move |_| t)).collect();
        let recall = |sums: &mut Vec<f32>, i: usize| {
            memory.recall(&memory.said[i], config.using.recall, &memory.talks[home[i]], sums)
        };
        let like = (0..memory.said.len()).into_par_iter().map_init(Vec::new, recall).collect();
        let net = (config.net.wide > 0).then(|| Net::new(&memory, &config.net, seed));
        Study {
            cells: vec![(config.doubt, 0.0); slots],
            order: memory.talks.iter().flat_map(|r| r.start + GREETING..r.end).collect(),
            teach: net.as_ref().map(|n| Teach::new(n, seed)),
            last: vec![],
            hello: vec![],
            words: vec![],
            akin: vec![],
            short: 0.0,
            version: Version { memory, weights, net, config: config.clone() },
            home,
            like,
            rng: Rng::new(seed),
            epoch: 0,
            tried: vec![],
            seed,
        }
    }

    /// 話し始めの場面でも学べるようにする。`last` は、発言ごとの最後の文
    pub fn open(&mut self, hello: &[&str], last: &[&str]) {
        let memory = &mut self.version.memory;
        let more: Vec<Said> = hello.par_iter().chain(last).map(|t| memory.hear(t)).collect();
        let from = memory.said.len();
        memory.said.extend(more);
        self.hello = (from..from + hello.len()).collect();
        self.last = (from + hello.len()..memory.said.len()).collect();
    }

    /// 場面の、ここまでの発言
    pub fn context(&self, spot: Spot) -> Vec<usize> {
        if spot.short {
            return self.hello.iter().copied().chain([self.last[spot.at - 1]]).collect();
        }
        (self.version.memory.talks[self.home[spot.at]].start..spot.at).collect()
    }

    /// 自分が作ってみた返事を、本物と見分ける相手に加える
    pub fn tried(&mut self, spot: Spot, replies: &[String]) {
        let memory = &mut self.version.memory;
        let from = memory.said.len();
        let said: Vec<Said> = replies.iter().map(|r| memory.hear(r)).collect();
        memory.said.extend(said);
        self.tried.push((spot, (from..from + replies.len()).collect()));
    }

    /// 経験した会話を1周ぶん見直す場面と、混ぜる返事
    fn round(&mut self, salt: u64) -> Vec<Task> {
        self.rng.shuffle(&mut self.order);
        let few = (self.short * 1000.0) as usize;
        let spot = |at: &usize| {
            let mut rng = Rng::new(self.seed ^ salt ^ ((*at as u64) << 8));
            Spot { at: *at, short: few > 0 && rng.below(1000) < few }
        };
        self.order.par_iter().map(|at| self.task(spot(at), &[], salt)).collect()
    }

    /// 自分で返事を作ってみた場面と、混ぜる返事
    fn again(&mut self, salt: u64) -> Vec<Task> {
        let mut order: Vec<usize> = (0..self.tried.len()).collect();
        self.rng.shuffle(&mut order);
        order.par_iter().map(|i| self.task(self.tried[*i].0, &self.tried[*i].1, salt)).collect()
    }

    fn task(&self, spot: Spot, made: &[usize], salt: u64) -> Task {
        let Version { memory, config, .. } = &self.version;
        let own = &memory.talks[self.home[spot.at]];
        let rng = Rng::new(self.seed ^ salt ^ ((spot.at as u64) << 8));
        let [far, near] = wrong(&memory.talks, own, spot.at, config, rng);
        let mut t = Task { at: spot.at, context: self.context(spot), replies: vec![spot.at], groups: vec![] };
        // 話題が同じでも、その場に合うとは限らない
        let last = *t.context.last().unwrap();
        let other = |i: &usize| *i != spot.at && !own.contains(i);
        let akin: Vec<usize> = self.akin.get(last).into_iter().flatten().copied().filter(other).collect();
        for some in [&far[..], &near, &akin, made].into_iter().filter(|s| !s.is_empty()) {
            t.groups.push(t.replies.len()..t.replies.len() + some.len());
            t.replies.extend(some);
        }
        t
    }

    /// 作ってみた返事のうち後ろの `new` 場面で、網の点を足す強さごとに、どれだけ本物を選べるか
    pub fn gauge(&self, new: usize, trusts: &[f32]) -> Vec<f32> {
        let Version { memory, weights, net, config } = &self.version;
        let right = |(spot, made): &(Spot, Vec<usize>)| -> Vec<usize> {
            let context: Vec<&Said> = self.context(*spot).iter().map(|i| &memory.said[*i]).collect();
            let last = *self.context(*spot).last().unwrap();
            let words = self.words.get(last).map_or(&[][..], Vec::as_slice);
            let scene = Scene::new(memory, &context, &self.like[spot.at - 1], words, config.using, config.slots);
            let asked = net.as_ref().map(|n| (n, n.asked(&context, when(context.len()) as usize)));
            let look = |i: &usize| {
                let mut score = 0.0;
                scene.each(&scene.view(&memory.said[*i]), |s, v| score += weights[s as usize] * v);
                (score, asked.as_ref().map_or(0.0, |(n, u)| dot(u, &n.reply(&memory.said[*i]))))
            };
            let (real, made): (_, Vec<_>) = (look(&spot.at), made.iter().map(look).collect());
            trusts.iter().map(|t| usize::from(made.iter().all(|m| m.0 + t * m.1 < real.0 + t * real.1))).collect()
        };
        let some = &self.tried[self.tried.len() - new..];
        let all: Vec<Vec<usize>> = some.par_iter().map(right).collect();
        (0..trusts.len()).map(|k| all.iter().map(|r| r[k]).sum::<usize>() as f32 / new.max(1) as f32).collect()
    }

    /// 網を1周ぶん直す
    pub fn net(&mut self) {
        let salt = 1 << 60 | (self.epoch as u64) << 40;
        let tasks = self.round(salt);
        self.epoch += 1;
        self.teach(&tasks);
    }

    /// 手がかりの重みを1周ぶん直す
    pub fn weights(&mut self) {
        let salt = (self.epoch as u64) << 40;
        let tasks = self.round(salt);
        self.epoch += 1;
        self.weigh(&tasks);
    }

    /// これまでに作ってみた返事を、本物と見分けられるように直す。直す前に、手がかりだけで本物を選べた割合を返す
    pub fn practice(&mut self) -> f32 {
        let salt = 2 << 60 | (self.epoch as u64) << 40;
        let tasks = self.again(salt);
        self.epoch += 1;
        let right = self.weigh(&tasks);
        self.teach(&tasks);
        right
    }

    /// 直す速さを取り戻す。長く学んだ後は重みが動きにくくなっているので、新しい相手と見分ける前に呼ぶ
    pub fn loosen(&mut self, keep: f32) {
        self.cells.iter_mut().for_each(|c| c.0 = self.version.config.doubt.max(c.0 * keep));
        self.teach.iter_mut().for_each(|t| t.loosen(keep));
    }

    fn teach(&mut self, tasks: &[Task]) {
        let v = &mut self.version;
        if let (Some(net), Some(teach)) = (&mut v.net, &mut self.teach) {
            teach.run(net, &v.memory, &v.config.net, tasks);
        }
    }

    /// 最後の組（自分で作った返事があれば、それ）の中から本物を選べた割合を返す
    fn weigh(&mut self, tasks: &[Task]) -> f32 {
        let Version { memory, weights, config, .. } = &mut self.version;
        let (memory, config) = (&*memory, &*config);
        let (like, words) = (&self.like, &self.words);
        let (cells, slots) = (&mut self.cells, 1usize << config.slots);
        let mut right = 0;
        for batch in tasks.chunks(config.batch) {
            let slopes = |some: &[Task]| {
                let mut parts: Vec<Vec<(u32, f32)>> = vec![Vec::new(); PARTS];
                let mut right = 0;
                for t in some {
                    let context: Vec<&Said> = t.context.iter().map(|i| &memory.said[*i]).collect();
                    let words = t.context.last().and_then(|i| words.get(*i)).map_or(&[][..], Vec::as_slice);
                    let scene = Scene::new(memory, &context, &like[t.at - 1], words, config.using, config.slots);
                    let look = |i: &usize| {
                        let view = scene.view(&memory.said[*i]);
                        let mut score = 0.0;
                        scene.each(&view, |s, v| score += weights[s as usize] * v);
                        (view, score)
                    };
                    let seen: Vec<_> = t.replies.iter().map(look).collect();
                    right +=
                        usize::from(t.groups.last().is_none_or(|g| seen[g.clone()].iter().all(|x| x.1 < seen[0].1)));
                    for group in &t.groups {
                        let own: Vec<usize> = [0].into_iter().chain(group.clone()).collect();
                        let p = chances(&own.iter().map(|i| seen[*i].1).collect::<Vec<_>>());
                        for (i, p) in own.iter().zip(p) {
                            let d = if *i == 0 { 1.0 - p } else { -p };
                            if d.abs() > SMALL {
                                scene.each(&seen[*i].0, |s, v| parts[s as usize * PARTS / slots].push((s, d * v)));
                            }
                        }
                    }
                }
                (parts, right)
            };
            let (found, rights): (Vec<Vec<Vec<(u32, f32)>>>, Vec<usize>) = batch.par_chunks(8).map(slopes).unzip();
            right += rights.iter().sum::<usize>();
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
        right as f32 / tasks.len().max(1) as f32
    }
}

/// 1つの場面で見分ける返事。発言は `memory.said` の番号で表す
pub struct Task {
    pub at: usize,
    pub context: Vec<usize>,
    /// 本物と、それに混ぜる返事の組
    pub replies: Vec<usize>,
    pub groups: Vec<Range<usize>>,
}

impl Version {
    /// 候補ごとの点。高いほど、ありそうな返事。`words` は、直前の発言の、返事で使えそうな言葉
    pub fn weigh(&self, context: &[Said], words: &[Word], choices: &[String]) -> Vec<f32> {
        let context: Vec<&Said> = context.iter().collect();
        let Config { using, slots, .. } = self.config;
        let like = context.last().map(|l| self.memory.recall(l, using.recall, &(0..0), &mut Vec::new()));
        let like = like.unwrap_or_default();
        let scene = Scene::new(&self.memory, &context, &like, words, using, slots);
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
        let context: Vec<Said> = q.context.iter().map(|t| self.memory.hear(t)).collect();
        let scores = self.weigh(&context, &[], &q.choices);
        let best = (0..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
        (best, scores)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// 好きなものを聞き、答えに出た物の名前を返す対話。物はよく出る8つと、一度きりのもの。
    /// 一度きりの物には前例がないので、前例だけでは当てられず、同じ文字の並びが返ることを学ぶ必要がある。
    pub fn talks(n: usize, seed: u64) -> Vec<Talk> {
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
            Talk { id, who: vec![], text }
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
