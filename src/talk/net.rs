//! 発言を読む小さな網。外から重みや語彙を持ち込まず、経験した対話だけで一から学ぶ。
//!
//! 文字の並びごとに向き（ベクトル）を持ち、文を、含まれる並びの向きの和で表す。ある場面の次に言われた文の向きを、
//! その場面の向きに近づけていくと、同じ文字が出てこなくても、似た場面で使われる文どうしの向きが近くなる。
//! 網は「どう読めるか」を数で表すだけで、何を言うかは決めない（[`super::decide`]）。

use super::record::{Record, SEATS, Seats, Spot};
use super::text::{Keyed, grams};
use crate::rng::Rng;
use rayon::prelude::*;
use std::ops::Range;

/// 同時に直すときの、区画の数
const PARTS: usize = 64;
/// 学び始めの、重みの動きにくさ
const FIRM: f32 = 0.01;
/// 学び始めの、席ごとの重さ
const GATES: [f32; SEATS] = [1.0, 0.7, 0.5, 0.25, 0.12, 0.5];

#[derive(Clone, Debug)]
pub struct Config {
    /// 向きを表す数の個数
    pub wide: usize,
    /// 向きを持たせる並びの、現れた文の数の下限
    pub least: u32,
    /// 経験を見直す回数と、一度に見る場面の数
    pub epochs: usize,
    pub batch: usize,
    /// 重みを直す速さ
    pub pace: f32,
    /// 学ぶときに、見なかったことにする並びの割合
    pub drop: f32,
    /// 本物に混ぜる文の数（別の対話から、同じ人の後の発言から）と、組の中のほかの場面の文とも比べる強さ
    pub wrong: [usize; 2],
    pub mates: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config { wide: 128, least: 10, epochs: 2, batch: 128, pace: 0.05, drop: 0.3, wrong: [9, 9], mates: 2.0 }
    }
}

/// 文に含まれる、向きを持つ並びの行と、珍しさ
pub type Bag = Vec<(u32, f32)>;

pub struct Net {
    pub wide: usize,
    /// 並びの行と、珍しさ
    pub rows: Keyed<(u32, f32)>,
    /// 並びの向き。聞く側と言う側で分けて持つ。続けて、席ごとに向きのどこを重く見るか
    pub ask: Vec<f32>,
    pub say: Vec<f32>,
    pub gate: Vec<f32>,
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 8];
    for (a, b) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        (0..8).for_each(|i| s[i] += a[i] * b[i]);
    }
    s.iter().sum()
}

fn add(to: &mut [f32], from: &[f32], by: f32) {
    to.iter_mut().zip(from).for_each(|(a, b)| *a += by * b);
}

fn chances(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|x| x / sum).collect()
}

/// いくつかの文を1つにまとめ、長さを揃える
fn merge<'a>(bags: impl Iterator<Item = &'a Bag>, mut keep: impl FnMut() -> bool) -> Bag {
    let mut b: Bag = bags.flatten().filter(|_| keep()).copied().collect();
    b.sort_unstable_by_key(|x| x.0);
    let size = b.iter().map(|x| x.1 * x.1).sum::<f32>().sqrt().max(1e-6);
    b.iter_mut().for_each(|x| x.1 /= size);
    b
}

impl Net {
    fn new(record: &Record, config: &Config, seed: u64) -> Net {
        let mut count: Keyed<u32> = Keyed::default();
        let all: Vec<Vec<u64>> = record.texts.par_iter().map(|t| grams(t)).collect();
        all.iter().flatten().for_each(|k| *count.entry(*k).or_default() += 1);
        let mut known: Vec<(u64, u32)> = count.into_iter().filter(|x| x.1 >= config.least).collect();
        // 番号の順に並べると、よく出る並びが散らばり、分けて直すときに偏らない
        known.sort_unstable();
        let mut rng = Rng::new(seed ^ 0x6e6574);
        let scale = 1.0 / (config.wide as f32).sqrt();
        let ask: Vec<f32> =
            (0..known.len() * config.wide).map(|_| ((rng.bits() % 2001) as f32 / 1000.0 - 1.0) * scale).collect();
        let bits = |n: u32| (record.texts.len() as f32 / n as f32).log2();
        Net {
            wide: config.wide,
            rows: known.iter().enumerate().map(|(i, (k, n))| (*k, (i as u32, bits(*n)))).collect(),
            // 初めは同じ向きにしておく。同じ文字の並びが返ってくることを、近いとみなすところから始まる
            say: ask.clone(),
            ask,
            gate: (0..SEATS * config.wide).map(|i| GATES[i / config.wide]).collect(),
        }
    }

    pub fn bag(&self, text: &str) -> Bag {
        grams(text).iter().filter_map(|k| self.rows.get(k).copied()).collect()
    }

    fn lean(&self, table: &[f32], bag: &Bag) -> Vec<f32> {
        let mut v = vec![0.0; self.wide];
        bag.iter().for_each(|(r, w)| add(&mut v, &table[*r as usize * self.wide..][..self.wide], *w));
        v
    }

    fn gate(&self, seat: usize) -> &[f32] {
        &self.gate[seat * self.wide..][..self.wide]
    }

    /// 場面の向き
    pub fn asked(&self, seats: &Seats<&Bag>) -> Vec<f32> {
        let mut v = vec![0.0; self.wide];
        for (k, bags) in seats.iter().enumerate().filter(|x| !x.1.is_empty()) {
            let b = self.lean(&self.ask, &merge(bags.iter().copied(), || true));
            v.iter_mut().zip(b).zip(self.gate(k)).for_each(|((v, b), g)| *v += b * g);
        }
        v
    }

    /// 言う文の向き
    pub fn said(&self, bag: &Bag) -> Vec<f32> {
        self.lean(&self.say, &merge([bag].into_iter(), || true))
    }

    /// 経験した対話から学ぶ
    pub fn learn(record: &Record, config: &Config, seed: u64) -> (Net, Vec<Bag>) {
        let mut net = Net::new(record, config, seed);
        let bags: Vec<Bag> = record.texts.par_iter().map(|t| net.bag(t)).collect();
        let mut teach = Teach::new(&net);
        let mut spots = record.spots();
        let mut rng = Rng::new(seed);
        for _ in 0..config.epochs {
            rng.shuffle(&mut spots);
            for some in spots.chunks(config.batch) {
                let salt = rng.bits();
                let task = |spot: &Spot| {
                    Task::new(record, *spot, config, Rng::new(salt ^ ((spot.said as u64) << 8) ^ spot.at as u64))
                };
                let tasks: Vec<Task> = some.par_iter().map(task).collect();
                teach.step(&mut net, &bags, &tasks, config, salt);
            }
        }
        (net, bags)
    }
}

/// 場面1つと、次の文の候補。候補の最初が本物で、`groups` は、混ぜた文のまとまり
struct Task {
    seats: Seats<u32>,
    says: Vec<u32>,
    groups: Vec<Range<usize>>,
}

impl Task {
    fn new(record: &Record, spot: Spot, config: &Config, rng: Rng) -> Task {
        let mut t = Task { seats: record.scene(spot), says: vec![record.sentence(spot) as u32], groups: vec![] };
        for some in record.wrong(spot, config.wrong, rng).into_iter().filter(|s| !s.is_empty()) {
            t.groups.push(t.says.len()..t.says.len() + some.len());
            t.says.extend(some);
        }
        t
    }
}

/// 学ぶときだけ要る控え
struct Teach {
    /// 重みごとの、これまでに直した量の二乗の和（聞く側・言う側・席）
    square: [Vec<f32>; 3],
    /// 分けた区画ごとの、いまの組で直す量
    slope: [Vec<Vec<f32>>; 2],
    part: usize,
}

/// 場面1つぶんの、読んだ結果
struct Pass {
    seats: Vec<(usize, Bag, Vec<f32>)>,
    asked: Vec<f32>,
    says: Vec<(Bag, Vec<f32>)>,
}

/// 場面の向き、席ごとの向き、候補の文の向きを動かす量
type Turn = (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>);

impl Teach {
    fn new(net: &Net) -> Teach {
        let part = net.rows.len().div_ceil(PARTS).max(1);
        let slope = || net.ask.chunks(part * net.wide).map(|c| vec![0.0; c.len()]).collect();
        let square = [&net.ask, &net.say, &net.gate].map(|t| vec![FIRM; t.len()]);
        Teach { square, slope: [slope(), slope()], part }
    }

    /// 1組の場面で、重みを1回直す。本物の文の向きを場面の向きに近づけ、混ぜた文と、ほかの場面の文を遠ざける
    fn step(&mut self, net: &mut Net, bags: &[Bag], tasks: &[Task], config: &Config, salt: u64) {
        let wide = net.wide;
        // 並びの一部を見なかったことにして、特定の並びに頼りすぎないようにする
        let drop = (config.drop * 1000.0) as u64;
        let read = |(k, t): (usize, &Task)| {
            let mut rng = Rng::new(salt ^ ((k as u64) << 40) ^ 0x64726f70);
            let mut some = |own: &[u32]| merge(own.iter().map(|i| &bags[*i as usize]), || rng.bits() % 1000 >= drop);
            let seats: Vec<(usize, Bag, Vec<f32>)> = (0..SEATS)
                .filter(|q| !t.seats[*q].is_empty())
                .map(|q| (q, some(&t.seats[q])))
                .map(|(q, b)| (q, net.lean(&net.ask, &b), b))
                .map(|(q, v, b)| (q, b, v))
                .collect();
            let mut asked = vec![0.0; wide];
            for (q, _, b) in &seats {
                asked.iter_mut().zip(b).zip(net.gate(*q)).for_each(|((v, b), g)| *v += b * g);
            }
            let says = t.says.iter().map(|i| some(&[*i])).map(|b| (net.lean(&net.say, &b), b)).map(|(v, b)| (b, v));
            Pass { seats, asked, says: says.collect() }
        };
        let passes: Vec<Pass> = tasks.par_iter().enumerate().map(read).collect();
        // 場面ごとの、候補の点を上げたい量。`mates` は、組の中のほかの場面の本物の文に対するもの
        let push = |k: usize| {
            let (t, p) = (&tasks[k], &passes[k]);
            let scores: Vec<f32> = p.says.iter().map(|s| dot(&p.asked, &s.1)).collect();
            let mut push = vec![0.0; scores.len()];
            for group in &t.groups {
                let own: Vec<usize> = [0].into_iter().chain(group.clone()).collect();
                let c = chances(&own.iter().map(|i| scores[*i]).collect::<Vec<_>>());
                own.iter().zip(c).for_each(|(i, c)| push[*i] += f32::from(*i == 0) - c);
            }
            let c = chances(&passes.iter().map(|o| dot(&p.asked, &o.says[0].1)).collect::<Vec<_>>());
            let mates: Vec<f32> = c.iter().enumerate().map(|(j, c)| config.mates * (f32::from(j == k) - c)).collect();
            (push, mates)
        };
        let pushes: Vec<(Vec<f32>, Vec<f32>)> = (0..tasks.len()).into_par_iter().map(push).collect();
        // 場面と、候補の文の向きを動かす量
        let turn = |k: usize| {
            let (p, (push, mates)) = (&passes[k], &pushes[k]);
            let mut asked = vec![0.0; wide];
            p.says.iter().zip(push).for_each(|(s, d)| add(&mut asked, &s.1, *d));
            passes.iter().zip(mates).for_each(|(o, d)| add(&mut asked, &o.says[0].1, *d));
            let mut says: Vec<Vec<f32>> = push.iter().map(|d| p.asked.iter().map(|x| x * d).collect()).collect();
            passes.iter().zip(&pushes).for_each(|(o, (_, mates))| add(&mut says[0], &o.asked, mates[k]));
            let seat =
                |(q, _, _): &(usize, Bag, Vec<f32>)| asked.iter().zip(net.gate(*q)).map(|(d, g)| d * g).collect();
            let seats: Vec<Vec<f32>> = p.seats.iter().map(seat).collect();
            (asked, seats, says)
        };
        let turns: Vec<Turn> = (0..tasks.len()).into_par_iter().map(turn).collect();
        let mut gate = vec![0.0f32; net.gate.len()];
        for (p, (asked, _, _)) in passes.iter().zip(&turns) {
            for (q, _, b) in &p.seats {
                gate[q * wide..][..wide].iter_mut().zip(asked).zip(b).for_each(|((g, d), b)| *g += d * b);
            }
        }
        // 並びの向きを直す。区画に分けて同時に進め、どの区画でも場面の順に足すので、丸めは変わらない
        let moves: [Vec<(&Bag, &Vec<f32>)>; 2] = [
            passes.iter().zip(&turns).flat_map(|(p, t)| p.seats.iter().map(|s| &s.1).zip(&t.1)).collect(),
            passes.iter().zip(&turns).flat_map(|(p, t)| p.says.iter().map(|s| &s.0).zip(&t.2)).collect(),
        ];
        let part = self.part;
        for (side, table) in [&mut net.ask, &mut net.say].into_iter().enumerate() {
            let squares = self.square[side].par_chunks_mut(part * wide);
            let work = table.par_chunks_mut(part * wide).zip(squares).zip(self.slope[side].par_iter_mut());
            work.enumerate().for_each(|(k, ((table, square), slope))| {
                let mut touched: Vec<usize> = vec![];
                for (bag, m) in &moves[side] {
                    let from = bag.partition_point(|x| (x.0 as usize) < k * part);
                    for (r, w) in bag[from..].iter().take_while(|x| (x.0 as usize) < (k + 1) * part) {
                        let at = (*r as usize - k * part) * wide;
                        touched.push(at);
                        add(&mut slope[at..at + wide], m, *w);
                    }
                }
                touched.sort_unstable();
                touched.dedup();
                for d in touched.into_iter().flat_map(|at| at..at + wide) {
                    let g = std::mem::take(&mut slope[d]);
                    square[d] += g * g;
                    table[d] += config.pace * g / square[d].sqrt();
                }
            });
        }
        for ((w, q), g) in net.gate.iter_mut().zip(&mut self.square[2]).zip(gate) {
            *q += g * g;
            *w += config.pace * 0.3 * g / q.sqrt();
        }
    }
}
