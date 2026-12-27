//! 言葉の近さを学ぶ小さな網。外から重みや語彙を持ち込まず、経験した対話だけで一から学ぶ。
//!
//! 文字の並びごとに向き（ベクトル）を持ち、発言を、含まれる並びの向きの和で表す。会話の向きと返事の向きが近いほど、
//! ありそうな返事とみなす。同じ文字が出てこなくても、似た流れで使われる言葉どうしは、向きが近くなる。

use super::clue::{Keyed, Memory, Said, when};
use super::learn::{Task, chances};
use crate::rng::Rng;
use rayon::prelude::*;

/// 会話のうち、新しいほうから見る発言の数
const BACK: usize = 6;
/// 会話のどのあたりか（始まり・終わり）の段の数
const WHEN: usize = 8;
/// 同時に直すときの、区画の数
const PARTS: usize = 64;
/// 学び始めの、重みの動きにくさ
const FIRM: f32 = 0.01;

/// 発言に含まれる、向きを持つ並びの行と、その重さ
type Bag = Vec<(u32, f32)>;

#[derive(Clone, Debug)]
pub struct Config {
    /// 向きを表す数の個数。0なら網を使わない
    pub wide: usize,
    /// 向きを持たせる並びの長さの上限と、現れた発言の数の下限
    pub long: u8,
    pub least: u32,
    /// 経験を見直す回数と、一度に見る場面の数
    pub epochs: usize,
    pub batch: usize,
    /// 重みを直す速さ
    pub pace: f32,
    /// 学ぶときに、見なかったことにする並びの割合
    pub drop: f32,
    /// 組の中の、ほかの場面の返事とも比べる強さ
    pub mates: f32,
    /// 手がかりの点に、網の点をどれだけ足すか
    pub trust: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config { wide: 64, long: 3, least: 10, epochs: 3, batch: 128, pace: 0.05, drop: 0.3, mates: 2.0, trust: 0.25 }
    }
}

pub struct Net {
    pub wide: usize,
    rows: Keyed<u32>,
    /// 並びの向き。聞く側と返す側で分けて持つ。
    ask: Vec<f32>,
    say: Vec<f32>,
    /// 何発言前かで、向きのどこを重く見るか [BACK × 幅]。続けて、会話のどのあたりか [WHEN × 幅]
    gate: Vec<f32>,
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

impl Net {
    pub fn new(memory: &Memory, config: &Config, seed: u64) -> Net {
        let wide = config.wide;
        // 番号の順に並んでいるので、よく出る並びが散らばり、分けて直すときに偏らない
        let known = memory.known(config.long, config.least);
        let mut rng = Rng::new(seed ^ 0x6e6574);
        let scale = 1.0 / (wide as f32).sqrt();
        let ask: Vec<f32> =
            (0..known.len() * wide).map(|_| (rng.bits() % 2001) as f32 / 1000.0 - 1.0).map(|x| x * scale).collect();
        let gate = |i: usize| if i < BACK * wide { 0.5f32.powi((i / wide) as i32) } else { 0.0 };
        Net {
            wide,
            rows: known.iter().enumerate().map(|(i, k)| (*k, i as u32)).collect(),
            // 初めは同じ向きにしておく。同じ文字の並びが返ってくることを、近いとみなすところから始まる
            say: ask.clone(),
            ask,
            gate: (0..(BACK + WHEN) * wide).map(gate).collect(),
        }
    }

    /// 向きを持つ並びと、重みの表（聞く側・返す側・門）
    pub fn parts(&self) -> (Vec<u32>, Vec<&[f32]>) {
        let mut rows: Vec<(u32, u32)> = self.rows.iter().map(|(k, r)| (*r, *k)).collect();
        rows.sort_unstable();
        (rows.into_iter().map(|r| r.1).collect(), vec![&self.ask, &self.say, &self.gate])
    }

    pub fn from_parts(wide: usize, rows: Vec<u32>, tables: Vec<Vec<f32>>) -> Result<Net, String> {
        let size = rows.len() * wide;
        let [ask, say, gate]: [Vec<f32>; 3] = tables.try_into().map_err(|_| "網の表が足りません")?;
        if ask.len() != size || say.len() != size || gate.len() != (BACK + WHEN) * wide {
            return Err("網の大きさが揃っていません".into());
        }
        Ok(Net { wide, rows: rows.into_iter().enumerate().map(|(i, k)| (k, i as u32)).collect(), ask, say, gate })
    }

    pub fn size(&self) -> usize {
        self.ask.len() + self.say.len() + self.gate.len()
    }

    fn bag(&self, said: &Said) -> Bag {
        let mut b: Bag = said.bits().filter_map(|(k, bits)| self.rows.get(&k).map(|r| (*r, bits))).collect();
        b.sort_unstable_by_key(|x| x.0);
        let size = b.iter().map(|x| x.1 * x.1).sum::<f32>().sqrt().max(1e-6);
        b.iter_mut().for_each(|x| x.1 /= size);
        b
    }

    fn lean(&self, table: &[f32], bag: &Bag) -> Vec<f32> {
        let mut v = vec![0.0; self.wide];
        bag.iter().for_each(|(r, w)| add(&mut v, &table[*r as usize * self.wide..][..self.wide], *w));
        v
    }

    fn join<'a>(&self, back: impl Iterator<Item = &'a [f32]>, when: usize) -> Vec<f32> {
        let gate = |i: usize| &self.gate[i * self.wide..][..self.wide];
        let mut v = gate(BACK + when).to_vec();
        for (i, b) in back.take(BACK).enumerate() {
            v.iter_mut().zip(b).zip(gate(i)).for_each(|((v, b), g)| *v += b * g);
        }
        v
    }

    /// 会話の向き
    pub fn asked(&self, context: &[&Said], when: usize) -> Vec<f32> {
        let back: Vec<Vec<f32>> = context.iter().rev().take(BACK).map(|s| self.lean(&self.ask, &self.bag(s))).collect();
        self.join(back.iter().map(Vec::as_slice), when)
    }

    /// 並びの、返す側の向き
    pub fn say(&self, key: u32) -> Option<&[f32]> {
        self.rows.get(&key).map(|r| &self.say[*r as usize * self.wide..][..self.wide])
    }

    /// 返事の向き
    pub fn reply(&self, said: &Said) -> Vec<f32> {
        self.lean(&self.say, &self.bag(said))
    }
}

/// 学ぶときだけ要る控え。
///
/// 経験した対話で、本物の返事の向きを会話の向きに近づけ、混ぜた返事を遠ざける。手がかりの重みとは別に学ぶ。
/// 一緒に学ぶと、網が経験した場面を丸覚えして、手がかりの重みが育たない。
pub struct Teach {
    bags: Vec<Bag>,
    /// 重みごとの、これまでに直した量の二乗の和（聞く側・返す側・門）
    square: [Vec<f32>; 3],
    /// 分けた区画ごとの、いまの組で直す量
    slope: [Vec<Vec<f32>>; 2],
    rng: Rng,
}

impl Teach {
    pub fn new(net: &Net, seed: u64) -> Teach {
        let part = net.rows.len().div_ceil(PARTS).max(1) * net.wide;
        let slope = || net.ask.chunks(part).map(|c| vec![0.0; c.len()]).collect();
        Teach {
            bags: vec![],
            square: [vec![FIRM; net.ask.len()], vec![FIRM; net.say.len()], vec![FIRM; net.gate.len()]],
            slope: [slope(), slope()],
            rng: Rng::new(seed ^ 0x7465616368),
        }
    }

    pub fn loosen(&mut self, keep: f32) {
        self.square.iter_mut().flatten().for_each(|s| *s = FIRM.max(*s * keep));
    }

    pub fn run(&mut self, net: &mut Net, memory: &Memory, config: &Config, tasks: &[Task]) {
        let more: Vec<Bag> = memory.said[self.bags.len()..].par_iter().map(|s| net.bag(s)).collect();
        self.bags.extend(more);
        for batch in tasks.chunks(config.batch) {
            let seed = self.rng.bits();
            self.step(net, batch, config, seed);
        }
    }

    /// 1組の場面で、重みを1回直す
    fn step(&mut self, net: &mut Net, asks: &[Task], config: &Config, seed: u64) {
        let wide = net.wide;
        let back = |a: &'_ Task| a.context.iter().rev().take(BACK).copied().collect::<Vec<usize>>();
        let backs: Vec<Vec<usize>> = asks.iter().map(back).collect();
        let whens: Vec<usize> = asks.iter().map(|a| when(a.context.len()) as usize).collect();
        // この組に出る発言に、席の番号を付ける
        let mut sitting: Vec<usize> =
            asks.iter().zip(&backs).flat_map(|(a, b)| b.iter().chain(&a.replies)).copied().collect();
        sitting.sort_unstable();
        sitting.dedup();
        let seat = |i: usize| sitting.binary_search(&i).unwrap();
        // 並びの一部を見なかったことにして、特定の並びに頼りすぎないようにする
        let drop = (config.drop * 1000.0) as u64;
        let keep = |i: &usize| {
            let mut rng = Rng::new(seed ^ ((*i as u64) << 20));
            self.bags[*i].iter().filter(|_| rng.bits() % 1000 >= drop).copied().collect()
        };
        let kept: Vec<Bag> = sitting.par_iter().map(keep).collect();
        let [ask, say] =
            [&net.ask, &net.say].map(|t| kept.par_iter().map(|b| net.lean(t, b)).collect::<Vec<Vec<f32>>>());
        let join = |(b, when): (&Vec<usize>, &usize)| net.join(b.iter().map(|i| &ask[seat(*i)][..]), *when);
        let asked: Vec<Vec<f32>> = backs.par_iter().zip(&whens).map(join).collect();
        let real: Vec<usize> = asks.iter().map(|a| seat(a.replies[0])).collect();
        // 場面ごとの、候補の点を上げたい量。最後の並びは、組の中のほかの場面の本物の返事に対するもの
        let push = |k: usize| {
            let (a, u) = (&asks[k], &asked[k]);
            let scores: Vec<f32> = a.replies.iter().map(|i| dot(u, &say[seat(*i)])).collect();
            let mut push = vec![0.0; scores.len()];
            for group in &a.groups {
                let own: Vec<usize> = [0].into_iter().chain(group.clone()).collect();
                let p = chances(&own.iter().map(|i| scores[*i]).collect::<Vec<_>>());
                own.iter().zip(p).for_each(|(i, p)| push[*i] += if *i == 0 { 1.0 - p } else { -p });
            }
            let p = chances(&real.iter().map(|r| dot(u, &say[*r])).collect::<Vec<_>>());
            let mates = p.iter().enumerate().map(|(j, p)| config.mates * (f32::from(j == k) - p)).collect();
            (push, mates)
        };
        let (push, mates): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (0..asks.len()).into_par_iter().map(push).unzip();
        // 場面ごとの、会話の向きを動かす量
        let turn = |k: usize| {
            let mut du = vec![0.0; wide];
            asks[k].replies.iter().zip(&push[k]).for_each(|(i, p)| add(&mut du, &say[seat(*i)], *p));
            real.iter().zip(&mates[k]).for_each(|(r, p)| add(&mut du, &say[*r], *p));
            du
        };
        let turns: Vec<Vec<f32>> = (0..asks.len()).into_par_iter().map(turn).collect();
        // 席ごとの、発言の向きを動かす量（聞く側・返す側）と、門を動かす量
        let mut moves = [0, 1].map(|_| vec![vec![0.0f32; wide]; sitting.len()]);
        let mut gate = vec![0.0f32; net.gate.len()];
        for (k, a) in asks.iter().enumerate() {
            a.replies.iter().zip(&push[k]).for_each(|(i, p)| add(&mut moves[1][seat(*i)], &asked[k], *p));
            for (at, i) in backs[k].iter().enumerate() {
                let (s, g) = (seat(*i), at * wide);
                for d in 0..wide {
                    moves[0][s][d] += turns[k][d] * net.gate[g + d];
                    gate[g + d] += turns[k][d] * ask[s][d];
                }
            }
            add(&mut gate[(BACK + whens[k]) * wide..][..wide], &turns[k], 1.0);
        }
        let own = |j: usize| {
            let mut dv = vec![0.0; wide];
            asked.iter().zip(&mates).for_each(|(u, m)| add(&mut dv, u, m[j]));
            dv
        };
        let own: Vec<Vec<f32>> = (0..asks.len()).into_par_iter().map(own).collect();
        real.iter().zip(&own).for_each(|(r, dv)| add(&mut moves[1][*r], dv, 1.0));
        // 並びの向きを直す。区画に分けて同時に進め、どの区画でも席の順に足すので、丸めは変わらない
        let part = net.rows.len().div_ceil(PARTS).max(1);
        for (side, table) in [&mut net.ask, &mut net.say].into_iter().enumerate() {
            let squares = self.square[side].par_chunks_mut(part * wide);
            let work = table.par_chunks_mut(part * wide).zip(squares).zip(self.slope[side].par_iter_mut());
            work.enumerate().for_each(|(k, ((table, square), slope))| {
                let mut touched: Vec<usize> = vec![];
                for (bag, m) in kept.iter().zip(&moves[side]) {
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
