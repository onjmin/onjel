//! 文を選ぶときの、点の重み。手では決めず、開発用の対話で人が実際に言った文が、いちばん選ばれやすくなる値を求める。

use super::text::{asks, bare, dig, sentences};
use super::voice::{Voice, ask};
use rayon::prelude::*;
use std::collections::HashMap;

/// 文を選ぶときに見ること。返し方（印）の、その場面での呼ばれやすさ、文の呼ばれやすさ、返事の何文目に来やすいか、
/// 相手の言葉のくり返されやすさ、穴があるか、返し方のふだんの使われやすさ、使った人の多さ、質問への返事に来やすいか
pub const LOOKS: usize = 8;

#[derive(Clone, Debug)]
pub struct Weigh {
    pub looks: [f32; LOOKS],
    /// 次の文がこれ以上呼ばれているときだけ、もう1文続ける
    pub more: f32,
    /// 教わった返し方を使う場面の広さ。記録の場面のうち、規則の点が上からこの割合に入るほど当てはまるときに使う。
    /// 広げると、似た場面でも使えるようになるが、余計な場面でも使ってしまう（開発用の問題で測って決めた）
    pub share: f32,
    /// 教わった返し方を使うかを決めるときの、見ることの重さ。印の点、教わった文の呼ばれやすさ、教わった場面との近さ
    pub rule: [f32; 3],
}

impl Default for Weigh {
    fn default() -> Self {
        // `looks` は `onjel experiment talk-weigh` で求めた。`more` は、返事を読んで決めた
        Weigh { looks: [1.14, 0.86, 0.48, 0.71, 0.35, 0.45, 0.41, 0.44], more: 3.4, share: 0.01, rule: [0.4, 2.0, 1.0] }
    }
}

/// 求めた重みと、場面の数、本物の対数の見込み・1位・5位までの割合
pub struct Fit<const N: usize> {
    pub weights: [f64; N],
    pub scenes: usize,
    pub log: f64,
    pub first: f64,
    pub fifth: f64,
}

/// 場面ごとの、数える重さと、本物の番号と、候補ごとの見ること
type Choice<const N: usize> = (f64, usize, Vec<[f64; N]>);

/// 本物がいちばん選ばれやすくなる重みを求める（条件付きロジットを、ニュートン法で）
fn climb<const N: usize>(all: &[Choice<N>]) -> Fit<N> {
    let mut w = [0.0f64; N];
    let mut out = Fit { weights: w, scenes: all.len(), log: 0.0, first: 0.0, fifth: 0.0 };
    let mut before = (f64::MIN, w);
    for _ in 0..30 {
        let one = |(heavy, at, some): &Choice<N>| {
            let s: Vec<f64> = some.iter().map(|x| x.iter().zip(&w).map(|(a, b)| a * b).sum()).collect();
            let max = s.iter().copied().fold(f64::MIN, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - max).exp()).collect();
            let sum: f64 = e.iter().sum();
            let (mut mean, mut square) = ([0.0; N], [[0.0; N]; N]);
            for (x, p) in some.iter().zip(&e) {
                for a in 0..N {
                    mean[a] += p / sum * x[a];
                    (0..=a).for_each(|b| square[a][b] += p / sum * x[a] * x[b]);
                }
            }
            (0..N).for_each(|a| (0..=a).for_each(|b| square[a][b] = heavy * (square[a][b] - mean[a] * mean[b])));
            let slope: [f64; N] = std::array::from_fn(|a| heavy * (some[*at][a] - mean[a]));
            (heavy * (s[*at] - max - sum.ln()), s.iter().filter(|x| **x > s[*at]).count(), slope, square)
        };
        let each: Vec<_> = all.par_iter().map(one).collect();
        // 行き過ぎて見込みが下がったら、半分戻る
        let sum = each.iter().map(|x| x.0).sum::<f64>() - 0.05 * w.iter().map(|x| x * x).sum::<f64>();
        if sum < before.0 {
            w = std::array::from_fn(|a| (w[a] + before.1[a]) / 2.0);
            continue;
        }
        before = (sum, w);
        let share = |n: usize| each.iter().filter(|x| x.1 < n).count() as f64 / each.len().max(1) as f64;
        out.log = each.iter().map(|x| x.0).sum::<f64>() / each.len().max(1) as f64;
        (out.first, out.fifth) = (share(1), share(5));
        // 0 から離れすぎないように、少しだけ引き戻す
        let mut slope: [f64; N] = std::array::from_fn(|a| each.iter().map(|x| x.2[a]).sum::<f64>() - 0.1 * w[a]);
        let mut square = [[0.0; N]; N];
        for a in 0..N {
            for b in 0..=a {
                square[a][b] = each.iter().map(|x| x.3[a][b]).sum::<f64>() + if a == b { 0.1 } else { 0.0 };
                square[b][a] = square[a][b];
            }
        }
        // 傾きが0になるところへ動かす（連立方程式を消去法で解く）
        for a in 0..N {
            let own = square[a];
            for b in (0..N).filter(|b| *b != a) {
                let by = square[b][a] / own[a];
                (0..N).for_each(|c| square[b][c] -= by * own[c]);
                slope[b] -= by * slope[a];
            }
        }
        (0..N).for_each(|a| w[a] += slope[a] / square[a][a]);
    }
    out.weights = before.1;
    out
}

/// `some` は、直前までの発言と、本物の返事。持ち合わせにある文を言った場面だけを使う
pub fn fit(voice: &Voice, some: &[(Vec<String>, String)]) -> Fit<LOOKS> {
    let known: HashMap<String, usize> = (0..voice.lines.len()).map(|i| (bare(&voice.lines[i].text), i)).collect();
    let said = |before: &[String]| before.last().cloned().unwrap_or_default();
    let find = |before: &[String], s: &String| {
        let holed = |w: &String| known.get(&bare(&dig(s, w)?)).copied();
        known.get(&bare(s)).copied().or_else(|| voice.words.find(&said(before)).iter().find_map(holed))
    };
    let choices = |(before, real): &(Vec<String>, String)| {
        let all = sentences(real);
        let words = voice.words.told(&said(before));
        let choice = |k: usize| {
            let truth = find(before, &all[k])?;
            let scene = voice.read(before, &all[..k]);
            let look = |i| voice.look(&scene, &words, k == 0, asks(&said(before)), i).map(|x| (i, x.1.map(f64::from)));
            let some: Vec<(usize, [f64; LOOKS])> = (0..voice.lines.len()).filter_map(look).collect();
            // 「そうなんですね」のような、どこでも使える文ばかりに合わせないように、珍しい文ほど重く数える
            let heavy = 1.0 / voice.lines[truth].people as f64;
            Some((heavy, some.iter().position(|x| x.0 == truth)?, some.into_iter().map(|x| x.1).collect()))
        };
        (0..all.len().min(2)).filter_map(choice).collect::<Vec<Choice<LOOKS>>>()
    };
    let own = |(before, real): &(Vec<String>, String)| {
        let all = sentences(real);
        let used = (0..all.len().min(2)).filter(|k| find(before, &all[*k]).is_some());
        used.map(|k| ask(before, &all[..k])).collect::<Vec<_>>()
    };
    voice.ahead(&some.iter().flat_map(own).collect::<Vec<_>>());
    let lines: Vec<Choice<LOOKS>> = some.par_iter().flat_map_iter(choices).collect();
    climb(&lines)
}
