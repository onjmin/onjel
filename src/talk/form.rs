//! 内部の形。場面を「こう返されやすい話」という印の集まりで表す。
//!
//! 印は、似た場面で使われる文のまとまり。何人もが使った文を、記録の場面での呼ばれ方が似ているものどうしでまとめて作る。
//! 名前は、まとまりの中でいちばん多くの人が使った、中心に近い文。人が読んで確かめられる。

use super::lines::Line;
use super::net::dot;
use crate::rng::Rng;
use rayon::prelude::*;

/// 1つの場面に付ける印の数
pub const MARKS: usize = 20;
/// まとまりを作るときに見る場面の数と、直す回数
const VIEWS: usize = 800;
const ROUNDS: usize = 20;

/// ふだんの呼ばれ方。記録の場面での、点の平均とばらつき
#[derive(Clone, Copy, Debug)]
pub struct Usual {
    pub mean: f32,
    pub spread: f32,
}

impl Usual {
    pub fn of(scores: &[f32]) -> Usual {
        let n = scores.len().max(1) as f32;
        let mean = scores.iter().sum::<f32>() / n;
        let spread = (scores.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n).sqrt().max(1e-3);
        Usual { mean, spread }
    }

    pub fn call(&self, score: f32) -> f32 {
        (score - self.mean) / self.spread
    }
}

pub struct Mark {
    pub name: String,
    pub lean: Vec<f32>,
    pub usual: Usual,
    /// 記録の場面に、この印が付く割合
    pub share: f32,
    /// 記録の返事で、この印の文が使われた割合と、使った後に返事が終わった割合
    pub used: f32,
    pub ends: f32,
}

pub struct Form {
    pub marks: Vec<Mark>,
}

pub fn unit(mut v: Vec<f32>) -> Vec<f32> {
    let size = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    v.iter_mut().for_each(|x| *x /= size);
    v
}

/// 似た場面で使われる文をまとめる。`asked` は記録の場面の向き、`leans` は文ごとの向き。文ごとのまとまりの番号と、
/// まとまりの名前を返す
pub fn group(
    lines: &[Line],
    leans: &[Vec<f32>],
    asked: &[Vec<f32>],
    count: usize,
    seed: u64,
) -> (Vec<usize>, Vec<String>) {
    let views = &asked[..asked.len().min(VIEWS)];
    let view = |v: &Vec<f32>| {
        let scores: Vec<f32> = views.iter().map(|a| dot(a, v)).collect();
        let u = Usual::of(&scores);
        unit(scores.into_iter().map(|s| u.call(s)).collect())
    };
    let seen: Vec<Vec<f32>> = leans.par_iter().map(view).collect();
    // 種は、多くの人が使った文から選ぶ。穴のある文は、できたまとまりに後から入れる
    let whole: Vec<usize> = (0..lines.len()).filter(|i| !lines[*i].open()).collect();
    let total: usize = whole.iter().map(|i| lines[*i].people).sum();
    let mut rng = Rng::new(seed ^ 0x666f726d);
    let mut seeds: Vec<usize> = vec![];
    while seeds.len() < count.min(whole.len()) {
        let mut at = rng.below(total);
        for i in &whole {
            if at < lines[*i].people {
                if !seeds.contains(i) {
                    seeds.push(*i);
                }
                break;
            }
            at -= lines[*i].people;
        }
    }
    let mut centers: Vec<Vec<f32>> = seeds.iter().map(|i| seen[*i].clone()).collect();
    let near = |v: &Vec<f32>, centers: &[Vec<f32>]| {
        let scores = centers.iter().map(|c| dot(v, c)).enumerate();
        scores.fold((0, f32::MIN), |a, b| if b.1 > a.1 { b } else { a })
    };
    for _ in 0..ROUNDS {
        let own: Vec<usize> = whole.par_iter().map(|i| near(&seen[*i], &centers).0).collect();
        let center = |k: usize| {
            let mut c = vec![0.0; views.len()];
            for (i, _) in whole.iter().zip(&own).filter(|x| *x.1 == k) {
                let w = (lines[*i].people as f32).sqrt();
                c.iter_mut().zip(&seen[*i]).for_each(|(a, b)| *a += w * b);
            }
            unit(c)
        };
        let new: Vec<Vec<f32>> = (0..centers.len()).into_par_iter().map(center).collect();
        // 空になったまとまりは、前の中心のままにする
        centers.iter_mut().zip(new).filter(|x| x.1.iter().any(|x| *x != 0.0)).for_each(|(c, n)| *c = n);
    }
    let own: Vec<(usize, f32)> = seen.par_iter().map(|v| near(v, &centers)).collect();
    let name = |k: usize| {
        let fit = |i: &usize| lines[*i].people as f32 * own[*i].1.max(0.0).powi(2);
        let best = whole.iter().copied().filter(|i| own[*i].0 == k).max_by(|a, b| fit(a).total_cmp(&fit(b)));
        best.map_or(String::new(), |i| lines[i].text.clone())
    };
    let names = (0..centers.len()).map(name).collect();
    (own.into_iter().map(|x| x.0).collect(), names)
}

impl Form {
    /// まとまりごとに、向きと、記録の場面での付きやすさを出す
    pub fn new(lines: &[Line], leans: &[Vec<f32>], own: &[usize], names: &[String], asked: &[Vec<f32>]) -> Form {
        let total: usize = lines.iter().filter(|l| !l.open()).map(|l| l.uses).sum();
        let mark = |k: usize| {
            let mine: Vec<usize> = (0..lines.len()).filter(|i| own[*i] == k && !lines[*i].open()).collect();
            let weight = mine.iter().map(|i| lines[*i].people as f32).sum::<f32>().max(1.0);
            let mut lean = vec![0.0; asked[0].len()];
            for i in &mine {
                let w = lines[*i].people as f32 / weight;
                lean.iter_mut().zip(&leans[*i]).for_each(|(a, b)| *a += w * b);
            }
            let uses: usize = mine.iter().map(|i| lines[*i].uses).sum();
            let ends: usize = mine.iter().map(|i| lines[*i].ends).sum();
            Mark {
                name: names[k].clone(),
                usual: Usual::of(&asked.iter().map(|a| dot(a, &lean)).collect::<Vec<_>>()),
                lean,
                share: 0.0,
                used: (uses as f32 + 1.0) / (total + names.len()) as f32,
                ends: (ends as f32 + 1.0) / (uses as f32 + 2.0),
            }
        };
        let mut form = Form { marks: (0..names.len()).into_par_iter().map(mark).collect() };
        // どの場面にも `MARKS` 個ずつ付くので、割合の平均は MARKS ÷ 印の数
        let mut count = vec![1.0f32; form.marks.len()];
        let all: Vec<Vec<usize>> = asked.par_iter().map(|a| form.strong(&form.calls(a))).collect();
        all.iter().flatten().for_each(|k| count[*k] += 1.0);
        form.marks.iter_mut().zip(count).for_each(|(m, n)| m.share = n / (asked.len() as f32 + 2.0));
        form
    }

    /// 場面での、印ごとの呼ばれやすさ。ふだんとの差を、ばらつきで割ったもの
    pub fn calls(&self, asked: &[f32]) -> Vec<f32> {
        self.marks.iter().map(|m| m.usual.call(dot(asked, &m.lean))).collect()
    }

    /// 強く呼ばれている印を、強い順に
    pub fn strong(&self, calls: &[f32]) -> Vec<usize> {
        let mut order: Vec<usize> = (0..calls.len()).collect();
        order.sort_by(|a, b| calls[*b].total_cmp(&calls[*a]).then(a.cmp(b)));
        order.truncate(MARKS);
        order
    }
}
