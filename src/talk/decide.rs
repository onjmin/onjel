//! 何を言うかを決める。
//!
//! 人に直されたら、その場面に付いていた印を数え、「この印が付いていたら、こう返す」という点の表（規則）を作る。
//! 印には名前があるので、何が決め手になるかを人が読んで確かめられる。

use super::form::{Form, Usual, unit};
use super::net::dot;
use rayon::prelude::*;

/// 例が少ないうちは、印の付きやすさを、記録の場面での割合に寄せておく強さ
const CALM: f32 = 4.0;

/// 読んだ場面
#[derive(Clone)]
pub struct Scene {
    /// 場面の向き
    pub asked: Vec<f32>,
    /// 印ごとの呼ばれやすさと、付いた印
    pub calls: Vec<f32>,
    pub marks: Vec<usize>,
}

/// 直された例から作った規則
pub struct Rule {
    /// 印ごとの点。その印が付いた場面で足す
    pub points: Vec<f32>,
    /// 教わった場面での、印ごとの呼ばれやすさの平均
    strong: Vec<f32>,
    /// 教わった返事の文の向きと、教わった場面の向き。場面の向きは、ふだんの場面（`mean`）との違いで見る
    lean: Vec<f32>,
    near: Vec<f32>,
    mean: Vec<f32>,
    /// 見ることごとの、記録の場面でのふだんの値と、重さ。印の点の和、文の呼ばれやすさ、教わった場面との近さ
    usual: [Usual; 3],
    weight: [f32; 3],
}

/// ふだんの場面との違いの向き
fn apart(asked: &[f32], mean: &[f32]) -> Vec<f32> {
    unit(asked.iter().zip(mean).map(|(a, m)| a - m).collect())
}

impl Rule {
    /// `lessons` は、直された場面と、そこで言うべきだった文の向き。`views` は記録の場面
    pub fn new(form: &Form, lessons: &[(&Scene, &Vec<f32>)], views: &[Scene], weight: [f32; 3]) -> Rule {
        let n = lessons.len() as f32;
        let mut count = vec![0.0f32; form.marks.len()];
        lessons.iter().flat_map(|l| &l.0.marks).for_each(|k| count[*k] += 1.0);
        let point = |(m, c): (&super::form::Mark, f32)| {
            let q = (c + CALM * m.share) / (n + CALM);
            (q / m.share).ln() - ((1.0 - q) / (1.0 - m.share)).ln()
        };
        let points: Vec<f32> = form.marks.iter().zip(count).map(point).collect();
        let mut lean = vec![0.0; lessons[0].1.len()];
        lessons.iter().for_each(|l| lean.iter_mut().zip(l.1).for_each(|(a, b)| *a += b / n));
        let count = views.len() as f32;
        let mean: Vec<f32> = (0..lean.len()).map(|i| views.iter().map(|v| v.asked[i]).sum::<f32>() / count).collect();
        let mut near = vec![0.0; lean.len()];
        lessons.iter().for_each(|l| near.iter_mut().zip(apart(&l.0.asked, &mean)).for_each(|(a, b)| *a += b));
        let strong = (0..points.len()).map(|k| lessons.iter().map(|l| l.0.calls[k]).sum::<f32>() / n).collect();
        let none = Usual { mean: 0.0, spread: 1.0 };
        let mut rule = Rule { points, strong, lean, near: unit(near), mean, usual: [none; 3], weight };
        let looks: Vec<[f32; 3]> = views.par_iter().map(|v| rule.looks(v)).collect();
        rule.usual = [0, 1, 2].map(|i| Usual::of(&looks.iter().map(|l| l[i]).collect::<Vec<_>>()));
        rule
    }

    pub fn looks(&self, scene: &Scene) -> [f32; 3] {
        let marks = scene.marks.iter().map(|k| self.points[*k]).sum();
        [marks, dot(&scene.asked, &self.lean), dot(&apart(&scene.asked, &self.mean), &self.near)]
    }

    /// その場面で、どのくらい使うべきか
    pub fn score(&self, scene: &Scene) -> f32 {
        let looks = self.looks(scene);
        (0..3).map(|i| self.weight[i] * self.usual[i].call(looks[i])).sum()
    }

    /// 決め手になる印と点。点が高く、教わった場面で強く読み取れた順に
    pub fn key(&self) -> Vec<(usize, f32)> {
        self.order(|k| self.points[k] * self.strong[k])
    }

    /// その場面での決め手。点が高く、そこで強く読み取れた順に
    pub fn why(&self, scene: &Scene) -> Vec<(usize, f32)> {
        let mut out = self.order(|k| self.points[k] * scene.calls[k]);
        out.retain(|x| scene.marks.contains(&x.0) && x.1 > 0.0);
        out
    }

    fn order(&self, by: impl Fn(usize) -> f32) -> Vec<(usize, f32)> {
        let mut out: Vec<(usize, f32)> = self.points.iter().copied().enumerate().collect();
        out.sort_by(|a, b| by(b.0).total_cmp(&by(a.0)).then(a.0.cmp(&b.0)));
        out
    }
}
