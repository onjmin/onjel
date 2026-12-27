//! 何を言うかを決める。
//!
//! 人に直されたら、その場面に付いていた印を数え、「この印が付いていたら、こう返す」という点の表（規則）を作る。
//! 印には名前があるので、何が決め手になるかを人が読んで確かめられる。

use super::form::{Form, Usual};
use super::net::dot;
use rayon::prelude::*;

/// 例が少ないうちは、印の付きやすさを、記録の場面での割合に寄せておく強さ
const CALM: f32 = 4.0;
/// 印の点に対する、教わった返事の文そのものの呼ばれやすさの重さ
const TEXT: f32 = 2.0;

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
    /// 教わった返事の文の向き
    lean: Vec<f32>,
    /// 印の点の和と、文の呼ばれやすさの、記録の場面でのふだんの値
    usual: [Usual; 2],
}

impl Rule {
    /// `lessons` は、直された場面と、そこで言うべきだった文の向き。`views` は記録の場面
    pub fn new(form: &Form, lessons: &[(&Scene, &Vec<f32>)], views: &[Scene]) -> Rule {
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
        let marks: Vec<f32> = views.par_iter().map(|v| v.marks.iter().map(|k| points[*k]).sum()).collect();
        let texts: Vec<f32> = views.par_iter().map(|v| dot(&v.asked, &lean)).collect();
        let strong = (0..points.len()).map(|k| lessons.iter().map(|l| l.0.calls[k]).sum::<f32>() / n).collect();
        Rule { points, strong, lean, usual: [Usual::of(&marks), Usual::of(&texts)] }
    }

    /// その場面で、どのくらい使うべきか
    pub fn score(&self, scene: &Scene) -> f32 {
        let marks: f32 = scene.marks.iter().map(|k| self.points[*k]).sum();
        self.usual[0].call(marks) + TEXT * self.usual[1].call(dot(&scene.asked, &self.lean))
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
