//! 借りた LLM が読んだ意味の向きを、onjel の内部の向きに直す対応。
//!
//! LLM の向きは、そのままでは「どう返すか」につながらない（返し方18種の試験で、網だけより悪い）。記録の場面で、
//! 人が次に何と言ったかから、onjel が対応を学ぶ。数千の場面で足りる。

use super::net::dot;
use rayon::prelude::*;

/// 対応を控えめにする強さと、分けて学ぶ組の数
const CALM: f64 = 10.0;
const FOLDS: usize = 4;

/// 数の並びを行ごとに持つ表
type Table = Vec<Vec<f32>>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sense {
    /// LLM の向きの、ふだんの値とばらつきの逆数
    pub mean: Vec<f32>,
    pub rate: Vec<f32>,
    /// LLM の向き1つごとの、onjel の向きへの足し方
    pub map: Table,
}

fn mean(rows: &[&Vec<f32>]) -> Vec<f32> {
    let n = rows.len().max(1) as f64;
    (0..rows[0].len()).into_par_iter().map(|i| (rows.iter().map(|r| f64::from(r[i])).sum::<f64>() / n) as f32).collect()
}

/// 端数も合わせた、数の並びどうしの積
fn inner(a: &[f32], b: &[f32]) -> f32 {
    let whole = a.len() / 8 * 8;
    dot(&a[..whole], &b[..whole]) + a[whole..].iter().zip(&b[whole..]).map(|(a, b)| a * b).sum::<f32>()
}

/// 列どうしの積の表に、`calm` を対角に足して、`right` を解く（コレスキー分解）
fn solve(columns: &Table, calm: f64, right: Table) -> Table {
    let n = columns.len();
    let line = |i: usize| -> Vec<f64> { (0..=i).map(|j| f64::from(inner(&columns[i], &columns[j]))).collect() };
    let mut a: Vec<Vec<f64>> = (0..n).into_par_iter().map(line).collect();
    a.iter_mut().enumerate().for_each(|(i, r)| r[i] += calm);
    let product = |a: &[f64], b: &[f64]| {
        let mut s = [0.0; 8];
        a.chunks(8).zip(b.chunks(8)).for_each(|(a, b)| a.iter().zip(b).zip(&mut s).for_each(|((a, b), s)| *s += a * b));
        s.iter().sum::<f64>()
    };
    for j in 0..n {
        let (done, rest) = a.split_at_mut(j + 1);
        let own = &mut done[j];
        let size = (own[j] - product(&own[..j], &own[..j])).max(1e-12).sqrt();
        own[j] = size;
        let own = &done[j];
        rest.par_iter_mut().with_min_len(64).for_each(|r| r[j] = (r[j] - product(&r[..j], &own[..j])) / size);
    }
    // 下と上の三角を順に解く
    let wide = right[0].len();
    let one = |k: usize| {
        let mut x: Vec<f64> = right.iter().map(|r| f64::from(r[k])).collect();
        for i in 0..n {
            x[i] = (x[i] - product(&a[i][..i], &x[..i])) / a[i][i];
        }
        for i in (0..n).rev() {
            x[i] /= a[i][i];
            let by = x[i];
            x[..i].iter_mut().zip(&a[i]).for_each(|(x, a)| *x -= by * a);
        }
        x
    };
    let all: Vec<Vec<f64>> = (0..wide).into_par_iter().map(one).collect();
    (0..n).map(|i| all.iter().map(|x| x[i] as f32).collect()).collect()
}

fn turn(rows: &Table) -> Table {
    (0..rows[0].len()).into_par_iter().map(|i| rows.iter().map(|r| r[i]).collect()).collect()
}

impl Sense {
    /// `felt` は場面ごとの LLM の向き、`says` はそこで人が言った文の、onjel の向き
    fn fit(felt: &[&Vec<f32>], says: &[&Vec<f32>]) -> Sense {
        let (n, usual) = (felt.len() as f64, mean(felt));
        let spread = |i: usize| (felt.iter().map(|r| f64::from(r[i] - usual[i]).powi(2)).sum::<f64>() / n).sqrt();
        let rate: Vec<f32> = (0..usual.len()).into_par_iter().map(|i| (1.0 / (spread(i) + 1e-3)) as f32).collect();
        let x: Table = (0..usual.len())
            .into_par_iter()
            .map(|i| felt.iter().map(|r| (r[i] - usual[i]) * rate[i]).collect())
            .collect();
        let center = mean(says);
        let y: Table = (0..center.len()).map(|k| says.iter().map(|r| r[k] - center[k]).collect()).collect();
        let cross = x.par_iter().map(|x| y.iter().map(|y| inner(x, y)).collect()).collect();
        let map = solve(&x, CALM * n, cross);
        // よく使われる向きばかりにならないように、文の向きの散らばり方で割る
        let most = y.iter().map(|y| f64::from(inner(y, y))).fold(0.0, f64::max);
        Sense { mean: usual, rate, map: turn(&solve(&y, 1e-3 * most, turn(&map))) }.scaled(n as f32)
    }

    fn scaled(mut self, by: f32) -> Sense {
        self.map.iter_mut().flatten().for_each(|x| *x *= by);
        self
    }

    /// onjel の向きに直す
    pub fn place(&self, felt: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; self.map[0].len()];
        for ((f, m), (r, row)) in felt.iter().zip(&self.mean).zip(self.rate.iter().zip(&self.map)) {
            let by = (f - m) * r;
            out.iter_mut().zip(row).for_each(|(o, x)| *o += by * x);
        }
        out
    }

    /// 対応を学ぶ。`own` は、同じ場面を onjel の網が読んだ向きで、これと同じ強さに揃える。記録の場面を直した向きも返す。
    /// それは、その場面を除いて学んだ対応で出す。覚えた場面では強く出すぎて、ふだんの値の目安にならない
    pub fn learn(felt: &Table, says: &Table, own: &Table) -> (Sense, Table) {
        let pick = |own: bool, fold: usize| (0..felt.len()).filter(move |i| (i % FOLDS == fold) == own);
        let mut seen: Table = vec![vec![]; felt.len()];
        for fold in 0..FOLDS {
            let some: (Vec<&Vec<f32>>, Vec<&Vec<f32>>) = pick(false, fold).map(|i| (&felt[i], &says[i])).unzip();
            let sense = Sense::fit(&some.0, &some.1);
            pick(true, fold).for_each(|i| seen[i] = sense.place(&felt[i]));
        }
        let strong = |t: &Table| {
            let usual = mean(&t.iter().collect::<Vec<_>>());
            let far = |r: &Vec<f32>| r.iter().zip(&usual).map(|(a, m)| (a - m).powi(2)).sum::<f32>().sqrt();
            t.iter().map(far).sum::<f32>() / t.len() as f32
        };
        let by = strong(own) / strong(&seen).max(1e-9);
        seen.iter_mut().flatten().for_each(|x| *x *= by);
        (Sense::fit(&felt.iter().collect::<Vec<_>>(), &says.iter().collect::<Vec<_>>()).scaled(by), seen)
    }
}

/// 点の当てはめを控えめにする強さ。場面を分けた交差検証で決めた
const MILD: f64 = 0.3;

/// 返事がその場面に合うかを見る目。場面と返事を LLM に続けて読ませた状態から、人が付けた点を当てられるように、onjel が学ぶ
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Judge {
    pub weight: Vec<f32>,
}

impl Judge {
    /// `felt` は場面ごとの、返事を読んだ状態、`points` はその返事に人が付けた点。場面ごとの平均との差だけを当てはめる
    pub fn learn(felt: &[Table], points: &[Vec<f32>]) -> Judge {
        let all: Vec<&Vec<f32>> = felt.iter().flatten().collect();
        let usual = mean(&all);
        let spread =
            |i: usize| (all.iter().map(|r| f64::from(r[i] - usual[i]).powi(2)).sum::<f64>() / all.len() as f64).sqrt();
        let rate: Vec<f32> = (0..usual.len()).into_par_iter().map(|i| (1.0 / (spread(i) + 1e-3)) as f32).collect();
        let from_mean = |own: &mut dyn Iterator<Item = f32>| {
            let own: Vec<f32> = own.collect();
            let mean = own.iter().sum::<f32>() / own.len() as f32;
            own.into_iter().map(move |x| x - mean).collect::<Vec<f32>>()
        };
        let y: Vec<f32> = points.iter().flat_map(|p| from_mean(&mut p.iter().copied())).collect();
        let column = |i: usize| felt.iter().flat_map(|f| from_mean(&mut f.iter().map(|r| r[i] * rate[i]))).collect();
        let x: Table = (0..usual.len()).into_par_iter().map(column).collect();
        let cross = x.par_iter().map(|x| vec![inner(x, &y)]).collect();
        let w = solve(&x, MILD * usual.len() as f64, cross);
        Judge { weight: w.iter().zip(&rate).map(|(w, r)| w[0] * r).collect() }
    }

    /// 合い具合。同じ場面の返事どうしで比べる
    pub fn score(&self, felt: &[f32]) -> f32 {
        inner(&self.weight, felt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn learns_how_a_borrowed_reading_maps_to_replies() {
        let mut rng = Rng::new(3);
        let mut noise = || (rng.bits() % 2001) as f32 / 1000.0 - 1.0;
        // 借りた向き24個のうち、3番と7番だけが、返事の向きを決める
        let felt: Table = (0..400).map(|_| (0..24).map(|_| noise()).collect()).collect();
        let says: Table =
            felt.iter().map(|f| (0..8).map(|k| [f[3], -f[7]][k % 2] * (k + 1) as f32).collect()).collect();
        let (sense, seen) = Sense::learn(&felt, &says, &says);
        assert_eq!(seen.len(), 400);
        let new: Table = (0..100).map(|_| (0..24).map(|_| noise()).collect()).collect();
        // 新しい場面でも、合う返事のほうが、逆の返事より強く呼ばれる
        let fits = |f: &Vec<f32>| {
            let say: Vec<f32> = (0..8).map(|k| [f[3], -f[7]][k % 2] * (k + 1) as f32).collect();
            inner(&sense.place(f), &say) > 0.0
        };
        assert!(new.iter().filter(|f| fits(f)).count() > 95);
    }

    #[test]
    fn learns_which_replies_people_like() {
        let mut rng = Rng::new(4);
        let mut noise = || (rng.bits() % 2001) as f32 / 1000.0 - 1.0;
        // 点は、5番の向きが、同じ場面のほかの返事より高いほど高い。場面ごとの高さは、点に関係しない
        let mut scene = || {
            let base = 5.0 * noise();
            let felt: Table =
                (0..4).map(|_| (0..16).map(|i| noise() + if i == 5 { base } else { 0.0 }).collect()).collect();
            let points: Vec<f32> = felt.iter().map(|f| f[5] - base).collect();
            (felt, points)
        };
        let (felt, points): (Vec<Table>, Vec<Vec<f32>>) = (0..200).map(|_| scene()).unzip();
        let judge = Judge::learn(&felt, &points);
        let best = |v: &[f32]| (0..v.len()).max_by(|a, b| v[*a].total_cmp(&v[*b]));
        let right = |(f, p): (Table, Vec<f32>)| best(&f.iter().map(|f| judge.score(f)).collect::<Vec<_>>()) == best(&p);
        assert!((0..100).filter(|_| right(scene())).count() > 85);
    }

    #[test]
    fn solves_the_equations() {
        let columns: Table = vec![vec![2.0, 0.0, 1.0], vec![0.0, 3.0, 1.0]];
        // [[5, 1], [1, 10]] に 1 を足した対角で解く
        let x = solve(&columns, 1.0, vec![vec![7.0], vec![12.0]]);
        assert!((6.0 * x[0][0] + x[1][0] - 7.0).abs() < 1e-4 && (x[0][0] + 11.0 * x[1][0] - 12.0).abs() < 1e-4);
    }
}
