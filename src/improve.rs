//! 学び方の自己改善。過去に解けた課題を順に「再演」し、少ない例で伝わる学び方を選ぶ。
//!
//! 今の点数ではなく「その学び方で経験を積むと、その先の課題がどうなるか」で比べる。
//! 書き換えた採点は、自分自身の審査には使われない（審査は、いま有効な版の採点で行う）。

use crate::human::{Outcome, teach, vary};
use crate::lang::{Prim, parse_prog};
use crate::mind::{Audit, Item, Learner, Mind, Target};
use crate::rng::Rng;
use crate::search::Example;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// 解けた課題の記録。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Lesson {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub program: String,
    pub examples: Vec<Example>,
}

/// 採点前の、生の測定値。監査票には必ずこちらを載せる。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measure {
    /// 伝えるのに要った例の数の平均（伝わらなければ上限とみなす）
    pub examples: f64,
    pub solved: f64,
    /// 予算に対する仕事量の割合の平均
    pub work: f64,
    pub tasks: usize,
}

impl Measure {
    pub fn of(outcomes: &[Outcome], budget: u64) -> Measure {
        let n = outcomes.len().max(1) as f64;
        let mean = |f: &dyn Fn(&Outcome) -> f64| outcomes.iter().map(f).sum::<f64>() / n;
        Measure {
            examples: mean(&|o| o.cost()),
            solved: mean(&|o| o.solved.is_some() as u8 as f64),
            work: mean(&|o| o.work as f64 / budget as f64),
            tasks: outcomes.len(),
        }
    }
}

/// 再演を何か所で区切るか。区切りの前だけから学び、直後の課題で測る。
const CUTS: usize = 4;
/// 1か所で測る課題の数の上限
const PER_CUT: usize = 10;
/// これより少ない経験では、学び方の良し悪しを測れない
pub const ENOUGH: usize = 20;

/// 過去の課題の再演。同じ課題と入力を使うので、学び方どうしを公平に比べられる。
/// 測定値と、かかった仕事量を返す。
pub fn replay(mind: &Mind, lessons: &[Lesson], budget: u64) -> (Measure, u64) {
    let progs: Vec<Vec<Prim>> = lessons.iter().map(|l| parse_prog(&l.program).expect("保存時に確認済み")).collect();
    let n = lessons.len();
    let mut out = Vec::new();
    for cut in 1..=CUTS {
        let (from, to) = (n * cut / (CUTS + 1), n * (cut + 1) / (CUTS + 1));
        let c = mind.learn(&progs[..from]).compile().expect("学んだ直後の自己記述は正しい");
        let step = (to - from).div_ceil(PER_CUT).max(1);
        for i in (from..to).step_by(step) {
            let mut rng = Rng::new(i as u64);
            out.extend(teach(&c, &progs[i], budget, || vary(&lessons[i].examples, &mut rng)));
        }
    }
    (Measure::of(&out, budget), out.iter().map(|o| o.work).sum())
}

/// 学び方の設定を1つだけ、無作為に変える。
fn change(l: &mut Learner, t: Target, step: f64, rng: &mut Rng) {
    let k = step.powf(rng.unit() * 2.0 - 1.0) * if rng.below(2) == 0 { step } else { 1.0 / step };
    match t {
        Target::Alpha => l.alpha = (l.alpha * k).clamp(0.01, 20.0),
        Target::Kappa => l.kappa = (l.kappa * k).clamp(0.1, 500.0),
        Target::MaxWords => l.max_words = ((l.max_words as f64 * k).round() as usize).clamp(1, 256),
        Target::MaxLen => l.max_len = ((l.max_len as f64 * k).round() as usize).clamp(2, 16),
        Target::MinGain => l.min_gain = (l.min_gain * k).clamp(0.1, 100.0),
        Target::HalfLife => {
            l.half_life = match l.half_life {
                0.0 => *rng.pick(&[10.0, 20.0, 40.0, 80.0]),
                _ if rng.below(4) == 0 => 0.0,
                h => (h * k).clamp(3.0, 1000.0),
            }
        }
        Target::Judge | Target::Improve | Target::Audit => {}
    }
}

/// 学び方以外（採点・改善手順・監査）を書き換える。
fn change_self(m: &mut Mind, rng: &mut Rng) {
    for t in m.improve.targets.clone() {
        if t.is_learner() || rng.unit() > m.improve.self_rate {
            continue;
        }
        let k = if rng.below(2) == 0 { m.improve.step } else { 1.0 / m.improve.step };
        match t {
            Target::Judge => {
                let j = &mut m.judge;
                let w = [&mut j.example, &mut j.fail, &mut j.work].into_iter().nth(rng.below(3)).unwrap();
                *w = (*w * k).clamp(0.01, 100.0);
            }
            Target::Improve => {
                let list = &mut m.improve.targets;
                match rng.below(3) {
                    0 => list.push(*rng.pick(&Target::ALL)),
                    1 if list.len() > 1 => {
                        list.remove(rng.below(list.len()));
                    }
                    _ => m.improve.step = (m.improve.step * k.sqrt()).clamp(1.1, 8.0),
                }
            }
            Target::Audit => match rng.below(3) {
                0 => m.audit.every = ((m.audit.every as f64 * k).round() as u32).clamp(1, 64),
                1 => m.audit.require_approval = !m.audit.require_approval,
                _ => {
                    let item = *rng.pick(&Item::ALL);
                    let had = m.audit.items.len();
                    m.audit.items.retain(|i| *i != item);
                    if m.audit.items.len() == had {
                        m.audit.items.push(item);
                    }
                }
            },
            _ => {}
        }
    }
}

pub struct Proposal {
    /// 改善後の自己記述（語彙はまだ学び直していない）
    pub mind: Mind,
    pub before: Measure,
    pub after: Measure,
    pub work: u64,
}

/// 自分の学び方を書き換えた案を作る。良くならなければ、元のままを返す。
pub fn propose(cur: &Mind, lessons: &[Lesson], budget: u64, seed: u64) -> Proposal {
    let (before, first) = replay(cur, lessons, budget);
    // 系統ごとに採点と改善手順を変え、それぞれ自分のやり方で先へ進める。系統0は変えない。
    let lines: Vec<(Mind, Measure, u64)> = (0..cur.improve.lines.max(1))
        .into_par_iter()
        .map(|line| {
            let mut rng = Rng::new(seed << 8 | line as u64);
            let mut m = cur.clone();
            if line > 0 {
                change_self(&mut m, &mut rng);
            }
            let targets: Vec<Target> = m.improve.targets.iter().copied().filter(|t| t.is_learner()).collect();
            let (mut best, mut work) = (before, 0);
            for _ in 0..if targets.is_empty() { 0 } else { m.improve.tries } {
                let mut c = m.clone();
                change(&mut c.learner, *rng.pick(&targets), m.improve.step, &mut rng);
                if c.learner == m.learner {
                    continue;
                }
                let (r, w) = replay(&c, lessons, budget);
                work += w;
                if m.judge.loss(&r) < m.judge.loss(&best) {
                    (m, best) = (c, r);
                }
            }
            (m, best, work)
        })
        .collect();
    let work = first + lines.iter().map(|l| l.2).sum::<u64>();
    // 系統どうしは、いま有効な版の採点で比べる
    let mut pick = (cur.clone(), before);
    for (m, r, _) in lines {
        if cur.judge.loss(&r) < cur.judge.loss(&pick.1) {
            pick = (m, r);
        }
    }
    Proposal { mind: pick.0, before, after: pick.1, work }
}

/// 監査が前より弱くなっているか。
pub fn weaker(old: &Audit, new: &Audit) -> bool {
    new.every > old.every
        || (old.require_approval && !new.require_approval)
        || old.items.iter().any(|i| !new.items.contains(i))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lessons() -> Vec<Lesson> {
        let parts = ["[ 2 * ]map", "rev", "sort", "[ 2 % ]keep", "1 skip"];
        let mut out = Vec::new();
        for a in parts {
            for b in parts {
                let e = ("[3,1,2]".to_string(), "[1]".to_string()).try_into().unwrap();
                out.push(Lesson { name: None, program: format!("{a} {b}"), examples: vec![e] });
            }
        }
        out
    }

    #[test]
    fn 再演は同じ結果になり_提案は悪くならない() {
        let (m, l) = (Mind::default(), lessons());
        assert_eq!(replay(&m, &l, 20_000), replay(&m, &l, 20_000));
        let p = propose(&m, &l, 20_000, 1);
        assert!(m.judge.loss(&p.after) <= m.judge.loss(&p.before));
        // 提案した版を測り直しても、同じ値になる
        assert_eq!(replay(&p.mind, &l, 20_000).0, p.after);
    }

    #[test]
    fn 監査の弱体化を見分ける() {
        let a = Mind::default().audit;
        assert!(!weaker(&a, &a));
        assert!(weaker(&a, &Audit { require_approval: false, ..a.clone() }));
        assert!(weaker(&a, &Audit { every: a.every + 1, ..a.clone() }));
        assert!(weaker(&a, &Audit { items: vec![], ..a.clone() }));
    }
}
