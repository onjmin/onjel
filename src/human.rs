//! 実験用の模擬の人間。本物の人間の曖昧さや気まぐれは再現していない。
//!
//! 人ごとに違う「癖」（よく使う手順の断片）を持ち、それを組み合わせた変換を
//! 思い浮かべる。系には手順を見せず、入力と出力の例だけを見せる。

use crate::lang::{Prim, State, Val, run};
use crate::rng::Rng;
use crate::search::{Compiled, Example, search};
use std::collections::HashSet;

/// 例がこの数に達しても伝わらなければ、あきらめる。
pub const GIVE_UP: usize = 10;

type Signature = Vec<Option<Val>>;

pub struct Human {
    idioms: Vec<Vec<Prim>>,
    probes: Vec<Vec<Val>>,
    /// これまでに頼んだ変換の動作。同じ動作の課題は二度出さない。
    asked: HashSet<Signature>,
}

pub fn random_input(rng: &mut Rng) -> Vec<Val> {
    let n = rng.range(2, 8);
    vec![Val::List((0..n).map(|_| rng.range(-9, 9)).collect())]
}

fn is_list(v: &Option<Val>) -> bool {
    matches!(v, Some(Val::List(_)))
}

impl Human {
    pub fn new(rng: &mut Rng, idioms: usize) -> Self {
        let mut h =
            Human { idioms: vec![], probes: (0..16).map(|_| random_input(rng)).collect(), asked: HashSet::new() };
        h.change_habits(rng, idioms);
        h
    }

    /// 癖をすべて入れ替える。
    pub fn change_habits(&mut self, rng: &mut Rng, n: usize) {
        self.idioms.clear();
        let mut known = HashSet::new();
        while self.idioms.len() < n {
            let p = self.fragment(rng);
            if let Some(sig) = self.meaningful(&p) {
                // 後ろにつなげられる、リストを返す癖を多めにする
                let chains = self.idioms.len() < n * 3 / 4;
                if (!chains || is_list(&sig[0])) && known.insert(sig) {
                    self.idioms.push(p);
                }
            }
        }
    }

    /// 型の合う素子を2〜5個、無作為につなぐ。
    fn fragment(&self, rng: &mut Rng) -> Vec<Prim> {
        let mut s = State::new(&self.probes[0]);
        let mut out = Vec::new();
        for _ in 0..rng.range(2, 5) {
            let next: Vec<(Prim, State)> = Prim::ALL.iter().filter_map(|p| Some((*p, s.step(*p)?))).collect();
            let (p, n) = rng.pick(&next).clone();
            out.push(p);
            s = n;
        }
        out
    }

    /// ほとんどの入力で動き、入力によって結果が変わり、入力そのままでもないか。
    fn meaningful(&self, prog: &[Prim]) -> Option<Signature> {
        let sig: Signature = self.probes.iter().map(|i| run(prog, i)).collect();
        let ok = sig.iter().flatten().count() >= 14
            && sig.iter().flatten().collect::<HashSet<_>>().len() >= 4
            && sig.iter().zip(&self.probes).any(|(o, i)| o.as_ref() != Some(&i[0]));
        ok.then_some(sig)
    }

    /// 癖を1〜3個つないだ、まだ頼んだことのない変換を思い浮かべる。
    pub fn think(&mut self, rng: &mut Rng) -> Vec<Prim> {
        for _ in 0..10_000 {
            let mut prog = Vec::new();
            for _ in 0..rng.range(1, 3) {
                // 前の癖ほどよく使う
                let i = rng.below(self.idioms.len()).min(rng.below(self.idioms.len()));
                prog.extend(&self.idioms[i]);
            }
            if let Some(sig) = self.meaningful(&prog) {
                if self.asked.insert(sig) {
                    return prog;
                }
            }
        }
        panic!("新しい課題を思いつきません");
    }
}

pub struct Outcome {
    /// 見せた例。解けなかった場合も、そこまでに見せた分を含む。
    pub examples: Vec<Example>,
    pub solved: Option<Vec<Prim>>,
    pub work: u64,
}

impl Outcome {
    /// 伝えるのに要った例の数。伝わらなければ上限とみなす。
    pub fn cost(&self) -> f64 {
        if self.solved.is_some() { self.examples.len() as f64 } else { GIVE_UP as f64 }
    }
}

/// 見せた例に似た、新しい入力を作る。
pub fn vary(examples: &[Example], rng: &mut Rng) -> Vec<Val> {
    let like = &rng.pick(examples).input;
    // これまでに現れた数とその近くから選ぶ
    let seen: Vec<i64> = examples
        .iter()
        .flat_map(|e| &e.input)
        .flat_map(|v| match v {
            Val::Int(n) => vec![*n],
            Val::List(xs) => xs.to_vec(),
        })
        .collect();
    let num = |rng: &mut Rng| match seen.len() {
        0 => rng.range(-9, 9),
        _ => *rng.pick(&seen) + if rng.below(2) == 0 { 0 } else { rng.range(-2, 2) },
    };
    let mut one = |v: &Val| match v {
        Val::Int(n) => Val::Int((n + rng.range(-2, 2)).max((*n).min(0))),
        Val::List(xs) => {
            let n = rng.range(1, (xs.len() as i64 + 2).min(60));
            Val::List((0..n).map(|_| num(rng)).collect())
        }
    };
    like.iter().map(&mut one).collect()
}

/// 1つの変換を、例だけで伝える。答えが違っていたら、その入力を次の例にする。
/// `make` が作る入力で変換がほとんど動かない場合は、測れないので None。
pub fn teach(c: &Compiled, target: &[Prim], budget: u64, mut make: impl FnMut() -> Vec<Val>) -> Option<Outcome> {
    let mut inputs = Vec::new();
    for _ in 0..1000 {
        if inputs.len() == 33 {
            break;
        }
        let i = make();
        if let Some(o) = run(target, &i) {
            inputs.push(Example { input: i, output: o });
        }
    }
    if inputs.len() < 8 {
        return None;
    }
    let mut examples = vec![inputs.pop()?];
    let mut work = 0;
    loop {
        let (found, w) = search(c, &examples, budget - work);
        work += w;
        let solved = match found {
            None => None,
            Some(f) => match inputs.iter().find(|e| run(&f.prog, &e.input).as_ref() != Some(&e.output)) {
                None => Some(f.prog),
                Some(e) if examples.len() < GIVE_UP && work < budget => {
                    examples.push(e.clone());
                    continue;
                }
                Some(_) => None,
            },
        };
        return Some(Outcome { examples, solved, work });
    }
}
