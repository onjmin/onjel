//! 実験。経験を積むほど、少ない例で意図が伝わるようになるかを測る。

use crate::human::{GIVE_UP, Human, Outcome, random_input, teach};
use crate::improve::{ENOUGH, Lesson, propose, weaker};
use crate::lang::{Prim, parse_prog, show};
use crate::mind::Mind;
use crate::rng::Rng;
use rayon::prelude::*;

pub const SEEDS: u64 = 16;
pub const TASKS: usize = 200;
/// この件数ごとに、経験から次の版を作る
pub const RELEASE: usize = 20;
/// 1つの課題に使ってよい仕事量（素子の実行回数）
pub const BUDGET: u64 = 200_000;
const HABITS: usize = 16;

#[derive(Clone, Copy, PartialEq)]
pub enum World {
    /// 同じ癖が続く
    Steady,
    /// 半分の時点で癖がすべて入れ替わる
    Shift,
    /// 40課題ごとに癖がすべて入れ替わる
    Drift,
    /// 課題ごとに癖が違う。学べることがほとんどない対照。
    NoHabit,
}

/// 1人の人間が出す課題の列。どの条件にも同じ列を使う。
///
/// 初出の課題だけを順に作ると簡単なものから尽きるので、最後に並べ替えて、
/// 前半と後半の難しさをそろえる（癖が入れ替わる場合は、その区間の中で）。
pub fn tasks(seed: u64, world: World, n: usize) -> Vec<Vec<Prim>> {
    let mut rng = Rng::new(seed);
    let mut h = Human::new(&mut rng, HABITS);
    let span = match world {
        World::Shift => n / 2,
        World::Drift => 40,
        World::Steady | World::NoHabit => n,
    };
    let mut all = Vec::with_capacity(n);
    while all.len() < n {
        if !all.is_empty() && world != World::Steady {
            h.change_habits(&mut rng, HABITS);
        }
        let mut part = Vec::new();
        while part.len() < span {
            if world == World::NoHabit {
                h.change_habits(&mut rng, HABITS);
            }
            part.push(h.think(&mut rng));
        }
        rng.shuffle(&mut part);
        all.extend(part);
    }
    all
}

/// 模擬の人間1人との、全課題の結果
struct Life {
    log: Vec<Outcome>,
    /// 自己改善に使った仕事量と、採用された版
    improved: Option<(u64, Option<Mind>)>,
}

struct Plan {
    name: &'static str,
    mind: Mind,
    learns: bool,
    improves: bool,
    /// 後半の課題に、1課題あたり何回分の仕事量を足すか（人ごと）
    extra: Vec<u64>,
}

fn live(seed: usize, tasks: &[Vec<Prim>], plan: &Plan) -> Life {
    let mut mind = plan.mind.clone();
    let mut c = mind.compile().unwrap();
    let mut lessons: Vec<Lesson> = Vec::new();
    let mut life = Life { log: vec![], improved: None };
    for (i, t) in tasks.iter().enumerate() {
        let mut rng = Rng::new((seed as u64) << 32 | i as u64);
        let extra = if i >= TASKS / 2 { plan.extra.get(seed).copied().unwrap_or(0) } else { 0 };
        let o = teach(&c, t, BUDGET + extra, || random_input(&mut rng)).expect("課題は普通の入力で動く");
        if let Some(p) = &o.solved {
            lessons.push(Lesson { name: None, program: show(p), examples: o.examples.clone() });
        }
        life.log.push(o);
        if !plan.learns || (i + 1) % RELEASE != 0 {
            continue;
        }
        if plan.improves && i + 1 == TASKS / 2 && lessons.len() >= ENOUGH {
            let p = propose(&mind, &lessons, BUDGET / 4, seed as u64);
            // 模擬の監査役。監査を弱める案と、解ける割合が下がる案は却下する。
            let ok = p.mind != mind && !weaker(&mind.audit, &p.mind.audit) && p.after.solved >= p.before.solved;
            life.improved = Some((p.work, ok.then(|| p.mind.clone())));
            if ok {
                mind = p.mind;
            }
        }
        let progs: Vec<_> = lessons.iter().map(|l| parse_prog(&l.program).unwrap()).collect();
        mind = mind.learn(&progs);
        c = mind.compile().unwrap();
    }
    life
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// 平均と標準誤差
fn stat(xs: &[f64]) -> String {
    let m = mean(xs);
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() as f64 - 1.0);
    format!("{m:.2}±{:.2}", (var / xs.len() as f64).sqrt())
}

fn row(name: &str, lives: &[Life], f: impl Fn(&Outcome) -> f64) {
    print!("  {name}");
    for block in 0..TASKS / RELEASE {
        let at = block * RELEASE..(block + 1) * RELEASE;
        let xs: Vec<f64> = lives.iter().flat_map(|l| l.log[at.clone()].iter().map(&f)).collect();
        print!("\t{:.2}", mean(&xs));
    }
    println!();
}

fn run_all(plan: &Plan, tasks: &[Vec<Vec<Prim>>]) -> (&'static str, Vec<Life>) {
    (plan.name, tasks.par_iter().enumerate().map(|(s, t)| live(s, t, plan)).collect())
}

fn report(all: &[(&str, Vec<Life>)]) {
    for (name, lives) in all {
        println!(" {name}");
        row("例の数\t", lives, Outcome::cost);
        row("解けた割合", lives, |o| o.solved.is_some() as u8 as f64);
        row("仕事量(千)", lives, |o| o.work as f64 / 1000.0);
    }
    println!(" 後半{}課題の比較（人ごとの平均の、平均±標準誤差。差は先頭の条件との差）", TASKS / 2);
    println!("  条件\t例の数\t差\t両方が解けた課題だけの比較（先頭 → この条件）");
    let late = |l: &Life| mean(&l.log[TASKS / 2..].iter().map(Outcome::cost).collect::<Vec<_>>());
    let base = &all[0].1;
    for (name, lives) in all {
        let own: Vec<f64> = lives.iter().map(late).collect();
        let diff: Vec<f64> = lives.iter().zip(base).map(|(a, b)| late(a) - late(b)).collect();
        let (mut x, mut y, mut wx, mut wy) = (vec![], vec![], vec![], vec![]);
        for (a, b) in base.iter().zip(lives) {
            for (a, b) in a.log[TASKS / 2..].iter().zip(&b.log[TASKS / 2..]) {
                if a.solved.is_some() && b.solved.is_some() {
                    x.push(a.cost());
                    y.push(b.cost());
                    wx.push(a.work as f64 / 1000.0);
                    wy.push(b.work as f64 / 1000.0);
                }
            }
        }
        println!(
            "  {name}\t{}\t{}\t例 {:.2} → {:.2}、仕事量(千) {:.1} → {:.1}（{}課題）",
            stat(&own),
            stat(&diff),
            mean(&x),
            mean(&y),
            mean(&wx),
            mean(&wy),
            x.len()
        );
    }
}

fn header(title: &str) {
    println!("■ {title}");
    println!(
        "  模擬の人間{SEEDS}人、各{TASKS}課題（すべて初出）。{RELEASE}課題ごとに次の版。1課題の仕事量は{BUDGET}まで"
    );
    println!("  列は版（左端が経験ゼロ）。伝わらなかった課題の例の数は、{GIVE_UP}と数える");
}

fn draw(world: World) -> Vec<Vec<Vec<Prim>>> {
    (0..SEEDS).into_par_iter().map(|s| tasks(s, world, TASKS)).collect()
}

/// 経験を積むと、少ない例で伝わるようになるか。
pub fn learning(world: World, title: &str) {
    header(title);
    let blank = Mind::default();
    let mut freq = blank.clone();
    freq.learner.max_words = 0;
    let plan = |name, mind: &Mind, learns| Plan { name, mind: mind.clone(), learns, improves: false, extra: vec![] };
    let plans =
        [plan("蓄積なし", &blank, false), plan("出やすさだけ", &freq, true), plan("出やすさ＋語彙", &blank, true)];
    let tasks = draw(world);
    report(&plans.map(|p| run_all(&p, &tasks)));
}

/// 学び方も自分で直すと、直さない場合より良くなるか。中間で1回だけ直す。
pub fn improving(world: World, title: &str) {
    header(title);
    let tasks = draw(world);
    let plan = |name, improves, extra| Plan { name, mind: Mind::default(), learns: true, improves, extra };
    // 自己改善にかかった仕事量を先に調べ、比較用の条件にも同じだけ与える
    let improved = run_all(&plan("学び方も改善", true, vec![]), &tasks);
    let extra: Vec<u64> =
        improved.1.iter().map(|l| l.improved.as_ref().map_or(0, |i| i.0) / (TASKS as u64 / 2)).collect();
    println!(
        "  改善にかかった仕事量は、後半1課題あたり平均{}千",
        extra.iter().sum::<u64>() / extra.len() as u64 / 1000
    );
    let fixed = run_all(&plan("学び方は固定", false, vec![]), &tasks);
    let equal = run_all(&plan("固定＋同じ仕事量", false, extra), &tasks);
    let all = [fixed, equal, improved];
    report(&all);
    println!(" 採用された学び方");
    for (s, l) in all[2].1.iter().enumerate() {
        match &l.improved {
            Some((_, Some(m))) => println!("  {s}: {:?}", m.learner),
            Some((_, None)) => println!("  {s}: 変更なし、または却下"),
            None => println!("  {s}: 経験不足"),
        }
    }
}
