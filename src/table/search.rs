//! 正解に合う手順を、安い順に探す。
//!
//! 安さは「続けられる素子を等しくありそうとみなした費用」と「穴を埋める候補の費用」の和。
//! 経験による重みは、まだ使っていない。

use super::Table;
use super::lang::{Act, KINDS, Op, State, valid};
use super::link::Links;
use super::score::{Value, correct};
use crate::domain::Hole;
use std::cmp::Reverse;
use std::collections::hash_map::Entry;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{DefaultHasher, Hasher};

struct Node {
    state: State,
    kind: usize,
    cost: u32,
}

/// 探索の記録
pub struct Reach {
    nodes: Vec<Node>,
    /// 節ごとの、そこへ着く道（親、素子、費用）。同じ状態に着く別の手順も残す。
    ways: Vec<Vec<(u32, Act, u32)>>,
    /// 正解になった節と、そのときまでに使った仕事量。早い順。
    pub goals: Vec<(u64, u32)>,
    pub work: u64,
}

fn bits(b: f64) -> u32 {
    (b * 256.0).round() as u32
}

/// 型の種類ごとに、続けられる素子を安い順に並べる。
fn order(links: &Links) -> Vec<Vec<(u32, Act)>> {
    let fill = |op: Op| -> Vec<f64> {
        match op.hole() {
            Hole::None => vec![0.0],
            Hole::Column => links.columns.clone(),
            Hole::Value => links.values.iter().map(|v| v.0).collect(),
            Hole::Literal => vec![(links.literals.len() as f64).log2(); links.literals.len()],
        }
    };
    (0..KINDS)
        .map(|k| {
            let ops: Vec<(Op, Vec<f64>)> =
                valid(k).into_iter().map(|o| (o, fill(o))).filter(|(_, f)| !f.is_empty()).collect();
            let each = (ops.len() as f64).log2();
            let mut out: Vec<(u32, Act)> = ops
                .iter()
                .flat_map(|(op, f)| {
                    f.iter().enumerate().map(move |(i, c)| (bits(each + c).max(1), Act { op: *op, hole: i as u16 }))
                })
                .collect();
            out.sort_by_key(|(c, a)| (*c, a.op as u8, a.hole));
            out
        })
        .collect()
}

/// 予算を使い切るまで探し、正解に着いた節をすべて記録する。仕事量は素子の実行回数。
pub fn search(table: &Table, links: &Links, target: &[Value], budget: u64) -> Reach {
    let order = order(links);
    let mark = |s: &State| {
        let mut h = DefaultHasher::new();
        s.fingerprint(&mut h);
        h.finish()
    };
    let start = State::default();
    let mut seen: HashMap<u64, u32> = HashMap::from([(mark(&start), 0)]);
    let kind = start.kind();
    let mut r = Reach { nodes: vec![Node { state: start, kind, cost: 0 }], ways: vec![vec![]], goals: vec![], work: 0 };
    let mut queue = BinaryHeap::new();
    queue.extend(order[kind].first().map(|(c, _)| Reverse((*c, 0u32, 0u32))));
    while let Some(Reverse((cost, id, rank))) = queue.pop() {
        if r.work >= budget {
            break;
        }
        let node = &r.nodes[id as usize];
        let list = &order[node.kind];
        let act = list[rank as usize].1;
        if let Some((next, _)) = list.get(rank as usize + 1) {
            queue.push(Reverse((node.cost + next, id, rank + 1)));
        }
        r.work += 1;
        let Some(state) = node.state.step(act, table, links) else { continue };
        let new = r.nodes.len() as u32;
        match seen.entry(mark(&state)) {
            Entry::Occupied(e) => {
                if *e.get() != id {
                    r.ways[*e.get() as usize].push((id, act, cost));
                }
                continue;
            }
            Entry::Vacant(e) => e.insert(new),
        };
        if state.answer(table).is_some_and(|a| correct(target, &a)) {
            r.goals.push((r.work, new));
        }
        let kind = state.kind();
        r.nodes.push(Node { state, kind, cost });
        r.ways.push(vec![(id, act, cost)]);
        queue.extend(order[kind].first().map(|(c, _)| Reverse((cost + c, new, 0))));
    }
    r
}

impl Reach {
    /// 正解に着く手順を、安い順に `limit` 個まで挙げる。
    ///
    /// 正解の節から始点へさかのぼる。節へ着く道は費用の順に記録してあるので、次に安い道だけを
    /// 順に積めば、すべてを展開しなくても安い順に取り出せる。
    pub fn programs(&self, limit: usize) -> Vec<(u32, Vec<Act>)> {
        struct Path {
            /// この節から正解までの費用と、逆順の素子
            tail: u32,
            acts: Vec<Act>,
            node: u32,
        }
        let mut paths: Vec<Path> = Vec::new();
        let mut queue = BinaryHeap::new();
        let mut out = Vec::new();
        for (_, g) in &self.goals {
            queue.push(Reverse((self.nodes[*g as usize].cost, paths.len(), 0usize)));
            paths.push(Path { tail: 0, acts: vec![], node: *g });
        }
        while let Some(Reverse((total, i, rank))) = queue.pop() {
            let Path { tail, node, ref acts } = paths[i];
            if node == 0 {
                out.push((total, acts.iter().rev().copied().collect()));
                if out.len() == limit {
                    break;
                }
                continue;
            }
            let ways = &self.ways[node as usize];
            let (parent, act, cost) = ways[rank];
            let mut acts = acts.clone();
            acts.push(act);
            if let Some((_, _, next)) = ways.get(rank + 1) {
                queue.push(Reverse((tail + next, i, rank + 1)));
            }
            queue.push(Reverse((total, paths.len(), 0)));
            paths.push(Path { tail: tail + cost - self.nodes[parent as usize].cost, acts, node: parent });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::lang::{Act, Op, run, run_fully, show};
    use super::super::score::values;
    use super::*;
    use crate::words::Rarity;

    fn solve(question: &str, answer: &[&str]) -> Vec<String> {
        let t = Table::parse(
            "Year\tCity\tCountry\tNations\n1896\tAthens\tGreece\t14\n1900\tParis\tFrance\t24\n\
             1904\tSt. Louis\tUSA\t12\n2004\tAthens\tGreece\t201\n2008\tBeijing\tChina\t204",
        )
        .unwrap();
        let l = Links::new(question, &t, &Rarity::new(["what is the first", "which of the most", "in the last"]));
        let target = values(answer.iter().map(|a| Value::text(a)));
        let r = search(&t, &l, &target, 20_000);
        let found = r.programs(200);
        assert!(found.windows(2).all(|w| w[0].0 <= w[1].0), "安い順");
        for (_, p) in &found {
            let a = run(p, &t, &l).and_then(|s| s.answer(&t)).expect("動く");
            assert!(correct(&target, &a), "{}", show(p, &t, &l));
        }
        found.iter().map(|(_, p)| show(p, &t, &l)).collect()
    }

    #[test]
    fn 正しい手順が候補に入る() {
        for (q, a, p) in [
            ("greece held its last olympics in which year", "2004", "値の行[Country=greece] 末尾 出す[Year]"),
            ("how many games were in greece", "2", "値の行[Country=greece] 数える"),
            ("which city had the most nations", "Beijing", "全行 最大の行[Nations] 出す[City]"),
            ("which city was right after paris", "St. Louis", "値の行[City=paris] 次の行 出す[City]"),
            ("how many years before 1904", "2", "全行 数[1904] 下回る[Year] 数える"),
        ] {
            let found = solve(q, &[a]);
            assert!(found.iter().any(|f| f == p), "{q}: {found:#?}");
        }
    }

    #[test]
    fn 確かめるときは1つの値の最大も答える() {
        let t = Table::parse("Year\tCity\n1896\tAthens\n1900\tParis\n2004\tAthens").unwrap();
        let l = Links::new("last year in paris or athens", &t, &Rarity::new([]));
        let of = |city: &str| {
            let hole = l.values.iter().position(|v| t.columns[1].cells[v.1.rows[0] as usize].text == city).expect("値");
            [(Op::Of, hole), (Op::Get, 0), (Op::Max, 0)].map(|(op, h)| Act { op, hole: h as _ })
        };
        let full = |p: &[Act]| run_fully(p, &t, &l).and_then(|s| s.shown(&t));
        assert!(run(&of("Paris"), &t, &l).is_none());
        assert_eq!(full(&of("Paris")), Some(vec!["1900".to_string()]));
        assert_eq!(full(&of("Athens")), Some(vec!["2004".to_string()]));
    }
}
