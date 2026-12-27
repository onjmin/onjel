//! 経験した対話を、文ごとに分けて持つ。

use super::Talk;
use super::text::sentences;
use crate::rng::Rng;
use rayon::prelude::*;
use std::collections::HashMap;
use std::ops::Range;

/// 挨拶の発言の数。返事としては学ばない
pub const GREETING: usize = 2;
/// 終わりの挨拶が来る、対話の最後の発言の数。言う文を集めるときに除く
const CLOSING: usize = 4;
/// 場面を読むときの席の数。相手の最後の文、同じ発言のそれより前、1つ前・2つ前・3つ前の発言、この返事でもう言った文
pub const SEATS: usize = 6;

/// 席ごとの文
pub type Seats<T> = [Vec<T>; SEATS];

/// `before` は、これまでの発言（最後が相手の発言）。`own` は、この返事でもう言った文
pub fn seats<T: Clone>(before: &[&[T]], own: &[T]) -> Seats<T> {
    let (last, rest) = before.split_last().expect("相手の発言が要る");
    let (early, end) = last.split_at(last.len().saturating_sub(1));
    let back = |n: usize| rest.iter().rev().nth(n).map_or(vec![], |u| u.to_vec());
    [end.to_vec(), early.to_vec(), back(0), back(1), back(2), own.to_vec()]
}

/// 返事の中の1文。`said` は発言の番号、`at` は何文目か
#[derive(Clone, Copy)]
pub struct Spot {
    pub said: usize,
    pub at: usize,
}

pub struct Record {
    pub texts: Vec<String>,
    /// 発言ごとの文の範囲と、対話ごとの発言の範囲
    pub said: Vec<Range<usize>>,
    pub talks: Vec<Range<usize>>,
    /// 発言ごとの、対話の番号と話した人
    pub home: Vec<usize>,
    pub who: Vec<u32>,
    /// 返事として学んでよい発言か
    pub open: Vec<bool>,
}

impl Record {
    pub fn new(talks: &[Talk]) -> Record {
        let split: Vec<Vec<Vec<String>>> =
            talks.par_iter().map(|t| t.text.iter().map(|s| sentences(s)).collect()).collect();
        let mut people: HashMap<&str, u32> = HashMap::new();
        let mut r = Record { texts: vec![], said: vec![], talks: vec![], home: vec![], who: vec![], open: vec![] };
        for (k, (t, own)) in talks.iter().zip(split).enumerate() {
            let from = r.said.len();
            for (i, s) in own.into_iter().enumerate() {
                let start = r.texts.len();
                r.texts.extend(s);
                r.said.push(start..r.texts.len());
                r.home.push(k);
                let next = people.len() as u32;
                // 名前がなければ、対話ごとに別の人とみなす
                r.who.push(
                    t.who.get(i % 2).map_or(u32::MAX - (2 * k + i % 2) as u32, |w| *people.entry(w).or_insert(next)),
                );
                r.open.push(i >= GREETING && !t.hide.contains(&i));
            }
            r.talks.push(from..r.said.len());
        }
        r
    }

    /// 学んでよい返事の文、全部
    pub fn spots(&self) -> Vec<Spot> {
        let open = (0..self.said.len()).filter(|i| self.open[*i]);
        open.flat_map(|said| (0..self.said[said].len()).map(move |at| Spot { said, at })).collect()
    }

    /// 初めと終わりの挨拶でない、学んでよい返事か
    pub fn middle(&self, said: usize) -> bool {
        self.open[said] && said + CLOSING < self.talks[self.home[said]].end
    }

    pub fn sentence(&self, spot: Spot) -> usize {
        self.said[spot.said].start + spot.at
    }

    /// その文を言う前の場面。席ごとの、文の番号
    pub fn scene(&self, spot: Spot) -> Seats<u32> {
        let from = self.talks[self.home[spot.said]].start.max(spot.said.saturating_sub(4));
        let numbers = |r: &Range<usize>| (r.start as u32..r.end as u32).collect::<Vec<_>>();
        let before: Vec<Vec<u32>> = self.said[from..spot.said].iter().map(numbers).collect();
        let before: Vec<&[u32]> = before.iter().map(Vec::as_slice).collect();
        let own = numbers(&(self.said[spot.said].start..self.sentence(spot)));
        seats(&before, &own)
    }

    /// 本物に混ぜる文。別の対話からと、同じ人が後のほうで言ったことから、`most` 個ずつ
    pub fn wrong(&self, spot: Spot, most: [usize; 2], mut rng: Rng) -> [Vec<u32>; 2] {
        let own = &self.talks[self.home[spot.said]];
        let mut far = vec![];
        while far.len() < most[0] && self.talks.len() > 1 {
            let i = rng.below(self.said.len());
            if self.open[i] && !own.contains(&i) {
                far.push((self.said[i].start + rng.below(self.said[i].len())) as u32);
            }
        }
        let mut later: Vec<usize> = (spot.said + 2..own.end).step_by(2).filter(|i| self.open[*i]).collect();
        rng.shuffle(&mut later);
        later.truncate(most[1]);
        let near = later.iter().map(|i| (self.said[*i].start + rng.below(self.said[*i].len())) as u32).collect();
        [far, near]
    }
}
