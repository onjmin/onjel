//! 学んだものを1つのファイルに書き出し、読み戻す。人に直されたことは、読んで直せるように、別のテキストのファイルに置く
//! （[`super::chat::Taught`]）。借りた LLM の読みを直す対応も、別のファイルにする。

use super::lines::Line;
use super::net::Net;
use super::sense::{Judge, Sense};
use super::text::Words;
use super::voice::{View, Voice};
use super::weigh::Weigh;
use serde::{Deserialize, Serialize};

const MARK: &[u8] = b"onjel-talk-3\n";
const LENT: &[u8] = b"onjel-lent-2\n";

#[derive(Serialize, Deserialize)]
struct Head {
    wide: usize,
    lines: Vec<Line>,
    own: Vec<usize>,
    names: Vec<String>,
    views: Vec<View>,
    after: Vec<(char, f32)>,
}

fn put<const N: usize>(out: &mut Vec<u8>, values: impl ExactSizeIterator<Item = [u8; N]>) {
    out.extend((values.len() as u64).to_le_bytes());
    values.for_each(|b| out.extend(b));
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.0.len() {
            return Err("ファイルが途中で切れています".into());
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }

    fn many<const N: usize, T>(&mut self, make: impl Fn([u8; N]) -> T) -> Result<Vec<T>, String> {
        let n = u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize;
        Ok(self.take(n.saturating_mul(N))?.chunks_exact(N).map(|b| make(b.try_into().unwrap())).collect())
    }
}

fn sum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3))
}

/// 借りた LLM の読みを直す対応、記録の場面を読ませて直した向き、合い具合を見る目。`of` は、もとになった、学んだもののファイルの中身
pub fn lent_bytes(sense: &Sense, felt: &[Vec<f32>], judge: &Judge, of: &[u8]) -> Vec<u8> {
    let mut out = LENT.to_vec();
    put(&mut out, [sum(of).to_le_bytes()].into_iter());
    for t in [vec![sense.mean.as_slice()], vec![&sense.rate], sense.map.iter().map(Vec::as_slice).collect()]
        .into_iter()
        .chain([felt.iter().map(Vec::as_slice).collect(), vec![judge.weight.as_slice()]])
    {
        put(&mut out, t.concat().iter().map(|x| x.to_le_bytes()));
    }
    out
}

/// 読みを直す対応と、記録の場面の向きと、合い具合を見る目
pub type Kept = (Sense, Vec<Vec<f32>>, Judge);

/// 読み戻す。別のものから作ったファイルなら、なし
pub fn lent_from(bytes: &[u8], of: &[u8], wide: usize) -> Result<Option<Kept>, String> {
    let mut r = Reader(bytes.strip_prefix(LENT).ok_or("借りた LLM の読み方のファイルではないか、古い形です")?);
    if r.many(u64::from_le_bytes)? != [sum(of)] {
        return Ok(None);
    }
    let (mean, rate) = (r.many(f32::from_le_bytes)?, r.many(f32::from_le_bytes)?);
    let (map, felt) = (r.many(f32::from_le_bytes)?, r.many(f32::from_le_bytes)?);
    let weight = r.many(f32::from_le_bytes)?;
    // 見分ける目は、まだ学んでいないこともある
    let judged = weight.is_empty() || weight.len() == mean.len();
    let whole = judged && rate.len() == mean.len() && map.len() == mean.len() * wide;
    if !whole || felt.len() % wide != 0 {
        return Err("借りた LLM の読み方のファイルの、中身が揃っていません".into());
    }
    let rows = |t: Vec<f32>| t.chunks_exact(wide).map(<[f32]>::to_vec).collect();
    Ok(Some((Sense { mean, rate, map: rows(map) }, rows(felt), Judge { weight })))
}

impl Voice {
    pub fn to_bytes(&self) -> Vec<u8> {
        let head = Head {
            wide: self.net.wide,
            lines: self.lines.clone(),
            own: self.own.clone(),
            names: self.names.clone(),
            views: self.views.clone(),
            after: self.words.after.iter().map(|x| (*x.0, *x.1)).collect(),
        };
        let mut out = MARK.to_vec();
        put(&mut out, serde_json::to_vec(&head).unwrap().into_iter().map(|b| [b]));
        let mut rows: Vec<(u64, u32, f32)> = self.net.rows.iter().map(|(k, (r, w))| (*k, *r, *w)).collect();
        rows.sort_unstable_by_key(|x| x.1);
        put(&mut out, rows.iter().map(|x| x.0.to_le_bytes()));
        put(&mut out, rows.iter().map(|x| x.2.to_le_bytes()));
        for t in [&self.net.ask, &self.net.say, &self.net.gate] {
            put(&mut out, t.iter().map(|x| x.to_le_bytes()));
        }
        // 言葉の切れ目。上位1ビットが切れているか、残りが前に付く文字
        let mut seen: Vec<(u64, u32)> = self
            .words
            .seen
            .iter()
            .map(|(k, (end, lead))| (*k, u32::from(*end) << 31 | lead.map_or(0, u32::from)))
            .collect();
        seen.sort_unstable();
        put(&mut out, seen.iter().map(|x| x.0.to_le_bytes()));
        put(&mut out, seen.iter().map(|x| x.1.to_le_bytes()));
        let mut echo: Vec<(u64, f32)> = self.words.echo.iter().map(|(k, x)| (*k, *x)).collect();
        echo.sort_unstable_by_key(|x| x.0);
        put(&mut out, echo.iter().map(|x| x.0.to_le_bytes()));
        put(&mut out, echo.iter().map(|x| x.1.to_le_bytes()));
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Voice, String> {
        let mut r = Reader(bytes.strip_prefix(MARK).ok_or("onjel が学んだファイルではないか、古い形です")?);
        let head: Head = serde_json::from_slice(&r.many(|b: [u8; 1]| b[0])?).map_err(|e| e.to_string())?;
        let (keys, rare) = (r.many(u64::from_le_bytes)?, r.many(f32::from_le_bytes)?);
        let (ask, say, gate) = (r.many(f32::from_le_bytes)?, r.many(f32::from_le_bytes)?, r.many(f32::from_le_bytes)?);
        let (seen, ends) = (r.many(u64::from_le_bytes)?, r.many(u32::from_le_bytes)?);
        let (echo, rates) = (r.many(u64::from_le_bytes)?, r.many(f32::from_le_bytes)?);
        let size = keys.len() * head.wide;
        let whole = rare.len() == keys.len()
            && ask.len() == size
            && say.len() == size
            && gate.len() == super::record::SEATS * head.wide
            && ends.len() == seen.len()
            && rates.len() == echo.len()
            && head.own.len() == head.lines.len()
            && head.own.iter().all(|k| *k < head.names.len())
            && !head.views.is_empty();
        if !whole {
            return Err("ファイルの中身が揃っていません".into());
        }
        let rows = keys.into_iter().zip(rare).enumerate().map(|(i, (k, w))| (k, (i as u32, w))).collect();
        let edge = |x: u32| (x >> 31 == 1, char::from_u32(x & !(1 << 31)).filter(|c| *c != '\0'));
        let words = Words {
            seen: seen.into_iter().zip(ends.into_iter().map(edge)).collect(),
            after: head.after.into_iter().collect(),
            echo: echo.into_iter().zip(rates).collect(),
        };
        let net = Net { wide: head.wide, rows, ask, say, gate };
        Ok(Voice::ready(net, words, head.lines, head.own, head.names, head.views, Weigh::default(), None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kept_reading_comes_back_only_for_the_same_voice() {
        let sense = Sense { mean: vec![1.0, 2.0], rate: vec![0.5, 0.25], map: vec![vec![1.0; 3], vec![2.0; 3]] };
        let (felt, judge) = (vec![vec![0.5; 3]; 4], Judge { weight: vec![3.0, -1.0] });
        let bytes = lent_bytes(&sense, &felt, &judge, b"voice");
        assert_eq!(lent_from(&bytes, b"voice", 3).unwrap(), Some((sense.clone(), felt.clone(), judge)));
        assert_eq!(lent_from(&bytes, b"another", 3).unwrap(), None);
        assert!(lent_from(&bytes[..40], b"voice", 3).is_err());
        // 選ぶ目を学ぶ前でも、読み方は残せる
        let blind = lent_bytes(&sense, &felt, &Judge::default(), b"voice");
        assert_eq!(lent_from(&blind, b"voice", 3).unwrap(), Some((sense, felt, Judge::default())));
    }
}
