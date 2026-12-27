//! 学んだものを1つのファイルに書き出し、読み戻す。人に直されたことは、読んで直せるように、別のテキストのファイルに置く
//! （[`super::chat::Taught`]）。

use super::lines::Line;
use super::net::Net;
use super::text::Words;
use super::voice::{View, Voice};
use super::weigh::Weigh;
use serde::{Deserialize, Serialize};

const MARK: &[u8] = b"onjel-talk-2\n";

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
        Ok(Voice::ready(net, words, head.lines, head.own, head.names, head.views, Weigh::default()))
    }
}
