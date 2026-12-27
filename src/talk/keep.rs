//! 学んだものを1つのファイルに書き出し、読み戻す。話すのに要るものだけを残し、経験した対話ごとの控えは捨てる。

use super::clue::{Memory, Use};
use super::learn::{Config, Version};
use super::net::{self, Net};
use super::speak::{Phrases, Voice};
use serde::{Deserialize, Serialize};

const MARK: &[u8] = b"onjel-talk-1\n";

#[derive(Serialize, Deserialize)]
struct Head {
    /// 学んだ対話の数
    talks: usize,
    usual: f32,
    total: usize,
    echo: bool,
    shape: bool,
    pairs: u8,
    slots: u32,
    wide: usize,
    trust: f32,
}

fn put(out: &mut Vec<u8>, bytes: impl ExactSizeIterator<Item = [u8; 4]>) {
    out.extend((bytes.len() as u64).to_le_bytes());
    bytes.for_each(|b| out.extend(b));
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
    fn size(&mut self) -> Result<usize, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize)
    }
    fn many<T>(&mut self, make: impl Fn([u8; 4]) -> T) -> Result<Vec<T>, String> {
        let n = self.size()?;
        Ok(self.take(n.saturating_mul(4))?.chunks_exact(4).map(|b| make(b.try_into().unwrap())).collect())
    }
    fn text(&mut self) -> Result<&'a str, String> {
        let n = self.size()?;
        std::str::from_utf8(self.take(n)?).map_err(|e| e.to_string())
    }
}

impl Voice {
    pub fn to_bytes(&self) -> Vec<u8> {
        let v = &self.version;
        let (net, using) = (v.net.as_ref(), v.config.using);
        let head = Head {
            talks: v.memory.talks.len(),
            usual: v.memory.usual,
            total: v.memory.total,
            echo: using.echo,
            shape: using.shape,
            pairs: using.pairs,
            slots: v.config.slots,
            wide: net.map_or(0, |n| n.wide),
            trust: v.config.net.trust,
        };
        let mut out = MARK.to_vec();
        let text = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        text(&mut out, &serde_json::to_string(&head).unwrap());
        let mut count: Vec<(u32, u32)> = v.memory.counts().collect();
        count.sort_unstable();
        put(&mut out, count.iter().map(|c| c.0.to_le_bytes()));
        put(&mut out, count.iter().map(|c| c.1.to_le_bytes()));
        put(&mut out, v.weights.iter().map(|w| w.to_le_bytes()));
        let (rows, tables) = net.map(Net::parts).unwrap_or_default();
        put(&mut out, rows.iter().map(|r| r.to_le_bytes()));
        tables.iter().for_each(|t| put(&mut out, t.iter().map(|w| w.to_le_bytes())));
        let lines = self.phrases.lines();
        put(&mut out, lines.iter().map(|l| u32::from(l.0).to_le_bytes()));
        text(&mut out, &lines.iter().map(|l| l.1.as_str()).collect::<Vec<_>>().join("\n"));
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Voice, String> {
        let mut r = Reader(bytes.strip_prefix(MARK).ok_or("onjel が学んだファイルではありません")?);
        let head: Head = serde_json::from_str(r.text()?).map_err(|e| e.to_string())?;
        let (keys, counts) = (r.many(u32::from_le_bytes)?, r.many(u32::from_le_bytes)?);
        let weights = r.many(f32::from_le_bytes)?;
        let rows = r.many(u32::from_le_bytes)?;
        let net = match head.wide {
            0 => None,
            wide => Some(Net::from_parts(
                wide,
                rows,
                [(); 3].map(|_| r.many(f32::from_le_bytes)).into_iter().collect::<Result<_, _>>()?,
            )?),
        };
        let who = r.many(u32::from_le_bytes)?;
        let lines: Vec<(u16, String)> =
            who.iter().map(|w| *w as u16).zip(r.text()?.split('\n').map(String::from)).collect();
        if weights.len() != 1 << head.slots || counts.len() != keys.len() || lines.len() != who.len() {
            return Err("ファイルの中身が揃っていません".into());
        }
        let using = Use { echo: head.echo, shape: head.shape, pairs: head.pairs, recall: 0, topic: false, frame: true };
        let net_config = net::Config { wide: head.wide, trust: head.trust, ..net::Config::default() };
        let config = Config { using, slots: head.slots, net: net_config, ..Config::default() };
        let memory = Memory::light(keys.into_iter().zip(counts), head.usual, head.total, head.talks);
        Ok(Voice { version: Version { memory, weights, net, config }, phrases: Phrases::of(&lines) })
    }
}
