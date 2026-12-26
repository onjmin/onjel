//! 人間の記録（Wikipedia の表）への質問に答える実験。
//!
//! 整数リストの世界（[`crate::lang`]）とは素子も値も別。言語モデルは使わない。
//! 設計と結果は research/11 にある。

pub mod cell;
pub mod guide;
pub mod holdout;
pub mod lab;
pub mod lang;
pub mod learn;
pub mod link;
pub mod score;
pub mod search;
pub mod trial;
pub mod versions;

use cell::Cell;
use std::fs;
use std::path::Path;

pub struct Column {
    pub name: String,
    pub words: Vec<String>,
    pub cells: Vec<Cell>,
    /// 元の表での列の番号
    source: usize,
    /// 元の列の「2つ目の数」か
    second: bool,
}

/// 表。列ごとに持つ。
pub struct Table {
    pub columns: Vec<Column>,
    pub rows: usize,
}

fn unescape(s: &str) -> String {
    s.replace("\\n", "\n").replace("\\p", "|").replace("\\\\", "\\")
}

impl Table {
    pub fn parse(tsv: &str) -> Option<Table> {
        let mut lines = tsv.trim_end_matches(['\n', '\r']).split('\n').map(|l| l.trim_end_matches('\r'));
        let names: Vec<String> = lines.next()?.split('\t').map(unescape).collect();
        let mut texts: Vec<Vec<String>> = vec![vec![]; names.len()];
        for line in lines {
            let mut row = line.split('\t');
            texts.iter_mut().for_each(|c| c.push(unescape(row.next().unwrap_or(""))));
        }
        Some(Table::build(&names, &texts, |_, cells| {
            let filled = cells.iter().filter(|c| !c.is_empty()).count();
            let second = cells.iter().filter(|c| c.second().is_some()).count();
            second > 0 && second * 2 >= filled
        }))
    }

    /// 「3-1」のように数が2つ並ぶ列は、2つ目の数も1つの列として加える。どの列がそうかは `pairs` が決める。
    fn build(names: &[String], texts: &[Vec<String>], pairs: impl Fn(usize, &[Cell]) -> bool) -> Table {
        let rows = texts.first().map_or(0, Vec::len);
        let mut columns = Vec::new();
        for (source, (name, texts)) in names.iter().zip(texts).enumerate() {
            let words = link::words(name);
            let cells = cell::column(texts);
            let second = pairs(source, &cells).then(|| {
                let texts: Vec<String> = cells.iter().map(|c| c.second().unwrap_or_default()).collect();
                let name = format!("{name}の2つ目");
                Column { name, words: words.clone(), cells: cell::column(&texts), source, second: true }
            });
            columns.push(Column { name: name.clone(), words, cells, source, second: false });
            columns.extend(second);
        }
        Table { columns, rows }
    }

    /// 列ごとに、`order` が指す行の値を並べた表。列の構成は変えない。
    pub fn rearranged(&self, order: &[Vec<usize>]) -> Table {
        let own: Vec<&Column> = self.columns.iter().filter(|c| !c.second).collect();
        let names: Vec<String> = own.iter().map(|c| c.name.clone()).collect();
        let texts: Vec<Vec<String>> =
            own.iter().zip(order).map(|(c, o)| o.iter().map(|r| c.cells[*r].text.clone()).collect()).collect();
        Table::build(&names, &texts, |i, _| self.columns.iter().any(|c| c.second && c.source == i))
    }

    /// 元の表の列の数
    pub fn width(&self) -> usize {
        self.columns.iter().filter(|c| !c.second).count()
    }
}

/// 質問1つと、その正解。
pub struct Question {
    pub id: String,
    pub text: String,
    pub context: String,
    pub answer: Vec<score::Value>,
}

/// CoreNLP が付けた注釈のうち、公式の採点が使う正解の数値だけを読む。質問や表の注釈は使わない。
pub fn questions(data: &Path, file: &str) -> Result<Vec<Question>, String> {
    let path = data.join("tagged/data").join(file);
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
    let at = |name: &str| head.iter().position(|h| *h == name).ok_or(format!("{name} の列がありません"));
    let (id, utterance, context) = (at("id")?, at("utterance")?, at("context")?);
    let (raw, canon) = (at("targetValue")?, at("targetCanon")?);
    let list = |s: &str| s.split('|').map(unescape).collect::<Vec<_>>();
    Ok(lines
        .map(|l| l.split('\t').collect::<Vec<_>>())
        .filter(|f| f.len() == head.len())
        .map(|f| Question {
            id: f[id].into(),
            text: unescape(f[utterance]),
            context: f[context].into(),
            answer: score::values(list(f[raw]).iter().zip(&list(f[canon])).map(|(r, c)| score::Value::read(r, c))),
        })
        .collect())
}

pub fn table(data: &Path, context: &str) -> Result<Table, String> {
    let path = data.join(context).with_extension("tsv");
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Table::parse(&text).ok_or(format!("{}: 表が空です", path.display()))
}
