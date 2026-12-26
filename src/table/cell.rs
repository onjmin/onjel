//! 表の1マス。文字列を、数・日付・時間としても読む。
//!
//! 読み方は、数字と月の名前の表記だけに基づく。

use super::link;
use super::score::Value;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Date {
    pub year: Option<i32>,
    pub month: u32,
    pub day: Option<u32>,
}

impl Date {
    /// 日付どうしを比べるための数。1年を372日とみなす。
    pub fn order(self) -> f64 {
        self.year.unwrap_or(0) as f64 * YEAR + (self.month - 1) as f64 * 31.0 + (self.day.unwrap_or(1) - 1) as f64
    }
}

pub const YEAR: f64 = 372.0;

#[derive(Clone, Debug)]
pub struct Cell {
    pub text: String,
    pub norm: String,
    pub words: Vec<String>,
    /// 答えとして出したときの値
    pub value: Value,
    pub number: Option<f64>,
    second: Option<f64>,
    pub date: Option<Date>,
    /// 大小を比べるときの値。列の中で単位をそろえる。
    pub order: Option<f64>,
}

const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

pub fn month(w: &str) -> Option<u32> {
    let i =
        MONTHS.iter().position(|m| *m == w || (w.len() == 3 && m.starts_with(w)) || (w == "sept" && m.len() == 9))?;
    Some(i as u32 + 1)
}

pub fn is_year(n: f64) -> bool {
    (1000.0..=2100.0).contains(&n) && n.fract() == 0.0
}

/// 文字列の中の数を、左から順に読む。
pub fn numbers(text: &str) -> Vec<f64> {
    let s: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if !s[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let from = i;
        let mut digits = String::new();
        while i < s.len() {
            let next = |n: usize| s.get(i + n).is_some_and(char::is_ascii_digit);
            match s[i] {
                c if c.is_ascii_digit() => digits.push(c),
                // 3桁ごとの区切り
                ',' if next(1) && next(2) && next(3) && !next(4) => {}
                '.' if next(1) && !digits.contains('.') => digits.push('.'),
                _ => break,
            }
            i += 1;
        }
        let mut n: f64 = digits.parse().unwrap_or(0.0);
        let rest: String = s[i..].iter().take(9).collect::<String>().to_lowercase();
        let scale = [("thousand", 1e3), ("million", 1e6), ("billion", 1e9)];
        if let Some((_, k)) = scale.iter().find(|(w, _)| rest.trim_start().starts_with(w)) {
            n *= k;
        }
        // 先頭か空白の後の「-」だけを負号とみなす（「3-1」は負でない）
        let minus = from > 0 && matches!(s[from - 1], '-' | '−' | '–');
        if minus && (from == 1 || s[from - 2].is_whitespace() || s[from - 2] == '(') {
            n = -n;
        }
        out.push(n);
    }
    out
}

/// 「8:17.73」「1:45:58.5」を秒で読む。
fn clock(text: &str) -> Option<f64> {
    let w = text.split_whitespace().next()?.trim_start_matches('+');
    let parts: Vec<&str> = w.split(':').collect();
    if !(2..=3).contains(&parts.len()) {
        return None;
    }
    parts.iter().try_fold(0.0, |t, p| Some(t * 60.0 + p.parse::<f64>().ok().filter(|n| *n >= 0.0)?))
}

pub fn date(words: &[String]) -> Option<Date> {
    let num = |w: &String| {
        let w = w.trim_end_matches(|c: char| c.is_ascii_lowercase());
        w.parse::<i32>().ok()
    };
    if let Some(at) = words.iter().position(|w| month(w).is_some()) {
        let near = &words[at.saturating_sub(1)..(at + 3).min(words.len())];
        let day = near.iter().filter_map(num).find(|n| (1..=31).contains(n)).map(|n| n as u32);
        let year = words.iter().filter_map(num).find(|n| is_year(*n as f64));
        return (day.is_some() || year.is_some()).then_some(Date { year, month: month(&words[at])?, day });
    }
    // 2004-12-31
    let n: Vec<i32> = words.iter().map_while(num).collect();
    match n[..] {
        [y, m, d, ..] if is_year(y as f64) && (1..=12).contains(&m) && (1..=31).contains(&d) => {
            Some(Date { year: Some(y), month: m as u32, day: Some(d as u32) })
        }
        _ => None,
    }
}

impl Cell {
    fn new(text: &str) -> Cell {
        let words = link::words(text);
        let n = numbers(text);
        let date = date(&words);
        let order = clock(text).or(date.map(Date::order)).or(n.first().copied());
        let second = if date.is_none() && clock(text).is_none() { n.get(1).copied() } else { None };
        Cell {
            text: text.into(),
            norm: super::score::normalize(text),
            words,
            value: Value::text(text),
            number: n.first().copied(),
            second,
            date,
            order,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.norm.is_empty()
    }

    pub fn second(&self) -> Option<String> {
        self.second.map(super::score::show)
    }

    pub fn year(&self) -> Option<f64> {
        match self.date {
            Some(d) => d.year.map(f64::from),
            None => numbers(&self.text).into_iter().find(|n| is_year(*n)),
        }
    }
}

/// 1列を読む。日付と年だけのマスが混ざる列は、日付の単位にそろえる。
pub fn column(texts: &[String]) -> Vec<Cell> {
    let mut cells: Vec<Cell> = texts.iter().map(|t| Cell::new(t)).collect();
    if cells.iter().any(|c| c.date.is_some_and(|d| d.year.is_some())) {
        for c in cells.iter_mut().filter(|c| c.date.is_none()) {
            c.order = c.number.filter(|n| is_year(*n)).map(|y| y * YEAR);
        }
    }
    cells
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 数と日付を読む() {
        assert_eq!(numbers("7,169 (4.2)"), [7169.0, 4.2]);
        assert_eq!(numbers("3-1"), [3.0, 1.0]);
        assert_eq!(numbers("-5 and 6.5 million"), [-5.0, 6.5e6]);
        assert_eq!(numbers("1,2,3"), [1.0, 2.0, 3.0]);
        let c = |s: &str| Cell::new(s);
        assert_eq!(c("4 December 1916 @ 1100 hours").date, Some(Date { year: Some(1916), month: 12, day: Some(4) }));
        assert_eq!(c("May 1974").date, Some(Date { year: Some(1974), month: 5, day: None }));
        assert_eq!(c("8:17.73").order, Some(497.73));
        assert_eq!(c("2004").date, None);
        let mixed = column(&["1990".into(), "May 1989".into()]);
        assert!(mixed[0].order > mixed[1].order);
    }
}
