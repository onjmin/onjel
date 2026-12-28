//! 文を語に分ける。語の珍しさを数える。どの領域でも同じものを使う。

use std::collections::{HashMap, HashSet};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

pub fn words(text: &str) -> Vec<String> {
    let s: Vec<char> = text.nfkd().filter(|c| !is_combining_mark(*c)).flat_map(char::to_lowercase).collect();
    let mut out: Vec<String> = Vec::new();
    let mut w = String::new();
    for i in 0..=s.len() {
        let digit = |i: usize| s.get(i).is_some_and(char::is_ascii_digit);
        match s.get(i) {
            Some(c) if c.is_alphanumeric() => {
                // 「piotr's」の s は捨て、「1990's」は「1990s」と読む
                let own = *c == 's' && i >= 2 && matches!(s[i - 1], '\'' | '’') && s[i - 2].is_alphanumeric();
                if own && !s.get(i + 1).is_some_and(|c| c.is_alphanumeric()) {
                    if digit(i - 2) {
                        out.last_mut().unwrap().push('s');
                    }
                    continue;
                }
                w.push(*c)
            }
            Some(',') if i > 0 && digit(i - 1) && digit(i + 1) && digit(i + 2) && digit(i + 3) => {}
            Some('.') if i > 0 && digit(i - 1) && digit(i + 1) && !w.contains('.') => w.push('.'),
            _ if !w.is_empty() => out.push(std::mem::take(&mut w)),
            _ => {}
        }
    }
    out
}

/// 語の珍しさ（ビット）。よくある語ほど0に近い。
pub struct Rarity {
    count: HashMap<String, u32>,
    total: f64,
}

impl Rarity {
    pub fn new<'a>(texts: impl IntoIterator<Item = &'a str>) -> Rarity {
        let mut r = Rarity { count: HashMap::new(), total: 1.0 };
        for t in texts {
            r.total += 1.0;
            for w in words(t).into_iter().collect::<HashSet<_>>() {
                *r.count.entry(w).or_default() += 1;
            }
        }
        r
    }

    /// その語が現れた質問の数
    pub fn count(&self, w: &str) -> u32 {
        self.count.get(w).copied().unwrap_or(0)
    }

    pub fn bits(&self, w: &str) -> f64 {
        (self.total / (self.count(w) as f64 + 0.5)).log2().max(0.0)
    }
}

/// 同じ語か。語尾だけの違い（team / teams、italy / italian）は許す。
pub fn same(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if !a.chars().chain(b.chars()).all(char::is_alphabetic) {
        return false;
    }
    let common = a.chars().zip(b.chars()).take_while(|(a, b)| a == b).count();
    common >= 4 && a.chars().count().max(b.chars().count()) - common <= 3
}

/// 年として読める数か
pub fn is_year(n: f64) -> bool {
    (1000.0..=2100.0).contains(&n) && n.fract() == 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 語に分ける() {
        let w = |s: &str| words(s).join(" ");
        assert_eq!(
            w("In the 1990's, Piotr's usl a-league had 7,169.5 fans?"),
            "in the 1990s piotr usl a league had 7169.5 fans"
        );
    }
}
