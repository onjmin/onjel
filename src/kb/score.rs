//! 答え合わせ。公式の採点（KQAPro_Baselines の evaluate.py、`whether_equal`）と同じ規則。

use super::link::date;

/// 答え合わせに使う形にした答え
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    /// 数で始まるものは、小数を切り詰めた形にそろえる
    text: String,
    /// 日付か年として読めるなら、年と、日付を比べる数
    date: Option<(i32, Option<f64>)>,
}

/// Python の `str(float)` と同じ見た目の数。整数なら小数点を付けない。
pub fn number(n: f64) -> String {
    if (n - n.trunc()).abs() < 1e-5 { format!("{}", n.trunc() as i64) } else { format!("{n}") }
}

impl Answer {
    pub fn read(s: &str) -> Answer {
        let mut parts = s.split_whitespace();
        let first = parts.next().and_then(|v| v.parse::<f64>().ok()).filter(|n| n.is_finite());
        let text = match first {
            // 公式は、負の数の小数も切り捨てる
            Some(n) => {
                let shown = if n - n.trunc() < 1e-5 { format!("{}", n.trunc() as i64) } else { format!("{n}") };
                std::iter::once(shown.as_str()).chain(parts).collect::<Vec<_>>().join(" ")
            }
            None => s.to_string(),
        };
        let date = match text.split('-').count() {
            3 => date(&text).map(|(year, order)| (year, Some(order))),
            _ => text.trim().parse::<i32>().ok().map(|y| (y, None)),
        };
        Answer { text, date }
    }

    pub fn same(&self, other: &Answer) -> bool {
        let dates = match (self.date, other.date) {
            (Some((_, Some(a))), Some((_, Some(b)))) => a == b,
            (Some((a, _)), Some((b, _))) => a == b,
            _ => false,
        };
        dates || self.text == other.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 期待する値は、公式の `whether_equal` に同じ組を渡して得たもの。
    #[test]
    fn 公式と同じ規則で比べる() {
        for (a, b, same) in [
            ("100.0 metre", "100 metre", true),
            ("100 metre", "100 foot", false),
            ("1908", "1908-01-01", true),
            ("1908-01-01", "1908-01-02", false),
            ("1908-1-1", "1908-01-01", true),
            ("yes", "Yes", false),
            ("2.926", "2.9260", true),
            ("-3.5", "-3", true),
            ("0000 0001", "0 0001", true),
            ("47th Academy Awards", "47th Academy Awards", true),
        ] {
            assert_eq!(Answer::read(a).same(&Answer::read(b)), same, "{a} / {b}");
        }
    }
}
