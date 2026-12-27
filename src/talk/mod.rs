//! 雑談をする（research/21 の 21.12）。
//!
//! 1. 読む：相手の発言を、「こう返されやすい話」という印の集まりに直す（[`net`]、[`form`]）
//! 2. 決める：印から、返し方を決める。人に直されたことは、印ごとの点として足す（[`decide`]）
//! 3. 言う：決めた返し方の中から、何人もが使った文を選ぶ（[`lines`]）
//!
//! 語の辞書も、話題や返し方の一覧も持たず、どれも経験した対話から見つける。
//! 人が書いた知識は、文の終わりの記号、文字の種類（漢字・カタカナ・英数字）、丁寧の「お」「ご」だけ（[`text`]）。

pub mod chat;
pub mod decide;
pub mod form;
pub mod keep;
pub mod lines;
pub mod net;
pub mod record;
pub mod text;
pub mod trial;
pub mod voice;
pub mod weigh;

use serde::Deserialize;

/// 経験する対話。2人が交互に話す。
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Talk {
    pub id: u32,
    /// 話した2人
    #[serde(default)]
    pub who: Vec<String>,
    pub text: Vec<String>,
    /// 返事としては学ばない発言の番号。試験で、まだ教わっていない返し方を作るときに使う
    #[serde(default)]
    pub hide: Vec<usize>,
}
