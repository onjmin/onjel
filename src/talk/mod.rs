//! 雑談の返事を選ぶ実験（research/21 の段1）。会話の途中までを見て、次の返事を候補から1つ選ぶ。
//!
//! 表の実験（[`crate::table`]）と同じく、特徴ごとの重みを経験だけから学び、いちばん確からしい候補を選ぶ。
//! 語の辞書も、話題や言い回しの一覧も持たない。手がかりは、文字の並びと、経験した対話だけ。
//!
//! - [`clue`]  手がかり（一致、形、結び付き、記憶、話題）
//! - [`net`]   言葉の近さを学ぶ小さな網
//! - [`learn`] 重みの学習と、選び方
//! - [`draft`] 書きかけの返事に、選び方と同じ点を付ける
//! - [`speak`] 返事を作る
//! - [`chat`]  雑談の相手をする
//! - [`keep`]  学んだものの書き出しと読み戻し
//! - [`trial`] 実験

pub mod chat;
pub mod clue;
pub mod draft;
pub mod keep;
pub mod learn;
pub mod net;
pub mod speak;
pub mod trial;

use serde::Deserialize;

/// 経験する対話。2人が交互に話す。
#[derive(Clone, Debug, Deserialize)]
pub struct Talk {
    pub id: u32,
    /// 話した2人
    #[serde(default)]
    pub who: Vec<String>,
    pub text: Vec<String>,
}

/// 返事を選ぶ問題
#[derive(Clone, Debug, Deserialize)]
pub struct Question {
    pub id: String,
    /// 混ぜた返事の取り方（other：別の対話、same：同じ対話の後のほう）
    pub kind: String,
    pub context: Vec<String>,
    pub choices: Vec<String>,
    pub answer: usize,
}
