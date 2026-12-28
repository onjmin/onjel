//! onjel — 例で意図を受け取り、よく出る手順に名前を付けて育つ系。
//!
//! - [`lang`]   最下層の素子と、1歩ずつ進む実行器
//! - [`search`] 例に合う手順を、安い順に探す
//! - [`mind`]   自己記述（語彙・学び方・採点・改善・監査）
//! - [`improve`] 学び方の自己改善
//! - [`human`]  実験用の、模擬の人間
//! - [`lab`]    実験
//! - [`store`]  版の保存と監査
//! - [`words`]  文を語に分け、語の珍しさを数える
//! - [`domain`] 領域と、学ぶ核のあいだの約束
//! - [`guide`]  経験に導かれる探索
//! - [`learn`]  質問と正解だけから学ぶ
//! - [`table`]  人間の記録（表）への質問に答える実験
//! - [`kb`]     知識ベースへの質問に答える実験
//! - [`rival`]  学び方を比べる相手（一から学ぶ小さな網）に、同じ探し方をさせる。実験だけで使う
//! - [`talk`]   雑談。相手の発言を読み、何を言うかを決め、直されたら覚える
//! - [`web`]    ブラウザーの画面からの入口

pub mod domain;
pub mod guide;
pub mod human;
pub mod improve;
pub mod kb;
pub mod lab;
pub mod lang;
pub mod learn;
pub mod mind;
pub mod rival;
pub mod rng;
pub mod search;
pub mod store;
pub mod table;
pub mod talk;
pub mod web;
pub mod words;
