//! onjel — 例で意図を受け取り、よく出る手順に名前を付けて育つ系。
//!
//! - [`lang`]   最下層の素子と、1歩ずつ進む実行器
//! - [`search`] 例に合う手順を、安い順に探す
//! - [`mind`]   自己記述（語彙・学び方・採点・改善・監査）
//! - [`improve`] 学び方の自己改善
//! - [`human`]  実験用の、模擬の人間
//! - [`lab`]    実験
//! - [`store`]  版の保存と監査
//! - [`table`]  人間の記録（表）への質問に答える実験
//! - [`talk`]   雑談。相手の発言を読み、何を言うかを決め、直されたら覚える
//! - [`web`]    ブラウザーの画面からの入口

pub mod human;
pub mod improve;
pub mod lab;
pub mod lang;
pub mod mind;
pub mod rng;
pub mod search;
pub mod store;
pub mod table;
pub mod talk;
pub mod web;
