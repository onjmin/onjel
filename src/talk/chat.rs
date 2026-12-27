//! 雑談の相手をする。これまでのやり取りを覚え、同じことを2度言わない。

use super::speak::{Config, HELLO, Look, Reply, Voice, tidy};
use std::collections::HashSet;

/// これより短い文（「そうですね」など）は、くり返してもよい
const SHORT: usize = 8;

pub struct Chat {
    /// 挨拶から始まる、交互の発言。最後は onjel の発言
    said: Vec<String>,
    /// もう言った文
    told: HashSet<String>,
    look: Look,
}

impl Default for Chat {
    fn default() -> Self {
        Chat { said: HELLO.map(String::from).to_vec(), told: HashSet::new(), look: Look::default() }
    }
}

/// 記号を除いた、文ごとの中身
fn sentences(text: &str) -> Vec<String> {
    let bare = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).collect::<String>();
    tidy(text).split(['。', '！', '？', '…', '♪']).map(bare).filter(|s| s.chars().count() >= SHORT).collect()
}

impl Chat {
    /// 返事の案を、よい順に。もう言った文が入ったものは除く
    pub fn ideas(&mut self, voice: &Voice, config: &Config, message: &str) -> Vec<Reply> {
        let context: Vec<String> = self.said.iter().cloned().chain([message.to_string()]).collect();
        let mut out = voice.say(&context, config, &mut self.look);
        out.retain(|r| sentences(&r.text).iter().all(|s| !self.told.contains(s)));
        out
    }

    /// 返事をして、やり取りを覚える
    pub fn answer(&mut self, voice: &Voice, config: &Config, message: &str) -> String {
        let reply = self.ideas(voice, config, message).into_iter().next().map_or("…".into(), |r| r.text);
        self.told.extend(sentences(&reply));
        self.said.extend([message.to_string(), reply.clone()]);
        reply
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::talk::speak::tests::voice;

    #[test]
    fn does_not_say_the_same_thing_twice() {
        let (v, mut chat) = (voice(), Chat::default());
        let replies = [(); 2].map(|_| chat.answer(&v, &Config::default(), "すいかが好きです"));
        assert_eq!(replies[0], "すいかはおいしいですね");
        assert_ne!(replies[1], replies[0]);
    }
}
