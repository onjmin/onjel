// 公開の前の確認：組み立てた onjel.wasm が、画面と同じ受け渡しで動くか（node web/check.mjs）
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { open } from "./engine.js";

const onjel = await open(await readFile(new URL("onjel.wasm", import.meta.url)));
const chat = { mind: null, lessons: [], examples: [], text: false, program: null, budget: 3_000_000 };
const say = (message, more) => onjel.ask({ kind: "say", chat: { ...chat, ...more }, message });

const words = say('"おんじぇる" -> "るぇじんお"');
assert.equal(words.found.program, "rev");
assert.equal(say('"たけやぶ"', { program: "rev" }).output, '"ぶやけた"');
assert.equal(say("こんにちは").kind, "unread");

// 小さな手順を先に教えて次の版にすると、解けなかった課題が解ける
const sum = "[1,2,3,4] -> 6\n[5,8,10] -> 18\n[6,6,1,4] -> 16\n[1,3,5] -> 0";
assert.equal(say(sum).found, null);
const even = say("[1,2,3,4,5,6] -> [2,4,6]\n[7,8,10] -> [8,10]");
const lessons = [{ name: "偶数だけ残す", program: even.found.program, examples: even.examples }];
const { draft } = onjel.ask({ kind: "build", mind: null, lessons });
assert.equal(say(sum, { mind: draft.mind, lessons }).found.program, "[ 1 + 2 % ]keep sum");
console.log("onjel.wasm は動いています");
