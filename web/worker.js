// 考えている間も画面が固まらないように、onjel の本体を別のスレッドで動かす
import { open } from "./engine.js?v=dev";

async function load() {
  const file = await fetch("onjel.wasm?v=dev");
  if (!file.ok) throw new Error(`onjel.wasm: ${file.status}`);
  return open(await file.arrayBuffer());
}

// 先に読み込んでおく。読み込めないか、途中で壊れたら捨てて、次に頼まれたときに読み込み直す。
let onjel = load();
onjel.catch(() => {});

self.onmessage = async ({ data }) => {
  try {
    const o = await (onjel ??= load());
    const reply = o.ask(data);
    self.postMessage({ reply, size: o.size });
  } catch (e) {
    onjel = null;
    self.postMessage({ error: String(e) });
  }
};
