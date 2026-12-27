// onjel の本体（src/web.rs を WebAssembly にしたもの）との、文字列の受け渡し

export async function open(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes);
  const { memory, room, ask, free } = instance.exports;
  const view = (at, len) => new Uint8Array(memory.buffer, at, len);
  return {
    ask(request) {
      const sent = new TextEncoder().encode(JSON.stringify(request));
      const to = room(sent.length);
      view(to, sent.length).set(sent);
      // 上の32ビットが返事の場所、下の32ビットが長さ
      const where = BigInt.asUintN(64, ask(to, sent.length));
      const [at, len] = [Number(where >> 32n), Number(where & 0xffffffffn)];
      const reply = JSON.parse(new TextDecoder().decode(view(at, len)));
      free(at, len);
      return reply;
    },
    /** 使っているメモリ（バイト）。増えるだけで、減らない。 */
    get size() {
      return memory.buffer.byteLength;
    },
  };
}
