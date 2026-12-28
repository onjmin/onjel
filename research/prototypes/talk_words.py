"""雑談の言葉の部品（research/21 の 21.13）。小さな公開 LLM に、「読む」と「文にする」の2つだけをさせる。何を言うかは決めさせない。

    python -X utf8 research/prototypes/talk_words.py モデル [--gpu] [--keep 控え]

`onjel … --lent "コマンド"` が裏で動かす。標準入力から1行に1つの頼み（JSON）を受け取り、標準出力に答えを返す。
    {"feel": [{"before": [発言…], "own": [文…]}…]} → {"n": 場面の数, "wide": 数の個数} の行と、続けて f32 の並び
    {"weigh": [{"before": [発言…], "says": [返事…]}…]} → {"n": 返事の数の合計, "wide": 数の個数} の行と、続けて f32 の並び
    {"write": [{"before": [発言…], "way": [[見本…]…]}…]} → {"texts": [[見本に沿って書いた文, 自然さ]…]}
    {"more": [{"before": [発言…], "first": 1文目}…]} → {"texts": [[1文目に続ける文, 自然さ]…]}
発言は、相手と onjel が交互に並び、最後が相手。own は、同じ返事でもう言った文。見本は、返事の1文ごとに、人が使った文を並べたもの。
どう返すかと1文目は onjel が決めたもので、部品は変えない。
--keep を付けると、同じ頼みへの答えを控えて使い回す（実験のやり直しを速くするため）。
"""
import argparse, contextlib, copy, hashlib, json, sqlite3, sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROLE = 'あなたは「onjel」という名前の、日本語で雑談する相手です。ふつうの人どうしの会話のように、1〜2文で短く返事をしてください。'
CLERK = ('雑談の返事を文にする係です。「見本」は、似た話をされたときに、ほかの人たちがした返し方です。'
         '見本と同じ気持ち、同じ向きの返事を、相手の話の中身に合わせて書きます。見本の言葉が相手の話に合わないときは、合う言葉に替えます。'
         '自然で短い話し言葉で、1〜2文にします。返事だけを書きます。')
SHOW = [(['傘を電車に忘れてきた'], [['それは残念ですね。', '残念。', '悲しいですね。'], ['大丈夫ですか？', '大丈夫でしたか？']], 'それは残念ですね…。帰りはぬれませんでしたか？'),
        (['好きなお菓子は何？'], [['ラーメンです！', 'お寿司が好きです！'], ['あなたは？', 'そちらはどうですか？']], 'チョコが好きです！あなたは、どんなお菓子が好きですか？'),
        (['週末は釣りに行ってきました', 'いいですね！', '一匹も釣れなかったけどね'], [['あはは。', 'ははは。']], 'あはは、そういう日もありますよね。'),
        (['ハムスターを飼ってるんです'], [['動物はお好きですか？', '猫派ですか？', '犬種はなんですか？']], 'かわいいですね！名前はなんていうんですか？'),
        (['犬が初めてお手をしたんです！'], [['すごい！', 'すごいですね！', 'それはすごい！']], 'すごい！お利口さんですね。')]
DEEP = 16  # 意味を読み取る層。開発用の問題で、12・16・20・24 のうち、いちばんよかった
WIDE = 2048  # 意味の向きの、数の個数


def task(talk, says):
    """係への頼み方。会話と、1文ごとの見本を見せる"""
    who = lambda i: '相手' if (len(talk) - i) % 2 else 'onjel'
    lines = [f'{who(i)}：{s}' for i, s in enumerate(talk)]
    return '\n'.join(lines + [f'{name}：' + ''.join(f'「{x}」' for x in some) for name, some in zip(('見本', '続けて'), says)])


def quicken():
    """順に状態を更新する層は、いつも64文字片ずつまとめて計算する。短い文では無駄が多いので、まとめる数を文の長さに合わせる。結果は変わらない"""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as inner
    slow = inner.torch_chunk_gated_delta_rule
    inner.torch_chunk_gated_delta_rule = lambda query, *x, **kw: slow(query, *x, chunk_size=8 if query.shape[1] <= 8 else 16 if query.shape[1] <= 256 else 64, **kw)


def pick(state, rows):
    """読んだ状態から rows の行を写す。元の状態は変えない"""
    own = copy.copy(state)
    own.layers = [copy.copy(x) for x in state.layers]
    for layer in own.layers:
        for name, x in list(vars(layer).items()):
            if isinstance(x, (list, dict)): setattr(layer, name, copy.copy(x))
        layer.reorder_cache(rows)
    return own


class Words:
    def __init__(self, name, gpu=False, most=.62, threads=8):
        torch.set_num_threads(threads)
        self.device = 'cuda' if gpu else 'cpu'
        if gpu: torch.cuda.set_per_process_memory_fraction(most)  # 超えたら、遅くなる代わりにエラーで止める
        quicken()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if gpu else torch.float32).to(self.device).eval()
        self.end = self.tok.convert_tokens_to_ids('<|im_end|>')
        self.heads = {}

    @contextlib.contextmanager
    def shallow(self):
        """読むだけのときは、途中の層で止める"""
        inner = self.model.model
        whole, norm = inner.layers, inner.norm
        inner.layers, inner.norm = whole[:DEEP], torch.nn.Identity()
        try: yield inner
        finally: inner.layers, inner.norm = whole, norm

    @torch.no_grad()
    def feel(self, scenes, tokens=8000, most=64):
        """場面ごとの、意味の向き（最後の位置の、途中の層の状態）。後ろの埋め草は、前の位置に影響しない"""
        full = [self.chat(ROLE, s['before']) + self.ids(''.join(s['own'])) for s in scenes]
        order, out, at = sorted(range(len(full)), key=lambda i: len(full[i])), None, 0
        with self.shallow() as inner:
            while at < len(order):
                own, wide = [], 1
                while at < len(order) and max(wide, len(full[order[at]])) * (len(own) + 1) <= tokens and len(own) < most:
                    wide = max(wide, len(full[order[at]]))
                    own.append(order[at])
                    at += 1
                h = inner(input_ids=self.tensor([full[i] + [0] * (wide - len(full[i])) for i in own]), use_cache=False).last_hidden_state
                h = h[torch.arange(len(own), device=self.device), self.tensor([len(full[i]) - 1 for i in own])].half().cpu().numpy()
                if out is None: out = np.zeros((len(full), h.shape[1]), np.float16)
                out[own] = h
        return out

    def branch(self, jobs, rows=32):
        """場面を1度だけ読み、そこで言うかもしれない文ごとに枝分かれさせる。まとめて読める組（場面の番号, 状態, 枝）を順に返す"""
        heads = [self.chat(ROLE, j['before']) for j in jobs]
        tails = [[self.ids(s) + [self.end] for s in j['says']] for j in jobs]
        order, at = sorted(range(len(jobs)), key=lambda i: len(heads[i])), 0
        while at < len(order):
            own = [order[at]]
            at += 1
            # 長さの同じ場面は、埋め草なしで一緒に読める
            while at < len(order) and len(heads[order[at]]) == len(heads[own[0]]) and sum(len(tails[i]) for i in own + [order[at]]) <= rows:
                own.append(order[at])
                at += 1
            yield own, [heads[i] for i in own], [(n, k, t) for n, i in enumerate(own) for k, t in enumerate(tails[i])]

    @torch.no_grad()
    def weigh(self, jobs):
        """そこでその返事を言い終えたときの、意味の向き。場面ごとに、返事の数だけ返す"""
        out = [None] * len(jobs)
        with self.shallow() as inner:
            for own, heads, tails in self.branch(jobs):
                state = inner(input_ids=self.tensor(heads), use_cache=True).past_key_values
                wide = max(len(t) for _, _, t in tails)
                h = inner(input_ids=self.tensor([t + [0] * (wide - len(t)) for _, _, t in tails]), past_key_values=pick(state, self.tensor([n for n, _, _ in tails])), use_cache=True).last_hidden_state
                h = h[torch.arange(len(tails), device=self.device), self.tensor([len(t) - 1 for _, _, t in tails])].half().cpu().numpy()
                for n, i in enumerate(own): out[i] = h[[r for r, t in enumerate(tails) if t[0] == n]]
        return out

    def write(self, jobs):
        """onjel が決めた返し方の見本に沿って、相手の話に合う文を書く"""
        more = [{'role': r, 'content': c} for t, w, s in SHOW for r, c in (('user', task(t, w)), ('assistant', s))]
        return self.all([self.chat(CLERK, [task(j['before'], j['way'])], more) for j in jobs], self.chat(CLERK, ['会話'], more), most=48)

    def more(self, jobs):
        """onjel が決めた1文目に続けて、返事を最後まで書く。何も足さないこともある"""
        return self.all([self.chat(ROLE, j['before']) + self.ids(j['first']) for j in jobs], self.chat(ROLE, ['会話']), most=40)

    def all(self, full, base, most, rows=28):
        """full のそれぞれの続きを書く。どれも base と同じ前置きで始まる"""
        same = next(i for i, x in enumerate(zip(*full, base)) if len(set(x)) > 1)
        order, out = sorted(range(len(full)), key=lambda i: len(full[i])), [None] * len(full)
        for k in range(0, len(order), rows):
            own = order[k:k + rows]
            for i, x in zip(own, self.go(base[:same], [full[i][same:] for i in own], most=most)): out[i] = x
        return out

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)['input_ids']

    def chat(self, role, talk, more=()):
        """会話を、モデルの決まった形の文字片の列にする。`talk` は交互の発言で、最後が相手"""
        talk = talk[1 - len(talk) % 2:]  # 相手の発言から始める
        turns = [{'role': 'system', 'content': role}, *more]
        turns += [{'role': ('user', 'assistant')[i % 2], 'content': s} for i, s in enumerate(talk)]
        return self.ids(self.tok.apply_chat_template(turns, add_generation_prompt=True, enable_thinking=False, tokenize=False))

    def tensor(self, x):
        return torch.tensor(x, device=self.device)

    @torch.no_grad()
    def seen(self, head):
        """head を読んだ状態。何度も使う前置きは、控えておく"""
        key = tuple(head)
        if key not in self.heads:
            if len(self.heads) > 3: self.heads.pop(next(iter(self.heads)))
            out = self.model.model(input_ids=self.tensor([head]), use_cache=True)
            self.heads[key] = (out.past_key_values, out.last_hidden_state[:, -1:])
        return self.heads[key]

    @torch.no_grad()
    def go(self, head, tails, most=60, heat=0.0, seed=0):
        """head の後に tails のそれぞれを読ませ、続きを書かせる。(文, 1文字片あたりの出やすさ) を返す。
        長さを埋め草で揃えると状態がずれるので、短いものから先に書き始めさせる"""
        n, short = len(tails), min(map(len, tails))
        state = pick(self.seen(head)[0], torch.zeros(n, dtype=torch.long, device=self.device))
        dice = torch.Generator(self.device).manual_seed(seed)
        feed, wrote, sums, done = self.tensor([t[:short] for t in tails]), [[] for _ in tails], [0.0] * n, [False] * n
        for at in range(short, max(map(len, tails)) + most):
            logp = self.model.lm_head(self.model.model(input_ids=feed, past_key_values=state, use_cache=True).last_hidden_state[:, -1]).float()
            new = torch.multinomial((logp / heat).softmax(-1), 1, generator=dice)[:, 0] if heat else logp.argmax(-1)
            got = logp.log_softmax(-1).gather(-1, new[:, None])[:, 0].tolist()
            new, step = new.tolist(), []
            for i, t in enumerate(tails):
                if at < len(t):
                    step.append(t[at])
                    continue
                if not done[i]:
                    sums[i] += got[i]
                    if new[i] == self.end or len(wrote[i]) >= most: done[i] = True
                    else: wrote[i].append(new[i])
                step.append(self.end if done[i] else new[i])
            if all(done): break
            feed = self.tensor(step)[:, None]
        return [(' '.join(self.tok.decode(w, skip_special_tokens=True).split()), s / (len(w) + 1)) for w, s in zip(wrote, sums)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument('model')
    a.add_argument('--gpu', action='store_true')
    a.add_argument('--keep')
    a = a.parse_args()
    made = []

    def words():
        """控えで足りるあいだは、モデルを読み込まない"""
        if not made: made.append(Words(a.model, a.gpu))
        return made[0]

    db = sqlite3.connect(a.keep or ':memory:')
    db.execute('CREATE TABLE IF NOT EXISTS kept (key TEXT PRIMARY KEY, value BLOB)')
    rules = {'feel': [a.model, a.gpu, ROLE, DEEP], 'weigh': [a.model, a.gpu, ROLE, DEEP], 'write': [a.model, a.gpu, CLERK, SHOW], 'more': [a.model, a.gpu, ROLE]}

    def kept(kind, asks, work, pack, open_):
        """控えにあるものは使い、ないものだけを頼む"""
        keys = [hashlib.sha256(json.dumps([kind, rules[kind], x], ensure_ascii=False).encode()).hexdigest() for x in asks]
        have = {k: db.execute('SELECT value FROM kept WHERE key = ?', (k,)).fetchone() for k in keys}
        new = [i for i, k in enumerate(keys) if have[k] is None]
        if new:
            for i, x in zip(new, work([asks[i] for i in new])):
                have[keys[i]] = (pack(x),)
                if a.keep: db.execute('INSERT OR REPLACE INTO kept VALUES (?, ?)', (keys[i], have[keys[i]][0]))
            db.commit()
        return [open_(have[k][0]) for k in keys]

    out = sys.stdout.buffer
    for line in sys.stdin.buffer:
        ask = json.loads(line)
        what, asks = next(iter(ask.items()))
        work = lambda some: getattr(words(), what)(some)
        if what in ('write', 'more'):
            texts = kept(what, asks, work, lambda x: json.dumps(x, ensure_ascii=False).encode(), json.loads)
            out.write(json.dumps({'texts': texts}, ensure_ascii=False).encode() + b'\n')
        else:
            v = np.concatenate(kept(what, asks, work, lambda x: x.tobytes(), lambda b: np.frombuffer(b, np.float16).reshape(-1, WIDE)))
            out.write(json.dumps({'n': len(v), 'wide': WIDE}).encode() + b'\n' + v.astype('<f4').tobytes())
        out.flush()


if __name__ == '__main__':
    main()
