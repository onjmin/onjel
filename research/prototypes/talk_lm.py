"""雑談の段1（research/21 の 21.9）の比べる相手：小さな公開モデル（19.3 の S 段）。距離を測るためだけに使う。

    python -X utf8 research/prototypes/talk_lm.py 問題.jsonl モデル 結果.jsonl --mode likely|choose [--q4] [--sample 数]

モデルの置き場所は環境変数 HF_HOME で指定する。--sample は、種0で並べ替えた先頭の数だけを解く。
    likely : 会話の続きとして、候補それぞれの出やすさを比べる。会話なしでの出やすさを引いた点も一緒に出す
    choose : 候補に番号を付けて見せ、番号を1つ答えさせる（次の1文字の確率を比べる）
"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from m2_pilot import Rng  # noqa: E402
from wtq_lm import load  # noqa: E402

HEAD = '以下は、2人が日本語でチャットの雑談をした記録です。\n\n'


def names(q):
    """最後の候補を言う人を B とし、交互に名前を付ける"""
    n = len(q['context'])
    return [f"{'AB'[(n - i) % 2 == 0]}: {u}" for i, u in enumerate(q['context'])]


@torch.no_grad()
def follow(tok, model, leads, tails):
    """leads を1回ずつ読み、それぞれの続きとしての、tails[k] の出やすさ（対数の和）を返す。leads は左を、tails は右を埋める"""
    put = lambda x: torch.tensor(x, device=model.device)
    fronts = [tok(x)['input_ids'] for x in leads]
    long, wide = max(map(len, fronts)), max(len(t) for own in tails for t in own)
    seen = put([[0] * (long - len(f)) + [1] * len(f) for f in fronts])
    spot = (seen.cumsum(1) - 1).clamp(min=0)
    front = model.model(input_ids=put([[0] * (long - len(f)) + f for f in fronts]), attention_mask=seen, position_ids=spot, use_cache=True)
    state, last = front.past_key_values, front.last_hidden_state[:, -1:]
    home = put([k for k, own in enumerate(tails) for _ in own])
    state.reorder_cache(home)  # 読んだ状態を、候補の数だけ写す
    flat = [t for own in tails for t in own]
    ids = put([t + [0] * (wide - len(t)) for t in flat])
    keep = torch.arange(wide, device=model.device)[None] < put([[len(t)] for t in flat])
    where = spot[home, -1:] + 1 + torch.arange(wide, device=model.device)[None]
    rest = model.model(input_ids=ids, attention_mask=torch.cat([seen[home], torch.ones_like(ids)], 1), position_ids=where, past_key_values=state, use_cache=True).last_hidden_state
    hidden = torch.cat([last[home], rest[:, :-1]], 1)[keep]
    words, out = ids[keep], torch.zeros(len(flat), device=model.device)
    row = torch.arange(len(flat), device=model.device)[:, None].expand(-1, wide)[keep]
    for i in range(0, len(words), 64):  # 語彙が大きいので、少しずつ
        logp = model.lm_head(hidden[i:i + 64]).float().log_softmax(-1).gather(-1, words[i:i + 64, None])[:, 0]
        out.index_add_(0, row[i:i + 64], logp)
    return out.view(len(tails), -1).tolist()


def likely(tok, model, questions):
    tails = [[tok(' ' + c.replace('\n', ' ') + '\n', add_special_tokens=False)['input_ids'] for c in q['choices']] for q in questions]
    alone = follow(tok, model, [HEAD + 'B:'], [[t for own in tails for t in own]])[0]
    talks = follow(tok, model, [HEAD + '\n'.join(names(q)) + '\nB:' for q in questions], tails)
    return [{'mean': [a / len(t) for a, t in zip(talk, own)], 'gain': [a - b for a, b in zip(talk, alone[i * 10:])]}
            for i, (own, talk) in enumerate(zip(tails, talks))]


@torch.no_grad()
def choose(tok, model, q):
    text = ('2人が日本語でチャットの雑談をしています。会話の続きとして、次に B が言う返事を、候補の中から1つ選んでください。\n\n会話：\n'
            + '\n'.join(names(q)) + '\n\n候補：\n' + '\n'.join(f'{i}. {c}' for i, c in enumerate(q['choices'])) + '\n\n番号（0〜9）だけを答えてください。')
    ids = tok.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True, return_tensors='pt', return_dict=True, enable_thinking=False).to(model.device)
    logits = model(**ids, logits_to_keep=1, use_cache=False).logits[0, -1].float()
    digits = [tok(str(i), add_special_tokens=False)['input_ids'][-1] for i in range(10)]
    return {'digit': logits.log_softmax(-1)[digits].tolist()}


def main():
    a = argparse.ArgumentParser()
    for name in ('ask', 'model', 'out'): a.add_argument(name)
    a.add_argument('--mode', choices=('likely', 'choose'), required=True)
    a.add_argument('--q4', action='store_true')
    a.add_argument('--sample', type=int)
    a.add_argument('--most', type=float, default=.6, help='使ってよい GPU のメモリの割合')
    a.add_argument('--batch', type=int, default=4, help='likely で、まとめて読む問題の数')
    a = a.parse_args()
    with open(a.ask, encoding='utf-8') as f: questions = [json.loads(x) for x in f]
    if a.sample:
        Rng(0).shuffle(questions)
        questions = questions[:a.sample]
    torch.cuda.set_per_process_memory_fraction(a.most)  # 超えたら、遅くなる代わりにエラーで止める
    tok, model = load(a.model, a.q4)[:2]
    model.eval()
    questions.sort(key=lambda q: sum(map(len, q['context'])))  # 長さの近いものをまとめると、埋める分が減る
    start, rows = time.time(), []
    with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
        for i in range(0, len(questions), a.batch):
            some = questions[i:i + a.batch]
            for q, scores in zip(some, likely(tok, model, some) if a.mode == 'likely' else [choose(tok, model, q) for q in some]):
                rows.append((q, scores))
                last = list(scores.values())[-1]  # 点の付け方のうち、開発用で良かったほう
                f.write(json.dumps({'id': q['id'], 'kind': q['kind'], 'answer': q['answer'], 'pick': max(range(10), key=lambda i: last[i]), 'scores': scores}) + '\n')
    each = (time.time() - start) / len(questions)
    for way in rows[0][1]:
        right = lambda k: 100 * sum(max(range(10), key=lambda i: s[way][i]) == q['answer'] for q, s in rows if q['kind'] == k) / max(1, sum(q['kind'] == k for q, _ in rows))
        o, s = right('other'), right('same')
        print(f'{a.model}{" 4ビット" if a.q4 else ""}\t{a.mode}/{way}\t{len(rows)}問\t別の対話 {o:.1f}%\t同じ対話 {s:.1f}%\t平均 {(o + s) / 2:.1f}%\t{each:.2f}秒/問\t最大 {torch.cuda.max_memory_allocated() / 2**20:.0f}MB', flush=True)


if __name__ == '__main__':
    main()
