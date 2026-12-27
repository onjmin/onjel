"""「数回の直しで、教えていない似た場面も直るか」（research/21 の 21.12）の比べる相手：小さな公開モデルに、同じ直しを見せる。

    python -X utf8 research/prototypes/talk_teach_lm.py teach-dev.jsonl モデル 結果.jsonl --shots 5 --draws 0,1,2 [--sample 数] [--gpu]

直しを会話の例として並べ、続きに新しい場面を置いて、18種の返し方の文それぞれの出やすさを比べる。距離を測るためだけに使う。
既定では CPU だけで動く。--gpu を付けたときだけ GPU を使う。
    plain : 出やすさ（1文字片あたりの対数の平均）
    gain  : 出やすさの和から、場面を見せる前の（例だけを見せたときの）出やすさを引いたもの
"""
import argparse, copy, json, os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from m2_pilot import Rng  # noqa: E402

HEAD = '以下は、2人が日本語でチャットの雑談をした記録の抜き書きです。最後の行が、その場に合う返事です。\n\n'
line = lambda s: s.replace('\n', ' ').strip()
scene = lambda r: f"B: {line(r['said'][0])}\nA: {line(r['said'][1])}\nB:"


def pick(state, rows):
    """読んだ状態から rows の行を写す。元の状態は変えない"""
    own = copy.copy(state)
    own.layers = [copy.copy(x) for x in state.layers]
    for layer in own.layers:
        for name, x in list(vars(layer).items()):
            if isinstance(x, (list, dict)): setattr(layer, name, copy.copy(x))
    own.reorder_cache(rows)
    return own


@torch.no_grad()
def main():
    a = argparse.ArgumentParser()
    for name in ('ask', 'model', 'out'): a.add_argument(name)
    a.add_argument('--shots', type=int, default=5)
    a.add_argument('--draws', default='0')
    a.add_argument('--sample', type=int)
    a.add_argument('--batch', type=int, default=8)
    a.add_argument('--rows', type=int, default=9, help='まとめて比べる、返し方の文の数。例を読んだ状態を、この数だけ写す')
    a.add_argument('--most', type=float, default=.7, help='使ってよい GPU のメモリの割合')
    a.add_argument('--threads', type=int, default=8)
    a.add_argument('--gpu', action='store_true')
    a = a.parse_args()
    rows = [json.loads(x) for x in open(a.ask, encoding='utf-8')]
    kinds, rows = rows[0]['kinds'], rows[1:]
    asks = [dict(r, no=i) for i, r in enumerate(r for r in rows if r['use'] == 'ask')]
    if a.sample:
        Rng(0).shuffle(asks)
        asks = asks[:a.sample]
    torch.set_num_threads(a.threads)
    device = 'cuda' if a.gpu else 'cpu'
    if a.gpu: torch.cuda.set_per_process_memory_fraction(a.most)  # 超えたら、遅くなる代わりにエラーで止める
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(device).eval()
    ids = lambda s: tok(s, add_special_tokens=False)['input_ids']
    ends = [ids(' ' + k['say'] + '\n') for k in kinds]
    asks.sort(key=lambda r: len(ids(scene(r))))
    with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
        for draw in map(int, a.draws.split(',')):
            taught = [r for r in rows if r['use'] == 'teach' and r['draw'] == draw]
            seen, some = {}, []
            for r in taught:
                seen[r['kind']] = seen.get(r['kind'], 0) + 1
                if seen[r['kind']] <= a.shots: some.append(r)
            Rng(draw + 1).shuffle(some)
            lead = ids(HEAD + ''.join(scene(r) + ' ' + kinds[r['kind']]['say'] + '\n\n' for r in some))
            start = time.time()
            def after(fronts):
                """lead の後に fronts の1つを読んだときの、18種の文の出やすさ。fronts は、どれも同じ長さにする。
                長さを埋め草で揃えると、前から順に状態を更新していく層で点がずれ、選ぶ答えまで変わった"""
                assert len({len(x) for x in fronts}) == 1
                read = pick(state, torch.zeros(len(fronts), dtype=torch.long, device=device))
                h = model.model(input_ids=torch.tensor(fronts, device=device), past_key_values=read, use_cache=True).last_hidden_state[:, -1:]
                out = torch.zeros(len(fronts), len(ends), device=device)
                for i in range(len(fronts)):
                    for j in range(0, len(ends), a.rows):
                        own = ends[j:j + a.rows]
                        wide, home = max(map(len, own)), torch.full((len(own),), i, device=device)
                        tail = torch.tensor([t + [0] * (wide - len(t)) for t in own], device=device)  # 後ろの埋め草は、前の点に影響しない
                        keep = torch.arange(wide, device=device)[None] < torch.tensor([[len(t)] for t in own], device=device)
                        rest = model.model(input_ids=tail, past_key_values=pick(read, home), use_cache=True).last_hidden_state
                        hidden = torch.cat([h[home], rest[:, :-1]], 1)
                        logp = model.lm_head(hidden).float().log_softmax(-1).gather(-1, tail[..., None])[..., 0]
                        out[i, j:j + a.rows] = (logp * keep).sum(1)
                return out
            state = model.model(input_ids=torch.tensor([lead], device=device), use_cache=True).past_key_values
            print(f'{a.model}\t例 {len(some)}個 {len(lead)}片を読むのに {time.time() - start:.1f}秒', flush=True)
            alone = after([ids('B: …\nA: …\nB:')])[0]
            size, right, start = torch.tensor([len(t) for t in ends], device=device), {'plain': [], 'gain': []}, time.time()
            parts = []
            for r in asks:
                if not parts or len(parts[-1]) == a.batch or len(ids(scene(parts[-1][0]))) != len(ids(scene(r))): parts.append([])
                parts[-1].append(r)
            for part in parts:
                logp = after([ids(scene(r)) for r in part])
                ways = {'plain': logp / size, 'gain': logp - alone}
                for j, r in enumerate(part):
                    for w, s in ways.items(): right[w].append((r['kind'], int(s[j].argmax()) == r['kind']))
                    f.write(json.dumps({'draw': draw, 'shots': a.shots, 'no': r['no'], 'kind': r['kind'], 'scores': {w: [round(x, 3) for x in s[j].tolist()] for w, s in ways.items()}}) + '\n')
                f.flush()
            for w, x in right.items():
                own = [[ok for k, ok in x if k == c] for c in range(len(kinds))]
                own = [o for o in own if o]
                memory = f'\t最大 {torch.cuda.max_memory_allocated() / 2**20:.0f}MB' if a.gpu else ''
                print(f'{a.model}\t直し{a.shots}回\t取り方{draw}\t{w}\t{len(x)}問\t返し方ごとの平均 {100 * sum(sum(o) / len(o) for o in own) / len(own):.1f}%\t{(time.time() - start) / len(asks):.2f}秒/問{memory}', flush=True)


if __name__ == '__main__':
    main()
