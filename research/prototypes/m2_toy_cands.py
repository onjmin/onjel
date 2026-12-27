"""N2 の動作確認だけに使う、仮の候補を作る（research/20.11）。M2 の測定には使わない。

本物の候補は、onjel の探索が経験なしの順で並べた手順で、表の実験のセッションに書き出してもらう（#10 の3）。
それまで N2 の網を動かして確かめるため、同じ形（research/20.11）の候補を Python で作る。
素子は onjel の一部（全行・値の行・先頭・末尾・次の行・前の行・最大の行・最小の行・出す・数として・数える・合計・差）を
まねただけで、結び付けも「表の値が質問にそのまま出てくる」だけ。費用も手で決めた目安で、onjel の経験なしの順とは違う。

  python -I -X utf8 m2_toy_cands.py DATA_DIR OUT.jsonl LIST [LIST ...] [--k 256]
    LIST : 質問の一覧（配布の TSV、または1行1つの番号）
"""
import argparse, math, os, re, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_lm import table  # noqa: E402
from m2_n1 import index  # noqa: E402
import json  # noqa: E402

STEP = 3.0  # 素子1つあたりの費用（ビット、目安）


def norm(s):
    return ' '.join(re.findall(r'\w+', s.lower()))


def number(s):
    t = s.replace(',', '').strip()
    m = re.match(r'^-?\d+(\.\d+)?', t)
    return float(m.group()) if m else None


def show(x):
    return str(int(x)) if x == int(x) else f'{x:.6g}'


def text(steps):
    return ' '.join(s[0] if len(s) == 1 else f'{s[0]}[{s[1]}]' if len(s) == 2 else f'{s[0]}[{s[1]}={s[2]}]' for s in steps)


def candidates(question, head, body, k):
    w = len(head)
    col = math.log2(max(w, 1))
    q = ' ' + norm(question) + ' '
    found = {}
    for c in range(w):
        for v in {r[c] for r in body}:
            n = norm(v)
            if len(n) >= 2 and f' {n} ' in q:
                found[(c, v)] = n
    anchors = sorted(found, key=lambda a: -len(found[a]))[:8]
    val = col + math.log2(len(anchors) + 1)
    nums = [c for c in range(w) if body and sum(number(r[c]) is not None for r in body) * 2 >= len(body)]
    out = []

    def add(cost, steps, answer):
        if answer and all(a.strip() for a in answer):
            out.append({'cost': round(cost, 3), 'steps': steps, 'text': text(steps), 'answer': answer})

    add(2 * STEP, [['全行'], ['数える']], [str(len(body))])
    for c2 in range(w):
        if body:
            add(3 * STEP + col, [['全行'], ['先頭'], ['出す', head[c2]]], [body[0][c2]])
            add(3 * STEP + col, [['全行'], ['末尾'], ['出す', head[c2]]], [body[-1][c2]])
    for c in nums:
        vals = [(number(r[c]), i) for i, r in enumerate(body) if number(r[c]) is not None]
        hi, lo = max(vals)[1], min(vals)[1]
        add(4 * STEP + col, [['全行'], ['出す', head[c]], ['数として'], ['合計']], [show(sum(v for v, _ in vals))])
        for c2 in range(w):
            add(3 * STEP + 2 * col, [['全行'], ['最大の行', head[c]], ['出す', head[c2]]], [body[hi][c2]])
            add(3 * STEP + 2 * col, [['全行'], ['最小の行', head[c]], ['出す', head[c2]]], [body[lo][c2]])
    for c, v in anchors:
        rows = [i for i, r in enumerate(body) if r[c] == v]
        add(2 * STEP + val, [['値の行', head[c], found[(c, v)]], ['数える']], [str(len(rows))])
        for c2 in range(w):
            if c2 != c:
                add(2 * STEP + val + col, [['値の行', head[c], found[(c, v)]], ['出す', head[c2]]], [body[i][c2] for i in rows])
            if rows[0] + 1 < len(body):
                add(3 * STEP + val + col, [['値の行', head[c], found[(c, v)]], ['次の行'], ['出す', head[c2]]], [body[rows[0] + 1][c2]])
            if rows[0] > 0:
                add(3 * STEP + val + col, [['値の行', head[c], found[(c, v)]], ['前の行'], ['出す', head[c2]]], [body[rows[0] - 1][c2]])
    for i, (c, v) in enumerate(anchors):
        for c1, v1 in anchors[i + 1:]:
            if c1 != c:
                continue
            for c2 in nums:
                a = [number(r[c2]) for r in body if r[c] == v]
                b = [number(r[c2]) for r in body if r[c] == v1]
                if a and b and a[0] is not None and b[0] is not None:
                    add(5 * STEP + 2 * val + 2 * col,
                        [['値の行', head[c], found[(c, v)]], ['出す', head[c2]], ['値の行', head[c], found[(c, v1)]], ['出す', head[c2]], ['差']],
                        [show(abs(a[0] - b[0]))])
    out.sort(key=lambda x: (x['cost'], x['text']))
    seen, kept = set(), []
    for x in out:
        if x['text'] not in seen:
            seen.add(x['text']); kept.append(x)
    return kept[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('lists', nargs='+')
    ap.add_argument('--k', type=int, default=256)
    a = ap.parse_args()
    idx = index(a.data)
    ids = []
    for p in a.lists:
        L = [l.split('\t')[0].strip() for l in open(p, encoding='utf-8').read().split('\n')]
        ids += [i for i in (L[1:] if L and L[0] == 'id' else L) if i]
    ids = list(dict.fromkeys(ids))
    cache = {}
    n = 0
    with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
        for i in ids:
            question, path, context, _ = idx[i]
            if path not in cache:
                cache[path] = table(path)
            head, body = cache[path]
            cs = candidates(question, head, body, a.k)
            n += len(cs)
            f.write(json.dumps({'id': i, 'context': context, 'work': 0, 'candidates': cs}, ensure_ascii=False) + '\n')
    print(f'{len(ids)}問、候補は平均 {n / max(len(ids), 1):.1f}個', file=sys.stderr)


if __name__ == '__main__':
    main()
