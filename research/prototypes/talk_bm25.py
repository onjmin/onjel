"""雑談の段1（research/21 の 21.9）の比べる相手：語の一致だけの検索。

    python -I -X utf8 research/prototypes/talk_bm25.py 学ぶ対話.jsonl 対話の数 問題.jsonl [結果.jsonl 設定の番号]

設定の番号を省くと、すべての設定の正答率を並べる（開発用だけで使う）。学ぶ対話から数えるのは、文字の並びの
珍しさと、発言の長さの平均だけ。候補の返事を文書、会話の最後の何発言かを問い合わせとみなし、BM25 で順位を付ける。
"""
import collections, itertools, json, math, sys, unicodedata
from concurrent.futures import ProcessPoolExecutor

SETS = [(n, last, b) for n in ((1, 2), (2, 3), (1, 2, 3)) for last in (1, 2, 4, 99) for b in (.3, .75)]  # 並びの長さ、見る発言の数、長さの補正


def grams(text, sizes):
    s = unicodedata.normalize('NFKC', text).strip().lower()
    return collections.Counter(s[i:i + n] for n in sizes for i in range(len(s) - n + 1))


def score(q, setup, count, total, usual):
    sizes, last, b = setup
    asked = set().union(*(grams(t, sizes) for t in q['context'][-last:]))
    out = []
    for c in q['choices']:
        g = grams(c, sizes)
        k = 1.2 * (1 - b + b * sum(g.values()) / usual)
        out.append(sum(math.log(1 + (total - count[x] + .5) / (count[x] + .5)) * f * 2.2 / (f + k) for x, f in g.items() if x in asked))
    return out


def tried(args):
    setup, talks, questions = args
    count, total, chars = collections.Counter(), 0, 0
    for t in talks:
        for u in t:
            g = grams(u, setup[0])
            count.update(g.keys()); total += 1; chars += sum(g.values())
    scores = [score(q, setup, count, total, chars / total) for q in questions]
    return setup, scores


def main():
    path, size, asked = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with open(path, encoding='utf-8') as f: talks = [json.loads(x)['text'] for x in itertools.islice(f, size)]
    with open(asked, encoding='utf-8') as f: questions = [json.loads(x) for x in f]
    pick = lambda s: max(range(len(s)), key=lambda i: s[i])
    kinds = ('other', 'same')
    rate = lambda scores, kind: 100 * sum(pick(s) == q['answer'] for s, q in zip(scores, questions) if q['kind'] == kind) / sum(q['kind'] == kind for q in questions)
    chosen = [SETS[int(sys.argv[5])]] if len(sys.argv) > 5 else SETS
    with ProcessPoolExecutor(12) as pool:
        for setup, scores in pool.map(tried, [(s, talks, questions) for s in chosen]):
            a, b = (rate(scores, k) for k in kinds)
            print(f'{SETS.index(setup)}\t{setup}\t{size}対話\t別の対話 {a:.1f}%\t同じ対話 {b:.1f}%\t平均 {(a + b) / 2:.1f}%', flush=True)
            if len(sys.argv) > 5:
                with open(sys.argv[4], 'w', encoding='utf-8', newline='\n') as f:
                    for q, s in zip(questions, scores): f.write(json.dumps({'id': q['id'], 'kind': q['kind'], 'answer': q['answer'], 'pick': pick(s), 'scores': s}) + '\n')


if __name__ == '__main__':
    main()
