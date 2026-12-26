"""段3の集計。onjel experiment topics が書き出した1問ごとの正誤を読み、2つの問いの数字を出す。

    python -X utf8 research/prototypes/wtq_stage3.py 書き出し先の接頭辞
誤差は表をひとまとまりとした再標本化（1000回）の標準誤差。
"""
import collections, glob, json, random, sys
R = [json.loads(l) for f in sorted(glob.glob(glob.escape(sys.argv[1])+'-*-answers.jsonl')) for l in open(f, encoding='utf-8')]
seeds = {r['seed'] for r in R}; sizes = sorted({r['size'] for r in R}); topics = sorted({r['topic'] for r in R})
key = lambda r: (r['kind'], r['parts'], r['size'])
T = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0])); of = {}; W = collections.defaultdict(list); Q = collections.defaultdict(set)
for r in R:
    c = T[r['table']][key(r)]; c[0] += r['correct']; c[1] += 1; of[r['table']] = r['topic']; W[key(r)].append(r['work']); Q[r['topic']].add(r['id'])
def mean(ts, k):
    a = sum(T[t][k][0] for t in ts); b = sum(T[t][k][1] for t in ts); return a/b if b else 0.0
def boot(f, ts, n=1000):
    g = random.Random(0); v = []
    for _ in range(n):
        v.append(f([g.choice(ts) for _ in ts]))
    m = sum(v)/n; return (sum((x-m)**2 for x in v)/n)**.5, sorted(v)[25], sorted(v)[974]
blank, most = ('across', True, 0), sizes[-1]
A, B = ('across', True, most), ('within', True, most)
print(f'測る問題 {sum(len(q) for q in Q.values())}問、表 {len(T)}枚、乱数の種 {sorted(seeds)}')
print('\n■ 問い1：分野をまたぐか（学ぶ問題はどちらも', most, '問）\n分野\t問題\t経験なし\tA:未経験の分野\tB:経験した分野\t差 B−A\t引き継ぎの割合')
for name in topics + ['全体']:
    ts = sorted(t for t in T if name in (of[t], '全体'))
    part = lambda s: (mean(s, A)-mean(s, blank))/max(mean(s, B)-mean(s, blank), 1e-9)
    gap = lambda s: mean(s, B)-mean(s, A)
    e, lo, hi = boot(part, ts); n = sum(len(Q[x]) for x in topics if name in (x, '全体'))
    print(f'{name}\t{n}\t{mean(ts, blank):.1%}\t{mean(ts, A):.1%}\t{mean(ts, B):.1%}\t{gap(ts)*100:+.1f} ±{boot(gap, ts)[0]*100:.1f}\t{part(ts):.2f} ({lo:.2f}〜{hi:.2f})')
print('\n■ 問い2：部品は効くか（未経験の分野）\n経験\t部品あり\t統計だけ\t差（ポイント）\t仕事量 あり/だけ\t種ごとの差')
ts = sorted(T); av = lambda k: sum(W[k])/len(W[k])
for n in sizes[1:]:
    p, q = ('across', True, n), ('across', False, n); d = lambda s: mean(s, p)-mean(s, q)
    each = []
    for s in sorted(seeds):
        c = collections.Counter((r['parts'], r['correct']) for r in R if r['kind'] == 'across' and r['size'] == n and r['seed'] == s)
        each.append(100*(c[True, True]/(c[True, True]+c[True, False]) - c[False, True]/(c[False, True]+c[False, False])))
    e, lo, hi = boot(d, ts)
    print(f'{n}\t{mean(ts, p):.1%}\t{mean(ts, q):.1%}\t{d(ts)*100:+.1f} ±{e*100:.1f} ({lo*100:+.1f}〜{hi*100:+.1f})\t{av(p):.0f}/{av(q):.0f}\t' + ' '.join(f'{x:+.1f}' for x in each))
p, q = [lambda s, n=n: (mean(s, ('across', True, n))-mean(s, ('across', False, n))) for n in (sizes[1], most)]
e, lo, hi = boot(lambda s: q(s)-p(s), ts)
print(f'差の開き（{sizes[1]}問→{most}問） {(q(ts)-p(ts))*100:+.1f} ±{e*100:.1f} ({lo*100:+.1f}〜{hi*100:+.1f})')
