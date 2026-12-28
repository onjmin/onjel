"""M2 の判定：onjel と N2 の答えを公式の採点で採点し、段ごとに、正答率の差の95%の幅を出す（research/20.5）。

    python -I -X utf8 research/prototypes/m2_judge.py data/wtq/v1.0.2 data/m2/test.jsonl onjelの出力のフォルダ 400=N2の答え 1600=N2の答え 6400=N2の答え

N2 の答えは「…s{}.test.jsonl」のように、抜き出しの種（1〜3）の場所を {} で書く。どちらも、1行に id と pred（答えの文字列のリスト）。
差は、質問ごとに種3つの正誤を平均してから引き、同じ表の質問をひとまとまりとして見積もる。下限が0を超えれば、その段で上回る。
合格は、どれか1段で上回ること。
"""
import json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_lm import official  # noqa: E402
from wtq_m1 import lines, mean  # noqa: E402

SEEDS = (1, 2, 3)


def main():
    data, asked, folder, *stages = sys.argv[1:]
    E, asked = official(data), lines(asked)
    context = {i: q['context'] for i, q in asked.items()}
    gold = {i: E.to_value_list(q['answer'], q['canon']) for i, q in asked.items()}

    def right(path):
        got = lines(path)
        if got.keys() != asked.keys(): raise SystemExit(f'{path}: 質問が一覧と違います')
        return {i: int(bool(d['pred']) and E.check_denotation(gold[i], E.to_value_list(d['pred']))) for i, d in got.items()}

    show, won = lambda x: '{:.1f} ±{:.1f}'.format(*x), []
    print(f'{len(asked)}問、表{len(set(context.values()))}枚')
    print('学ぶ問題', 'onjel', 'N2', 'onjel − N2', '95%の幅', '判定', '種ごとの差', '種ごとの正答率（onjel／N2）', '片方だけ正解（onjel／N2、種の平均）', sep='\t')
    for stage in stages:
        n, path = stage.split('=', 1)
        a = [right(f'{folder}/{n}-s{s}.jsonl') for s in SEEDS]
        b = [right(path.format(s)) for s in SEEDS]
        each = lambda v: {i: sum(x[i] for x in v) / len(v) for i in asked}
        rate = lambda x: 100 * sum(x.values()) / len(x)
        x, y = each(a), each(b)
        m, h = mean({i: x[i] - y[i] for i in asked}, context)
        won.append(m - h > 0)
        only = [sum(p[i] > q[i] for p, q in zip(u, v) for i in asked) / len(SEEDS) for u, v in ((a, b), (b, a))]
        print(n, show(mean(x, context)), show(mean(y, context)), f'{m:+.1f} ±{h:.1f}', f'{m - h:+.2f} 〜 {m + h:+.2f}', '上回る' if won[-1] else '下回る' if m + h < 0 else '差が見分けられない',
              '、'.join(f'{rate(p) - rate(q):+.1f}' for p, q in zip(a, b)), '、'.join(f'{rate(p):.1f}／{rate(q):.1f}' for p, q in zip(a, b)), '{:.0f}／{:.0f}'.format(*only), sep='\t')
    print('合格（どれか1段で上回る）' if any(won) else '不合格（どの段でも上回らない）')


if __name__ == '__main__': main()
