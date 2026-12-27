"""M2 の試験の問題（research/20 の 20.4 の案 B）を数え、学ぶ問題を抜き出す。

    python -I -X utf8 research/prototypes/m2_split.py data/wtq/v1.0.2 data/m2

    test.jsonl            : 試験の問題。学習用のうち、まだ試験に使っていない表の質問をすべて。
                            網の設定を research/20 に記録した後に、1回だけ測る。
    hold.jsonl            : 網が止める時点と設定を選ぶ問題（m2_hold_tables.txt の118枚）。試運転にも使う
    learn-段-s種.jsonl    : 学ぶ問題。test と hold の表を除いた残りを種で並べ替えた、先頭の 400・1,600・6,400問。
                            同じ種の小さい段は、大きい段の先頭にあたる

1行に1問で、形は wtq_versions.py と同じ（id、question、context、table、answer、canon）。
試験から除く表：素子作り、調整（trial.rs の tuning）、開発用、段3の試験（trial.rs の topics）、取り置きの試験
（holdout.tsv の「試す」）。先に wtq_topics.py と wtq_combos.py で topics.tsv と holdout.tsv を作っておく。
"""
import collections, hashlib, json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_pilot import Rng, rows  # noqa: E402
from wtq_lm import un  # noqa: E402

SIZES, SEEDS = (400, 1600, 6400), (1, 2, 3)


def main():
    data, to = sys.argv[1], sys.argv[2]
    with open(f'{data}/tagged/data/training.tagged', encoding='utf-8') as f:
        head, *rest = [x.rstrip('\n').split('\t') for x in f]
    asked = {r['id']: r for r in (dict(zip(head, x)) for x in rest)}
    context = {i: r['context'] for i, r in asked.items()}
    tables = lambda name: {context[q['id']] for q in rows(f'{data}/data/{name}')}
    with open('data/wtq/topics.tsv', encoding='utf-8') as f: topic = dict(x.rstrip('\n').split('\t') for x in f)
    with open('data/squall/holdout.tsv', encoding='utf-8') as f: roles = [x.rstrip('\n').split('\t') for x in f]
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'm2_hold_tables.txt'), encoding='utf-8') as f: hold = set(f.read().split())

    first, dev = tables('training-before300.tsv'), tables('random-split-1-dev.tsv')
    names = sorted(tables('random-split-1-train.tsv'))
    Rng(7).shuffle(names)
    tuning = set(names[:len(names) // 5])
    third = set()
    for name in set(topic.values()):
        own = sorted(t for t in topic if topic[t] == name)
        Rng(11).shuffle(own)
        third |= set([t for t in own if t not in first | tuning][:-(-len(own) * 3 // 10)])
    held = {context[i] for i, _, role, _ in roles if role == '試す'}

    left = set(context.values())
    count = lambda s: sum(c in s for c in context.values())
    print(f'学習用の全体\t{count(left)}問\t表{len(left)}枚')
    for name, gone in (('素子作り', first), ('調整', tuning), ('開発用', dev), ('段3の試験', third), ('取り置きの試験', held)):
        left -= gone
        print(f'{name}の表（{len(gone)}枚、{count(gone)}問）を除く\t残り {count(left)}問\t表{len(left)}枚')
    assert not hold & left and count(third) == 4209 and len({r[0] for r in roles if r[2] == '試す'}) == 644

    split = lambda s: [un(v) for v in s.split('|')]
    line = lambda i: json.dumps({
        'id': i, 'question': un(asked[i]['utterance']), 'context': context[i], 'table': f"{data}/{context[i].replace('.csv', '.tsv')}",
        'answer': split(asked[i]['targetValue']), 'canon': split(asked[i]['targetCanon'])}, ensure_ascii=False)
    files = {'test': [i for i in asked if context[i] in left], 'hold': [i for i in asked if context[i] in hold]}
    pool = [i for i in asked if context[i] not in left | hold]
    print(f'学ぶ問題の元\t{len(pool)}問\t表{len({context[i] for i in pool})}枚')
    for seed in SEEDS:
        order = pool[:]
        Rng(seed).shuffle(order)
        files.update({f'learn-{n}-s{seed}': order[:n] for n in SIZES})
    os.makedirs(to, exist_ok=True)
    for name, ids in files.items():
        text = ('\n'.join(map(line, ids)) + '\n').encode('utf-8')
        with open(f'{to}/{name}.jsonl', 'wb') as f: f.write(text)
        print(f'{name}.jsonl\t{len(ids)}問\t表{len({context[i] for i in ids})}枚\t{hashlib.sha256(text).hexdigest()[:16]}')
    many = collections.Counter(i for n, ids in files.items() if n.startswith('learn') for i in ids)
    print(f'どれかの段で学ぶ問題\t{len(many)}問')


if __name__ == '__main__': main()
