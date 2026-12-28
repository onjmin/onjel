"""M4 の3つ目の領域（知識ベースへの質問、KQA Pro）の問題を分ける（research/22.6）。

    python -I -X utf8 research/prototypes/m4_split.py KQA_DIR data/m4

KQA_DIR には kb.json・train.json・val.json を置く。まず、問題と知識ベースの数が論文と合うことを確かめる。出すもの：
  build.jsonl   500問。素子と道具を作るときに見てよい、ただ1つの問題（正しい手順も付ける）
  hold.jsonl    1,000問。相手の設定と止める時点を選ぶ
  learn-N-sS.jsonl  学ぶ問題。N は 400・1,600・6,400、S は種。同じ種の小さい段は、大きい段の先頭にあたる
  test.jsonl    3,000問。1回だけ使う
  spare.jsonl   検証用の残り。使わない
  gold.jsonl    測った後の集計に使う、質問の種類と手順の長さ。どの系にも渡さない
  sha256.txt    照合値
どの系にも、質問と正解だけを渡す。正しい手順と10個の選択肢は、build のほかの一覧には書かない。
正しい手順が同じ問題は、2つの一覧にまたがらないようにする（学ぶ段どうしは除く）。
"""
import collections, hashlib, json, os, random, sys

SIZES, SEEDS = (400, 1600, 6400), (1, 2, 3)
# 論文（arXiv 2007.03875）の表1・表2の数
PAPER = {'学習用': 94376, '検証用': 11797, '種類': 794, 'もの': 16960, '名前': 14471, '関係': 363, '属性': 846, '関係の事実': 415334, '属性の事実': 174539, '事実に付いた条件': 309407}
KINDS = {'Count': 'Count', 'What': 'QueryName', 'QueryName': 'QueryName', 'QueryAttr': 'QueryAttr', 'QueryAttrUnderCondition': 'QueryAttr', 'QueryRelation': 'QueryRelation',
         'QueryAttrQualifier': 'QueryAttrQualifier', 'QueryRelationQualifier': 'QueryRelationQualifier', 'SelectBetween': 'SelectBetween', 'SelectAmong': 'SelectAmong',
         'VerifyStr': 'Verify', 'VerifyNum': 'Verify', 'VerifyYear': 'Verify', 'VerifyDate': 'Verify'}


def check(kb, train, val):
    things = [*kb['entities'].values()]
    lit = [a for e in things for a in e['attributes']]
    rel = [r for e in things for r in e['relations']]
    quals = [k for f in lit + rel for k, vs in f['qualifiers'].items() for _ in vs]
    got = {'学習用': len(train), '検証用': len(val), '種類': len(kb['concepts']), 'もの': len(things),
           '名前': len({x['name'] for x in [*things, *kb['concepts'].values()]}), '関係': len({r['predicate'] for r in rel}),
           '属性': len({a['key'] for a in lit} | set(quals)), '関係の事実': len(rel), '属性の事実': len(lit), '事実に付いた条件': len(quals)}
    for k, n in PAPER.items(): print(k, f'論文 {n}', f'取ったもの {got[k]}', '合う' if n == got[k] else '**違う**', sep='\t')


def main():
    source, out = sys.argv[1:]
    load = lambda name: json.load(open(f'{source}/{name}.json', encoding='utf-8'))
    train, val = load('train'), load('val')
    check(load('kb'), train, val)
    way = lambda q: json.dumps([[f['function'], f['inputs'], f['dependencies']] for f in q['program']], ensure_ascii=False)
    text = lambda q: ' '.join(q['question'].lower().split())
    items = [{'id': f'{name}-{i}', 'way': way(q), 'q': q} for name, some in (('t', train), ('v', val)) for i, q in enumerate(some)]
    val_items = [x for x in items if x['id'][0] == 'v']
    random.Random(0).shuffle(val_items)
    seen, lists = set(), {}

    def take(pool, n):
        """先頭から n 問。先に取った一覧と、手順も質問文も重ならないもの"""
        got, left = [], []
        for x in pool:
            fresh = x['way'] not in seen and text(x['q']) not in seen
            if len(got) < n and fresh:
                got.append(x); seen.update((x['way'], text(x['q'])))
            else: left.append(x)
        return got, left

    lists['test'], spare = take(val_items, 3000)
    lists['spare'] = spare
    seen.update(k for x in spare for k in (x['way'], text(x['q'])))
    pool = [x for x in items if x['id'][0] == 't']
    random.Random(0).shuffle(pool)
    lists['build'], pool = take(pool, 500)
    lists['hold'], pool = take(pool, 1000)
    before = len(pool)
    pool = [x for x in pool if x['way'] not in seen and text(x['q']) not in seen]
    print(f'学ぶ問題のもと\t{len(pool)}\tほかの一覧と重なるので除いた\t{before - len(pool)}')
    for s in SEEDS:
        order = pool[:]
        random.Random(s).shuffle(order)
        for n in SIZES: lists[f'learn-{n}-s{s}'] = order[:n]
    os.makedirs(out, exist_ok=False)
    sums = []
    for name, some in lists.items():
        path = f'{out}/{name}.jsonl'
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            for x in some:
                line = {'id': x['id'], 'question': x['q']['question'], 'answer': x['q']['answer']}
                if name == 'build': line['program'] = x['q']['program']
                f.write(json.dumps(line, ensure_ascii=False) + '\n')
        with open(path, 'rb') as f: sums.append((name, len(some), hashlib.sha256(f.read()).hexdigest()[:16]))
    used = {x['id']: x for some in lists.values() for x in some}
    with open(f'{out}/gold.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for i, x in used.items():
            names = [p['function'] for p in x['q']['program']]
            f.write(json.dumps({'id': i, 'kind': KINDS[names[-1]], 'steps': len(names)}, ensure_ascii=False) + '\n')
    with open(f'{out}/sha256.txt', 'w', encoding='utf-8', newline='\n') as f:
        for row in sums:
            print(*row, sep='\t'); print(*row, sep='\t', file=f)
    common = collections.Counter(x['q']['answer'] for x in lists['hold']).most_common(1)[0]
    print(f'取り置きで、いつも最も多い答え（{common[0]}）を返すと\t{100 * common[1] / len(lists["hold"]):.1f}%')


if __name__ == '__main__': main()
