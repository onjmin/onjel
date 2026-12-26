"""WikiTableQuestions で、分野や操作の組合せを取り置く試験が成り立つかを数える。

1. 分野ごとに、操作を示す語の割合が変わるか（学習用の全問。分野は表の見出しで粗く決める）
2. 人が付けた手順（最初の300問の lambda DCS）に、操作の組合せがどう分布しているか

    python -I -X utf8 research/prototypes/wtq_forms.py data/wtq/v1.0.2
"""
import collections, os, re, sys
D = sys.argv[1]

# 1. 分野ごとの、操作を示す語 ------------------------------------------------
FIELDS = {
    'スポーツ': r'opponent|driver|laps|goals|medal|gold|club|league',
    '芸術': r'album|film|song|director|artist|title|role|episode',
    '政治': r'party|votes|district|elected|candidate|governor|population|county',
}
WORDS = {
    'how many': r'\bhow many\b',
    'first / last': r'\b(first|last)\b',
    'before / after / next など': r'\b(before|after|next|previous|following)\b',
    'most / least / -est': r'\b(most|least|\w+est)\b',
    'more than など': r'\b(more|less|fewer|\w+er) than\b',
    'total / difference / average など': r'\b(total|difference|combined|average)\b',
}
WORDS['どれか'] = '|'.join(WORDS.values())


def header(context):
    path = os.path.join(D, context.replace('.csv', '.tsv'))
    with open(path if os.path.exists(path) else os.path.join(D, context), encoding='utf-8') as f:
        return f.readline().lower()


with open(D + '/data/training.tsv', encoding='utf-8') as f:
    questions = [line.rstrip('\n').split('\t') for line in f][1:]
heads = {c: header(c) for c in {q[2] for q in questions}}
fields = {k: [] for k in FIELDS}
for q in questions:
    own = [k for k, r in FIELDS.items() if re.search(r, heads[q[2]])]
    if len(own) == 1:  # 2つ以上に当たる表と、どれにも当たらない表は使わない
        fields[own[0]].append(q[1].lower())
print('# 1. 質問に含まれる語（%）', f'全{len(questions)}問', {k: len(v) for k, v in fields.items()})
for name, r in WORDS.items():
    print(name, *(f'{k} {100 * sum(bool(re.search(r, x)) for x in v) / len(v):.1f}' for k, v in fields.items()), sep='\t')


# 2. 人が付けた手順の、操作の組合せ --------------------------------------------
def formula(text):
    """targetFormula の中身を、括弧の対応を見て取り出す"""
    at = text.find('(targetFormula')
    if at < 0:
        return None
    depth = 0
    for i in range(at, len(text)):
        depth += {'(': 1, ')': -1}.get(text[i], 0)
        if depth == 0:
            return re.sub(r'\s+', ' ', text[at + 14:i]).strip()


def operations(f):
    ops = set()
    # 「最も多く現れる値」は、onjel では1つの素子で済むので、数える＋最大とは数えない
    common = re.search(r'\(arg(?:max|min)\b.*\(lambda x \(count\b', f)
    if common: ops.add('最も多い値')
    if re.search(r'\(count\b', re.sub(r'\(lambda x \(count\b', '', f)): ops.add('数える')
    if re.search(r'@!?next', f) or '!@next' in f: ops.add('前後の行')
    if re.search(r'\(- ', f): ops.add('差')
    if re.search(r'\((sum|avg)\b', f): ops.add('合計・平均')
    if re.search(r'\((>=?|<=?) ', f): ops.add('大小の条件')
    if re.search(r'\((max|min) ', f): ops.add('最大・最小')
    if '@index' in f: ops.add('先頭・末尾')
    # 並び順でなく値で選ぶもの
    if len(re.findall(r'\(arg(?:max|min)\b', f)) > f.count('@index') + bool(common): ops.add('最大・最小')
    return frozenset(ops)


with open(D + '/data/annotated-all.examples', encoding='utf-8') as f:
    lines = [x for x in f if not x.lstrip().startswith(('#', ';'))]
found = [formula(x) for x in re.split(r'\(example\b', ''.join(lines))[1:]]
found = [operations(x) for x in found if x]
count = collections.Counter(found)
alone = collections.Counter(o for ops in found for o in ops)
print(f'\n# 2. 操作の組合せ 注釈のある{len(found)}問')
print('操作の数', sorted(collections.Counter(map(len, found)).items()))
print('操作ごとの問題数', dict(alone.most_common()))
for ops, n in count.most_common():
    # その組合せを取り置いたとき、同じ操作を他の組合せで経験できる問題数（最も少ない操作で見る）
    rest = min((alone[o] - n for o in ops), default=0)
    print(n, ' ＋ '.join(sorted(ops)) or '引くだけ', f'残る経験 {rest}' if len(ops) > 1 else '', sep='\t')
