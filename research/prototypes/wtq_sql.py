"""onjel の手順が正しいかを、SQUALL の SQL と照らして判定する。

onjel が書き出した「中身を入れ替えた表」で SQL も動かし、どの表でも同じ答えなら「正しい手順」とみなす。
考え方は wtq_gold.py と同じで、人の注釈（300問）の代わりに SQL を使う。

    python -I -X utf8 research/prototypes/wtq_sql.py data/wtq/v1.0.2 data/squall/squall.json 手順.jsonl... \
        [--out 判定.tsv] [--only 使う質問の番号.txt] [--without 除く質問の番号.txt]

手順.jsonl は wtq_gold.py が読む形（id、context、orders、programs、chosen、correct）。combo、arm、parts、size、
seed、fold、used_part があれば、条件ごとにまとめる。orders は、別の行（*-orders.jsonl）にあってもよい。

元の表で配布の正解を出さない SQL は使わない。次の表も、答えが1つに決まらないので使わない。
- 並べ替えて1つ選ぶときに同点がある、または入れ子の問い合わせが2つ以上の値を返す
- 空きのマスを数えるかどうかで、数が変わる
- 質問が名指しした値が、入れ替えた後の表に無い
- 合計・平均・最大・最小や、最も多い値を求める相手が1つしかないか、数でないマスを含む（onjel の素子は、このとき答えを返さない。
  どの手順でも同じ値になるので、見分ける役にも立たない）

元の表が年の順などに並んでいると、「前の行」と「1つ前の年」、「先頭」と「最も古い年」は区別できない。人の注釈でも
両方の書き方があるので、並びが一致する列どうしは読み替えてよいことにし、どれかの読み方と、すべての表で合えば正しいとする。
"""
import collections, json, multiprocessing, os, random, re, sqlite3, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_combos import COMPARE, D, S, close, database, fold, table, works  # noqa: E402

LITERAL = ('Literal.String', 'Literal.Number')
LEAST = 4  # 判定に要る、答えの決まる表の数
LEARNED = 20  # B が、経験なしの版をこれだけ（ポイント）上回らなければ、組み替えの割合を読まない
KEYS = ('combo', 'arm', 'parts', 'size', 'seed', 'fold')
TIES = ('id', 'id desc', *(f'(id * {k}) % 1009' for k in (389, 577, 733, 907)))  # 同点のときに選ぶ行の決め方


# SQL の読み方 ----------------------------------------------------------------
def spread(q):
    """「select max ( 列 ) from …」を、並べ替えて1つ選ぶ形に直す。順の読み替えを、同じ規則で扱うため。"""
    out, i = [], 0
    while i < len(q):
        if q[i][1] == 'select' and [t[1] for t in q[i + 2:i + 3] + q[i + 4:i + 6]] == ['(', ')', 'from'] and q[i + 1][1] in ('min', 'max'):
            end, depth = i + 6, 0
            while end < len(q) and depth >= 0:
                depth += (q[end][1] == '(') - (q[end][1] == ')')
                end += depth >= 0
            body = q[i + 5:end]
            if not any(t[1] in ('group', 'order', 'limit', 'intersect', 'union') for t in body):
                way = 'asc' if q[i + 1][1] == 'min' else 'desc'
                out += [q[i], q[i + 3], *spread(body), *(('Keyword', w) for w in ('order', 'by')), q[i + 3], ('Keyword', way), ('Keyword', 'limit'), ('Literal.Number', '1')]
                i = end
                continue
        out.append(q[i])
        i += 1
    return out


def ordering(q):
    """行の順を決めるのに使われている列の場所"""
    out = set()
    for i, (kind, word) in enumerate(q):
        if kind != 'Column': continue
        before, after = [t[1] for t in q[max(0, i - 2):i]], [t[1] for t in q[i + 1:i + 4]]
        if before == ['order', 'by']: out.add(i)
        elif after[:1] and after[0] in (*COMPARE, '=') and after[1:3] == ['(', 'select']:
            inner = i + 4
            if inner < len(q) and q[inner][0] == 'Column' and q[inner][1] == word: out |= {i, inner}
        elif after[:1] and after[0] in COMPARE and i + 2 < len(q) and q[i + 2][0] in LITERAL: out.add(i)
    return out


def replaced(q, key, new):
    """順を決めている列 key を、同じ並びの new に読み替える"""
    at, out, i = ordering(q), [], 0
    while i < len(q):
        if i in at and q[i][1] == key:
            out.append(('Column', new))
            if i + 2 < len(q) and q[i + 1][1] in COMPARE and q[i + 2][0] in LITERAL:
                raw = lambda *words: [('Keyword', w) for w in words]
                out += [q[i + 1], *raw('(', 'select'), ('Column', new), *raw('from', 'w', 'where'), ('Column', key), *raw('='), q[i + 2], *raw(')')]
                i += 2
        else:
            out.append(q[i])
        i += 1
    return out


def direction(values):
    """上から下へ、増え続けるなら1、減り続けるなら−1、どちらでもなければ0。同じ値が続くのは許す。"""
    v = [x for x in values if x is not None]
    if len(v) < max(3, .8 * len(values)) or len(set(v)) < 3: return 0
    pairs = list(zip(v, v[1:]))
    return all(a <= b for a, b in pairs) - all(a >= b for a, b in pairs)


def readings(q, cells):
    """もとの SQL と、元の表では区別できない読み方"""
    rows = [cells[r] for r in sorted(cells)]
    same_way = {'id': 1}
    for n in {n for r in rows for n in r if n.endswith(('_number', '_parsed', '_year'))}:
        v = [r.get(n) for r in rows]
        if direction(v) and None not in v and len(set(v)) == len(v): same_way[n] = direction(v)
    long, out = spread(q), [q]
    for key in {long[i][1] for i in ordering(long)}:
        way = 1 if key == 'id' else direction([r.get(key) for r in rows])
        if not way: continue
        for new, w in sorted(same_way.items()):
            if new != key: out.append(replaced(long, key, new if w == way else f'- {new}'))
    return out


def named(q):
    """質問が名指しした値：（列, 値）"""
    out = []
    for i, (kind, word) in enumerate(q):
        if kind != 'Column' or i + 2 >= len(q): continue
        if q[i + 1][1] in ('=', '!='): out.append((word, q[i + 2]))
        elif q[i + 1][1] == 'in' and q[i + 2][1] == '(': out += [(word, t) for t in q[i + 3:close(q, i + 2)]]
    clean = lambda t: fold(t[1][1:-1].replace("\\'", "'")) if t[0] == 'Literal.String' else float(t[1])
    return [(c, clean(t)) for c, t in out if t[0] in LITERAL]


def gathering(q):
    """値をまとめる SQL なら、まとめる相手が足りているかを調べる SQL"""
    words = [t[1] for t in q]
    if len(q) > 5 and words[1] in ('max', 'min', 'sum', 'avg') and words[2] == '(' and words[4:6] == [')', 'from'] and q[3][0] == 'Column':
        body = q[6:]
        if any(t[1] in ('group', 'order', 'limit', 'intersect', 'union') for t in body): return None
        # 数になったマスが2つ以上あり、数でないマスがない
        head = f'select count ( {words[3]} ) > 1 and count ( {words[3]} ) = count ( * ) from'
        return [('Keyword', w) for w in head.split(' ') if w != words[3]][:3] + [q[3]] + [('Keyword', w) for w in ') > 1 and count ('.split(' ')] + [q[3]] + [('Keyword', w) for w in ') = count ( * ) from'.split(' ')] + body
    if len(q) > 3 and q[1][0] == 'Column' and words[2] == 'from' and 'group' in words and words[words.index('group'):][:3] == ['group', 'by', words[1]]:
        return [('Keyword', w) for w in 'select count ( distinct'.split(' ')] + [q[1]] + [('Keyword', w) for w in ') > 1 from'.split(' ')] + q[3:words.index('group')]
    return None


# SQL を動かす ----------------------------------------------------------------
def variants(q):
    """答えが1つに決まるなら、どれも同じ答えになる書き方"""
    return list(dict.fromkeys(write(q, tie, every) for tie in TIES for every in (False, True)))


def write(q, tie, every):
    """tie：同点と、入れ子が複数の値を返すときに、どの行を選ぶか。every：空きも数えるか。"""
    out, i = [], 0
    level = [{}]
    while i < len(q):
        kind, word = q[i]
        if kind == 'Literal.String':
            word = "'" + fold(word[1:-1].replace("\\'", "'")).replace("'", "''") + "'"
        elif word == '(':
            body = q[i + 1:close(q, i)]
            single = body and body[0][1] == 'select' and (i == 0 or q[i - 1][1] != 'in')
            level.append({'single': single})
            if every and i and q[i - 1][1] == 'count' and len(body) == 1:
                out.append('( * )')
                i = close(q, i) + 1
                level.pop()
                continue
        elif word == ')':
            here = level.pop()
            if here.get('single') and not here.keys() & {'order', 'group', 'limit', 'call'}:
                out.append(f'order by {tie}')
        elif word in ('order', 'group'): level[-1][word] = True
        elif word in ('count', 'sum', 'avg', 'max', 'min') and not level[-1].get('from'): level[-1]['call'] = True
        elif word == 'from': level[-1]['from'] = True
        elif word == 'limit':
            if level[-1].get('order'):
                out.append(f"nulls last , {tie.replace('id', 'min(id)') if level[-1].get('group') else tie}")
            level[-1]['limit'] = True
        out.append(word)
        i += 1
    return ' '.join(out)


def answers(q, cells, orders):
    """表それぞれでの SQL の答え。1つに決まらなければ None。動かない SQL は、全体が None。"""
    names = sorted({t[1].removeprefix('- ') for t in q if t[0] == 'Column'} | {c for c, _ in named(q)} - {'id'})
    names = [n for n in names if n != 'id']
    if not all(re.fullmatch(r'c\d+(_number|_year|_month|_day|_parsed)?', n) for n in names): return None
    # 数だけのマスは、数として比べる（「7週以上」など）
    kinds = [n if n.endswith('_parsed') else f'{n} numeric' for n in names]
    texts, known = variants(q), [(c, v) for c, v in named(q) if c != 'id']
    out = []
    for order in orders:
        rows = [[r + 1] + [cells[order[int(re.match(r'c(\d+)', n)[1]) - 1][r]].get(n) for n in names] for r in range(len(order[0]))]
        there = {(n, v) for row in rows for n, v in zip(names, row[1:])}
        if not all((c, v) in there or (c, f'{v:g}' if isinstance(v, float) else v) in there for c, v in known):
            out.append(None)
            continue
        db = sqlite3.connect(':memory:')
        db.execute(f"create table w ({', '.join(['id integer'] + kinds)})")
        db.executemany(f"insert into w values ({', '.join('?' * (len(names) + 1))})", rows)
        try:
            found = [unique(v[0] for v in db.execute(t)) for t in texts]
        except sqlite3.Error:
            return None
        finally:
            db.close()
        # wtq_gold.py と同じく、表の半分を超える答えは、当たりやすいので使わない
        fine = len({frozenset(f) for f in found}) == 1 and 0 < len(found[0]) <= max(3, len(rows) // 2 + 1)
        out.append(found[0] if fine else None)
    return out


def unique(values):
    """重なりと空きを除いた答え。数は大きさだけを見る（差の向きは、質問では区別されない）。"""
    out = []
    for v in values:
        if v is None: continue
        k = abs(round(float(v), 6)) if isinstance(v, (int, float)) else text(v)
        if k not in out: out.append(k)
    return out


# 答えを比べる ----------------------------------------------------------------
def text(s):
    return re.sub(r'[\W_]+', '', fold(s)) or s.strip()


def numbers(s):
    return [float(n) for n in re.findall(r'\d+(?:\.\d+)?', re.sub(r'(?<=\d),(?=\d{3})', '', s))]


def match(gold, shown):
    if isinstance(gold, float): return any(abs(gold - n) < 1e-4 * max(1, gold) for n in numbers(shown))
    return gold == text(shown)


def same(gold, outs):
    if gold == [0.0]: return outs is None or match(0.0, outs[0])  # onjel は、0件を「答えなし」とする
    if not outs: return False
    shown = {text(o): o for o in outs}.values()
    return len(shown) == len(gold) and all(any(match(g, o) for o in shown) for g in gold)


# 1問を判定する --------------------------------------------------------------
def standard(x, context, orders):
    """判定の物差し：（状態, 読み方ごとの {表の番号: 答え}）"""
    if x is None: return 'SQL がない', []
    if not works(x, database(context)): return 'SQL が正解を出さない', []
    cells, q = table(context), [tuple(t[:2]) for t in x['sql']]
    try:
        whole = [[list(range(len(cells)))] * len(orders[0])]
        sets = [answers(r, cells, whole + orders) for r in readings(q, cells)]
        probe = gathering(q)
        enough = answers(probe, cells, orders) if probe else None
    except IndexError:
        return 'SQL が動かない', []
    if sets[0] is None: return 'SQL が動かない', []
    if sets[0][0] is None: return '答えが1つに決まらない', []
    golds = []
    for i, a in enumerate(sets):
        if a is None or a[0] is None or set(a[0]) != set(sets[0][0]): continue
        gold = {k: v for k, v in enumerate(a[1:]) if v and (enough is None or enough[k] == [1.0])}
        if len(gold) >= LEAST and len({repr(sorted(map(str, v))) for v in gold.values()}) >= 2: golds.append(gold)
        elif i == 0: return '見分けられない', []
    return '調べられた', golds


def judge(job):
    """1つの質問についての、すべての条件の行"""
    qid, places = job
    rows, orders = [], None
    for path, at in places:
        with open(path, 'rb') as f:
            f.seek(at)
            d = json.loads(f.readline())
        orders = d.pop('orders', None) or orders
        if 'chosen' in d or 'programs' in d: rows.append(d)
    x = SQL.get(qid)
    state, golds = standard(x, CONTEXT[qid], orders) if orders else ('入れ替え方がない', [])
    right = lambda p: any(all(same(v, p['outs'][k]) for k, v in g.items()) for g in golds)
    out = {}
    for d in rows:  # 選んだ手順と、探索で見つけた手順は、別の行にあることがある
        r = out.setdefault(tuple(d.get(k) for k in KEYS), {**dict.fromkeys(('correct', 'used', 'chosen', 'both', 'reach')), **{k: d.get(k) for k in KEYS}})
        r.update(id=qid, table=CONTEXT[qid], state=state)
        if 'correct' in d: r['correct'] = bool(d['correct'])
        if 'used_part' in d: r['used'] = d['used_part']
        if golds and 'chosen' in d:
            r['chosen'] = bool(d['chosen']) and right(d['chosen'][0])
            r['both'] = r['chosen'] and bool(d.get('correct'))
        if golds and d.get('programs') is not None: r['reach'] = any(right(p) for p in d['programs'])
    return list(out.values())


def start(sql, context):
    global SQL, CONTEXT
    SQL, CONTEXT = sql, context


def index(paths):
    """質問の番号ごとに、行の場所"""
    out = collections.defaultdict(list)
    for p in paths:
        at = 0
        with open(p, 'rb') as f:
            for line in f:
                m = re.search(rb'(?<!\\)"id":\s*"(nt-\d+)"', line)
                if m: out[m[1].decode()].append((p, at))
                at += len(line)
    return out


# まとめる --------------------------------------------------------------------
def rate(rows, key):
    """割合と、表をひとまとまりとした標準誤差（ポイント）"""
    rows = [(r['table'], float(r[key])) for r in rows if r[key] is not None]
    return '{:.1f}±{:.1f}'.format(*spreading(rows)) if rows else '-'


def spreading(rows):
    mean, by = sum(v for _, v in rows) / len(rows), collections.Counter()
    for t, v in rows: by[t] += v - mean
    return 100 * mean, 100 * sum(v * v for v in by.values()) ** .5 / len(rows)


def verdicts(rows):
    """本番の前に決めた2つの量。どちらも「手順も正しい」割合で、種の平均をとってから、質問どうしで比べる。"""
    value, tables = collections.defaultdict(list), {}
    for r in rows:
        if r['both'] is not None:
            value[r['combo'], r['arm'], bool(r['parts']), r['size'], r['id']].append(r['both'])
            tables[r['id']] = r['table']
    cells = collections.defaultdict(dict)
    for (*k, q), v in value.items(): cells[tuple(k)][q] = sum(v) / len(v)
    arms = sorted({a for _, a, _, _ in cells if a not in (None, 'B', 'blank')})
    print('\n部品の差（部品あり − 統計だけ、95%の幅）\n組合せ', '条件', '経験', '質問', '差', sep='\t')
    for combo, arm, size in sorted({(c, a, n) for c, a, p, n in cells if p and (c, a, False, n) in cells}, key=str):
        x, y = cells[combo, arm, True, size], cells[combo, arm, False, size]
        m, e = spreading([(tables[q], x[q] - y[q]) for q in x.keys() & y.keys()])
        print(combo, arm, size, len(x.keys() & y.keys()), f'{m:+.1f}（{m - 1.96 * e:+.1f}〜{m + 1.96 * e:+.1f}）', sep='\t')
    print('\n組み替えの割合（一度も見せない版の伸び ÷ B の伸び、95%の幅）\n組合せ', '条件', '部品', '経験', '質問', 'B の伸び', '割合', '読み方', sep='\t')
    for combo, arm, parts, size in sorted((k for k in cells if k[1] in arms and (k[0], 'B', *k[2:]) in cells), key=str):
        zero = next((v for (c, a, _, _), v in cells.items() if (c, a) == (combo, 'blank')), None)
        if zero is None: continue
        x, y = cells[combo, arm, parts, size], cells[combo, 'B', parts, size]
        sums = collections.defaultdict(lambda: [0, 0])
        for q in x.keys() & y.keys() & zero.keys():
            sums[tables[q]][0] += x[q] - zero[q]; sums[tables[q]][1] += y[q] - zero[q]
        sums, rng = list(sums.values()), random.Random(0)
        ratio = lambda v: (lambda a, b: a / b if b > 0 else float('nan'))(sum(i for i, _ in v), sum(j for _, j in v))
        many = sorted(ratio(rng.choices(sums, k=len(sums))) for _ in range(2000))
        n = len(x.keys() & y.keys() & zero.keys())
        gain, low, high = 100 * sum(j for _, j in sums) / n, many[49], many[1949]
        verdict = ('決められない（B も身につけていない）' if gain < LEARNED else '組み替えて使えている' if low >= .6 else
                   '経験した組合せを覚えただけ' if high < .3 else '決められない')
        print(combo, arm, parts, size, n, f'{gain:.1f}', f'{ratio(sums):.2f}（{low:.2f}〜{high:.2f}）', verdict, sep='\t')


if __name__ == '__main__':
    args = sys.argv[3:]
    option = lambda name: args.pop(args.index(name) + 1) if name in args else None
    out, only, without = option('--out'), option('--only'), option('--without')
    paths = [a for a in args if not a.startswith('--')]
    with open(S, encoding='utf-8') as f:
        sql = {x['nt']: {k: x[k] for k in ('sql', 'tgt')} for x in json.load(f)}
    with open(D + '/data/training.tsv', encoding='utf-8') as f:
        context = {r[0]: r[2] for r in (x.rstrip('\n').split('\t') for x in list(f)[1:])}
    with multiprocessing.Pool(max(1, min(8, (os.cpu_count() or 2) // 2)), start, (sql, context)) as pool:
        rows = [r for rs in pool.imap(judge, sorted(index(paths).items()), 4) for r in rs]
    for path, keep in ((only, True), (without, False)):
        if path:
            with open(path, encoding='utf-8') as f: ids = set(f.read().split())
            rows = [r for r in rows if (r['id'] in ids) == keep]
    if out:
        with open(out, 'w', encoding='utf-8', newline='\n') as f:
            names = ('id', 'table', *KEYS, 'state', 'correct', 'chosen', 'reach', 'used')
            f.write('\t'.join(names) + '\n')
            show = lambda v: '' if v is None else str(int(v)) if isinstance(v, bool) else str(v)
            for r in rows: f.write('\t'.join(show(r[n]) for n in names) + '\n')
    states = collections.Counter(s for _, s in {(r['id'], r['state']) for r in rows})
    print('質問の数', sum(states.values()), dict(states))
    groups = collections.defaultdict(list)
    for r in rows:
        if r['state'] == '調べられた': groups[tuple(r[k] for k in KEYS[:4])].append(r)
    print(*KEYS[:4], '調べた', '答えが正しい', '手順も正しい', '正しい手順に届いた', sep='\t')
    for k, rs in sorted(groups.items(), key=str):
        print(*('-' if v is None else v for v in k), len({r['id'] for r in rs}), rate(rs, 'correct'), rate(rs, 'both'), rate(rs, 'reach'), sep='\t')
    if any(r['arm'] for r in rows): verdicts([r for r in rows if r['state'] == '調べられた'])
