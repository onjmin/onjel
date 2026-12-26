"""取り置く操作の組合せを決めるため、SQUALL の SQL を「行の選び方 × 選んだ行の使い方」に直して数える。

- 分け方は onjel の素子（src/table/lang.rs）に合わせる。1つの素子で済むものは、組合せと数えない
  （例：最も多く現れる値を問う質問は、SQL では数えて並べるが、onjel では素子「最も多い値」1つ）。
- 組合せは、入れ子の内側も含めて拾う。取り置くときは、どこかに含む質問をすべて学習から除く。
- 使うのは外側の評価だけ。onjel には見せない。

    python -I -X utf8 research/prototypes/wtq_combos.py data/wtq/v1.0.2 data/squall/squall.json [組合せ.tsv [分け方.tsv]]
"""
import collections, hashlib, json, multiprocessing, os, re, sqlite3, sys, unicodedata
D, S = sys.argv[1:3]
CLAUSES = ('select', 'from', 'where', 'group', 'order', 'having', 'limit')
COMPARE = ('>', '<', '>=', '<=')


class Unknown(Exception):
    """この分け方では扱えない SQL"""


# SQL を読む ------------------------------------------------------------------
def close(q, i):
    """i にある開き括弧と対になる、閉じ括弧の場所"""
    depth = 0
    for j in range(i, len(q)):
        depth += (q[j][1] == '(') - (q[j][1] == ')')
        if depth == 0:
            return j
    raise Unknown('括弧')


def inner(q):
    """直下にある入れ子の問い合わせ"""
    out, i = [], 0
    while i < len(q):
        if q[i][1] == '(':
            j = close(q, i)
            body = q[i + 1:j]
            out += [body] if body and body[0][1] == 'select' else inner(body)
            i = j
        i += 1
    return out


def split(q, at):
    """括弧の外にある語で区切る"""
    parts, i = [[]], 0
    while i < len(q):
        if q[i][1] == '(':
            j = close(q, i)
            parts[-1] += q[i:j + 1]
            i = j
        elif q[i][0] == 'Keyword' and q[i][1] in at:
            parts.append([q[i]])
        else:
            parts[-1].append(q[i])
        i += 1
    return parts


def words(q):
    """括弧の外にある語"""
    return [t[1] for part in split(q, ()) for t in outside(part)]


def outside(q):
    out, i = [], 0
    while i < len(q):
        if q[i][1] == '(':
            i = close(q, i)
        else:
            out.append(q[i])
        i += 1
    return out


def condition(c):
    """条件1つを、行の選び方に直す。None は、絞っていないのと同じ。"""
    if c and c[0][1] == '(' and close(c, 0) == len(c) - 1:
        return conditions(c[1:-1])
    w = words(c)
    sub = inner(c)
    if 'is' in w:
        return set() if 'not' in w else {'空き'}
    if sub:
        if '=' in w and ('+' in w or '-' in w): return {'前後の行'}
        if '=' in w or 'in' in w: return {'端の値'} if use(sub[0]) == '端' else {'同じ値'}
        if '!=' in w: return {'除く'}
        if any(x in w for x in COMPARE): return {'ほかの行と比べる'}
        raise Unknown('条件')
    if 'in' in w: return {'または'}
    if '!=' in w: return {'除く'}
    if any(x in w for x in COMPARE): return {'大小'}
    if '=' in w:
        if w[0] == 'id': return {'位置'}
        return {'列どうし'} if sum(t[0] == 'Column' for t in outside(c)) > 1 else {'値'}
    raise Unknown('条件')


def conditions(q):
    parts = split(q, ('and', 'or'))
    out = set()
    for p in parts:
        joined = p and p[0][1] in ('and', 'or')
        if joined and p[0][1] == 'or': out.add('または')
        out |= condition(p[1:] if joined else p)
    return out


def clauses(q):
    out = {}
    for part in split(q, CLAUSES):
        if part:
            if part[0][1] not in CLAUSES or part[0][1] in out: raise Unknown('節')
            out[part[0][1]] = part[1:]
    return out


def use(q):
    """選んだ行の使い方"""
    c = clauses(q)
    head = c['select']
    call = {head[i][1] for i in range(len(head) - 1) if head[i + 1][1] == '('}
    w = words(head)
    if inner(head):
        if any(x in w for x in COMPARE + ('=',)): return '比べて答える'
        return '差' if '-' in str(head) else 'その他'
    if '-' in w or 'abs' in call: return '差'
    if '+' in w or '/' in w: return 'その他'
    if 'group' in c:
        by = c.get('order', [])
        if 'limit' in c and any(t[1] == 'count' for t in by): return '最も多い値'
        return 'その他'
    if 'count' in call: return '数える'
    if call & {'sum', 'avg'}: return '合計・平均'
    if call & {'max', 'min'}: return '端'
    if 'order' in c and 'limit' in c:
        return 'その他' if any(t[1] in ('count', 'sum') for t in c['order']) else '端'
    return '出す'


def pairs(q):
    """（行の選び方、使い方）の組。入れ子の内側の分も含む。先頭が一番外側。"""
    if any(t[1] in ('intersect', 'union', 'having') for t in q): raise Unknown('集合の演算')
    c = clauses(q)
    pick, how = conditions(c['where']) if 'where' in c else set(), use(q)
    if 'ほかの行と比べる' in pick and how == '端':  # 「〜より大きいもののうち最小」は、次の行のこと
        pick, how = pick - {'ほかの行と比べる'} | {'前後の行'}, '出す'
    if '位置' in pick:  # 「1行目」は、先頭のこと
        pick, how = pick - {'位置'}, '端' if how == '出す' else how
    if '端の値' in pick:
        pick, how = pick - {'端の値'}, '端' if how == '出す' else how
    if 'または' in pick: pick.discard('値')
    out = [(p, how) for p in sorted(pick or {'全行'})]
    for s in inner(q):
        out += pairs(s)
    return out


# SQL を動かす ----------------------------------------------------------------
SAFE = re.compile(r'(id|c\d+(_number|_year|_month|_day|_parsed)?)$')
un = lambda x: x.replace('\\n', '\n').replace('\\p', '|').replace('\\\\', '\\')
fold = lambda x: ''.join(c for c in unicodedata.normalize('NFKD', x) if not unicodedata.combining(c)).lower()
plain = lambda x: re.sub(r'[^a-z0-9.]', '', fold(x))


def runnable(q):
    """SQLite で動く形にする。文字列はアクセント記号と大小を落とし、並べ替えでは空きを最後に回す。"""
    out, ordered = [], [False]
    for kind, word in q:
        if kind == 'Literal.String':
            word = "'" + fold(word[1:-1].replace("\\'", "'")).replace("'", "''") + "'"
        elif word == '(': ordered.append(False)
        elif word == ')': ordered.pop()
        elif word == 'order': ordered[-1] = True
        elif word == 'limit' and ordered[-1]: word = 'nulls last limit'
        out.append(word)
    return ' '.join(out)


def table(context):
    """表の行ごとの、列名と値。値には、配布物に付いている数や日付の注釈を使う。"""
    with open(D + '/' + context.replace('csv/', 'tagged/').replace('-csv/', '-tagged/').replace('.csv', '.tagged'), encoding='utf-8') as f:
        lines = [x.split('\t') for x in f.read().split('\n') if x]
    head, cells = lines[0], collections.defaultdict(dict)
    for line in lines[1:]:
        r = dict(zip(head, line))
        i, c = int(r['row']), int(r['col']) + 1
        if i < 0: continue
        cells[i]['id'] = i + 1
        cells[i][f'c{c}'] = fold(un(r['content'])) or None
        number = (r.get('number') or '').split('|')[0]
        cells[i][f'c{c}_number'] = float(number) if number else None
        date = ((r.get('date') or '').split('|')[0].split('-') + [''] * 3)[:3]
        part = [int(x) if x.isdigit() else None for x in date]
        for k, v in zip(('year', 'month', 'day'), part): cells[i][f'c{c}_{k}'] = v
        cells[i][f'c{c}_parsed'] = '-'.join(f'{x or 0:04d}' for x in part) if any(part) else None
    return cells


def database(context):
    cells = table(context)
    width = max((int(re.match(r'c(\d+)', n)[1]) for r in cells.values() for n in r if n != 'id'), default=0)
    names = ['id'] + [f'c{c}{s}' for c in range(1, width + 1) for s in ('', '_number', '_year', '_month', '_day', '_parsed')]
    db = sqlite3.connect(':memory:')
    db.execute(f"create table w ({', '.join(names)})")
    db.executemany(f"insert into w values ({', '.join('?' * len(names))})", [[r.get(n) for n in names] for r in cells.values()])
    return db


def works(x, db):
    """SQL が動き、配布されている答えを再現するか"""
    if not all(SAFE.match(t[1]) for t in x['sql'] if t[0] == 'Column'): return False
    text = runnable([t[:2] for t in x['sql']])
    try:
        got = [r[0] for r in db.execute(text).fetchall()]
    except sqlite3.Error:
        return False
    show = lambda v: '' if v is None else f'{v:g}' if isinstance(v, float) and abs(v) < 1e6 else str(int(v)) if isinstance(v, float) else str(v)
    want = sorted(plain(v) for v in str(x['tgt']).split('|'))
    if sorted(plain(show(v)) for v in got) == want: return True
    number = lambda v: re.fullmatch(r'[^\d]*(-?[\d,]+(?:\.\d+)?)[^\d]*', v)
    if len(got) == 1 and isinstance(got[0], (int, float)) and number(str(x['tgt'])):
        return abs(abs(got[0]) - abs(float(number(str(x['tgt']))[1].replace(',', '')))) < 1e-6
    return False


def check(job):
    """1枚の表について、SQL が答えを再現した質問の番号"""
    context, xs = job
    db = database(context)
    return [x['nt'] for x in xs if works(x, db)]


# 取り置く組合せ --------------------------------------------------------------
# 試すもの（一番外側がその組合せだけの質問）と、学習から除くもの（どこかに含む質問）。
# 除くほうを広くとるのは、似た組合せが手本になるのを防ぐため。
HELD = {
    '大小 × 数える': (
        lambda p, u: (p, u) == ('大小', '数える'),
        # 「〜より前は何人か」も、onjel では同じ素子（超える・下回る・以前の行など）で解ける
        lambda p, u: p in ('大小', 'ほかの行と比べる') and u == '数える'),
    '絞った行 × 端': (
        lambda p, u: p in ('値', 'または') and u == '端',
        lambda p, u: p != '全行' and u == '端'),
}


def tuning(names):
    """学び方の調整に使った表。src/table/trial.rs の tuning と src/rng.rs に同じ。"""
    mask = (1 << 64) - 1
    state = (7 * 0x9E3779B97F4A7C15 & mask) ^ 0x5851F42D4C957F2D

    def bits():
        nonlocal state
        state = state + 0x9E3779B97F4A7C15 & mask
        z = state
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & mask
        z = (z ^ z >> 27) * 0x94D049BB133111EB & mask
        return z ^ z >> 31
    bits()
    names = sorted(names)
    for i in range(len(names) - 1, 0, -1):
        j = bits() % (i + 1)
        names[i], names[j] = names[j], names[i]
    return set(names[:len(names) // 5])


def ids(file):
    with open(f'{D}/data/{file}', encoding='utf-8') as f:
        return {x.split('\t')[0] for x in list(f)[1:]}


def folds(context, tests):
    """表を5つに分ける。試す問題の数がどの組合せでもそろうように、多い表から順に、少ない組へ入れる。"""
    size, load, out = collections.Counter(context.values()), collections.defaultdict(collections.Counter), {}
    count = collections.defaultdict(collections.Counter)
    for name, qs in tests.items():
        for q in qs: count[context[q]][name] += 1
    order = sorted(size, key=lambda c: (-sum(count[c].values()), -size[c], hashlib.sha256(c.encode()).hexdigest()))
    for c in order:
        f = min(range(5), key=lambda i: (sum(load[i][n] * k for n, k in count[c].items()), load[i]['全体'], i))
        out[c] = f
        load[f].update(count[c]); load[f]['全体'] += size[c]
    return out


def holdout(path, context, known, ok, looked):
    """1行に1つの役割：質問の番号、組合せ、役割、表の分割の番号。

    試す＝本番、試運転＝素子作りか調整で見た表の問題、除く＝A の学習から除く（組合せが「不明」なら B からも）、
    学ぶ＝どの役割もない。分割 f を測るときは、f の表の質問をすべて学習から除く。"""
    rows, tests = [(q, '不明', '除く') for q in context if q not in known], {}
    for name, (tested, removed) in HELD.items():
        name = name.replace(' ', '')
        for q, ps in known.items():
            if any(removed(*p) for p in ps): rows.append((q, name, '除く'))
            if q in ok and len(ps) == 1 and tested(*ps[0]):
                role = '試運転' if context[q] in looked else '試す'
                rows.append((q, name, role))
                tests.setdefault((name, role), set()).add(q)
    given = {q for q, _, _ in rows}
    rows += [(q, '-', '学ぶ') for q in context if q not in given]
    fold = folds(context, tests)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for q, name, role in sorted(rows, key=lambda r: (int(r[0][3:]), r[1], r[2])):
            f.write(f'{q}\t{name}\t{role}\t{fold[context[q]]}\n')


# 別の注釈との突き合わせ --------------------------------------------------------
def human(path):
    """最初の300問に人が付けた手順（lambda DCS）から、質問ごとの操作を読む"""
    with open(path, encoding='utf-8') as f:
        text = ''.join(x for x in f if not x.lstrip().startswith(('#', ';')))
    out = {}
    for e in re.split(r'\(example\b', text)[1:]:
        at = e.find('(targetFormula')
        if at < 0: continue
        depth = 0
        for i in range(at, len(e)):
            depth += (e[i] == '(') - (e[i] == ')')
            if depth == 0: break
        f = re.sub(r'\s+', ' ', e[at:i])
        common = re.search(r'\(arg(max|min)\b.*\(lambda x \(count\b', f)
        rest = re.sub(r'\(lambda x \(count\b', '', f)
        ops = set()
        if common: ops.add('最も多い値')
        if re.search(r'\(count\b', rest): ops.add('数える')
        if len(re.findall(r'\(arg(?:max|min)\b|\((?:max|min) ', f)) > bool(common): ops.add('端')
        if re.search(r'@!?next|!@next', f): ops.add('前後の行')
        if '(- ' in f: ops.add('差')
        if re.search(r'\((sum|avg)\b', f): ops.add('合計・平均')
        if re.search(r'\((>=?|<=?) ', f): ops.add('大小')
        out[re.search(r'\(id ([\w-]+)\)', e)[1]] = ops
    return out


# 数える ----------------------------------------------------------------------
if __name__ == '__main__':
    data = json.load(open(S, encoding='utf-8'))
    with open(D + '/data/training.tsv', encoding='utf-8') as f:
        context = {r[0]: r[2] for r in (x.rstrip('\n').split('\t') for x in list(f)[1:])}
    known, why = {}, collections.Counter()
    for x in data:
        try:
            known[x['nt']] = pairs([t[:2] for t in x['sql']])
        except Unknown as e:
            why[str(e)] += 1
    jobs = collections.defaultdict(list)
    for x in data: jobs[context[x['nt']]].append({k: x[k] for k in ('nt', 'sql', 'tgt')})
    with multiprocessing.Pool(max(1, min(8, (os.cpu_count() or 2) // 2))) as pool:
        ok = {q for qs in pool.imap_unordered(check, jobs.items(), 16) for q in qs}
    print(f'SQL のある {len(data)}問、分類できた {len(known)}問、できない {dict(why)}、SQL が答えを再現した {len(ok)}問')

    has = collections.defaultdict(set)
    for q, ps in known.items():
        for p in ps: has[p].add(q)
    picks = [p for p, _ in collections.Counter(p for ps in known.values() for p in {a for a, _ in ps}).most_common()]
    uses = [u for u, _ in collections.Counter(u for ps in known.values() for u in {b for _, b in ps}).most_common()]
    print('\n行の選び方 × 使い方（入れ子も含めて、その組合せを持つ質問の数）')
    print('', *uses, sep='\t')
    for p in picks: print(p, *(len(has[p, u]) for u in uses), sep='\t')

    print('\n取り置きの候補（一番外側がその組合せの質問だけを試す）')
    print('組合せ', '試せる', 'うちSQLが動く', '表', '除いた後に残る選び方', '除いた後に残る使い方', sep='\t')
    for (p, u), qs in sorted(has.items(), key=lambda t: -len(t[1])):
        if p == '全行' or u in ('その他', '比べて答える'): continue
        # 一番外側が、この組合せだけでできている質問
        test = {q for q in qs if known[q][0] == (p, u) and len(known[q]) == 1}
        rest = [ps for q, ps in known.items() if q not in qs]
        a = sum(any(x == p for x, _ in ps) for ps in rest)
        b = sum(any(y == u for _, y in ps) for ps in rest)
        if len(test) >= 50:
            print(f'{p} × {u}', len(test), len(test & ok), len({context[q] for q in test}), a, b, sep='\t')

    seen = {context[q] for q in ids('training-before300.tsv')}
    tuned = tuning({context[q] for q in ids('random-split-1-train.tsv')})
    print(f'\n確定した取り置き（素子を作るときに見た表{len(seen)}枚と、調整に使った表{len(tuned)}枚の質問は、試すほうに入れない）')
    print('組合せ', '試せる', 'うちSQLが動く', '左のうち見ていない表', 'その表の数', '学習から除く', '学習に使える最大', '残る経験（操作ごと）', sep='\t')
    for name, (tested, removed) in HELD.items():
        test = {q for q, ps in known.items() if len(ps) == 1 and tested(*ps[0])}
        gone = {q for q, ps in known.items() if any(removed(*p) for p in ps)}
        fresh = {q for q in test & ok if context[q] not in seen | tuned}
        rest = [ps for q, ps in known.items() if q not in gone]
        parts = {v for q in test for v in known[q][0]}
        left = {v: sum(any(v in p for p in ps) for ps in rest) for v in sorted(parts)}
        print(name, len(test), len(test & ok), len(fresh), len({context[q] for q in fresh}), len(gone), len(rest), left, sep='\t')

    if len(sys.argv) > 3:
        with open(sys.argv[3], 'w', encoding='utf-8', newline='\n') as f:
            for q in sorted(known, key=lambda q: int(q[3:])):
                f.write(f"{q}\t{'、'.join(f'{a}×{b}' for a, b in known[q])}\t{int(q in ok)}\n")
    if len(sys.argv) > 4: holdout(sys.argv[4], context, known, ok, seen | tuned)

    other = human(D + '/data/annotated-all.examples')
    both = sorted(set(other) & set(known), key=lambda q: int(q[3:]))
    mine = {q: {v for p in known[q] for v in p} for q in both}
    print(f'\n人が付けた手順（lambda DCS）との突き合わせ：両方にある {len(both)}問')
    print('操作', '両方が「ある」', 'SQL だけ', '手順だけ', sep='\t')
    for op in ('大小', '数える', '端', '最も多い値', '前後の行', '差', '合計・平均'):
        a, b = {q for q in both if op in mine[q]}, {q for q in both if op in other[q]}
        print(op, len(a & b), f"{len(a - b)} {' '.join(sorted(a - b)[:6])}", f"{len(b - a)} {' '.join(sorted(b - a)[:6])}", sep='\t')
