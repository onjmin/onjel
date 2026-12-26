"""小さな言語モデルと比べるための、評価の版を作る（M1、research/19.7）。onjel も言語モデルも、同じファイルで測る。

    python -I -X utf8 research/prototypes/wtq_versions.py data/wtq/v1.0.2 data/squall/squall.json data/m1

    dev.jsonl      : 公式の分け方1の開発用の全体
    base.jsonl     : そのうち、SQL で正解を作り直せる質問。元の表のまま
    columns.jsonl  : 列ごとに別々に値を入れ替えた表（行の意味は壊れ、答えが変わる）
    rows.jsonl     : 行の並びだけを入れ替えた表（行の意味は保たれ、答えはほぼ変わらない）
    fewer.jsonl    : 行を一部除いた表（行の意味は保たれ、約半分の質問で答えが変わる）

1行に1問：id、question、context（元の表の名前。誤差を表の単位で見積もるのに使う）、table（表の TSV。このスクリプトを動かしたフォルダからのパス）、answer と canon（公式の採点の
targetValue と targetCanon にあたる）、changed（元の表と答えが違うか）。columns・rows・fewer の質問は、どれも base の
一部で、版ごとに違う。比べるときは、いつも base の同じ質問と対にする。

入れ替えた表の正解は、SQUALL の SQL を動かして作る。次のどれかに当たる質問は使わない。
- SQL が配布の正解を出さない、または、作った答えが元の表で公式の採点に合わない
- 答えが1つに決まらない（同点、元の表では区別できない別の読み方と答えが食い違う、など。wtq_sql.py と同じ決まり）
- 答えが「-」のような空き印になる
- columns と rows では、行の順に頼る SQL。「前に優勝したのは」を「1つ上の行」と書いたものがあり、並べ替えると正解がずれる
どの系の答えも見ずに選ぶ。
"""
import collections, json, multiprocessing, os, random, re, shutil, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtq_sql as W  # noqa: E402
from wtq_combos import D, S, table, un  # noqa: E402
from wtq_lm import official  # noqa: E402

TRIES = 32  # 表の作り方を試す回数
KINDS = ('columns', 'rows', 'fewer')
E = official(D)


def lines(context):
    with open(f"{D}/{context.replace('.csv', '.tsv')}", encoding='utf-8') as f:
        rows = [x.split('\t') for x in f.read().split('\n') if x]
    return rows[0], rows[1:]


def orders(kind, rows, width, rng):
    """列ごとに、もとの何行目の値を並べるか"""
    every = list(range(rows))
    if kind == 'columns': return [rng.sample(every, rows) for _ in range(width)]
    if kind == 'rows': one = rng.sample(every, rows)
    else: one = sorted(rng.sample(every, rng.randint(max(2, rows // 2), max(2, rows - 1))))
    return [one] * width


def show(n):
    return str(int(n)) if float(n).is_integer() else repr(round(n, 6))


def shown(value, q, cells, order):
    """SQL の答え1つを、公式の採点の形（元の文字列、数や日付として読んだ文字列）にする"""
    column = q[1][1] if q[1][0] == 'Column' else q[3][1] if q[1][1] in ('max', 'min') and q[3][0] == 'Column' else ''
    m = re.fullmatch(r'(?:- )?c(\d+)(_number|_parsed)?', column)
    if m:
        name, i = f'c{m[1]}', int(m[1]) - 1
        for r in order[i]:
            cell, raw = cells[r], un(BODY[r][i])
            if isinstance(value, float):
                # 「7,169」や「3rd」は、書いてあるとおりに答えても、数で答えてもよい
                if cell.get(name + '_number') is not None and abs(cell[name + '_number']) == value and len(re.findall(r'\d[\d,.]*', raw)) == 1:
                    return raw, show(value)
            elif value in (W.text(cell.get(name) or ''), W.text(cell.get(name + '_parsed') or '')):
                number, date = cell.get(name + '_number'), cell.get(name + '_parsed')
                if re.fullmatch(r'[-+]?[\d,]+(\.\d+)?', raw) and number is not None: return raw, show(number)
                if not re.search(r'\w', raw): return None  # 「-」などの空き印
                part = [int(x) for x in date.split('-')] if date else None
                return raw, '-'.join(f'{x:0{n}d}' if x else 'x' * n for x, n in zip(part, (4, 2, 2))) if part else raw
    return (show(value),) * 2 if isinstance(value, float) else None


def make(job):
    global BODY
    qid, x, context, target = job
    target = E.to_value_list(*target)
    head, BODY = lines(context)
    cells = table(context)
    if len(cells) != len(BODY) or len(BODY) < 3: return qid, '表が合わない', None
    q, whole = [tuple(t[:2]) for t in x['sql']], [list(range(len(BODY)))] * len(head)
    rng = random.Random(f'判定:{qid}')
    state, _ = W.standard(x, context, [orders('columns', len(BODY), len(head), rng) for _ in range(16)])
    if state != '調べられた': return qid, state, None
    ways = W.readings(q, cells)
    first = W.answers(q, cells, [whole])[0]
    ways = [w for w in ways if (a := W.answers(w, cells, [whole])) and a[0] and set(a[0]) == set(first)]
    probe = W.gathering(q)

    def answer(order):
        """どの読み方でも同じ答えになるときの、その答え"""
        if probe and W.answers(probe, cells, [order]) != [[1.0]]: return None
        got = [(W.answers(w, cells, [order]) or [None])[0] for w in ways]
        if any(g is None or set(g) != set(got[0]) for g in got): return None
        values = [shown(v, q, cells, order) for v in got[0]]
        return None if None in values else values

    own = answer(whole)
    values = lambda a: E.to_value_list([r for r, _ in a], [c for _, c in a])
    if own is None or not E.check_denotation(target, values(own)): return qid, '元の表で答えが合わない', None
    out = {}
    by_place = any(word == 'id' for _, word in q)
    for kind in KINDS:
        if by_place and kind != 'fewer': continue
        rng, best = random.Random(f'{kind}:{qid}'), None
        for _ in range(TRIES):  # 答えが変わる表を優先する
            order = orders(kind, len(BODY), len(head), rng)
            a = answer(order)
            if a is None: continue
            changed = not E.check_denotation(values(own), values(a))
            if best is None or changed: best = (order, a, changed)
            if changed: break
        if best: out[kind] = best
    return qid, '使える', out


def main():
    to = sys.argv[3]
    with open(S, encoding='utf-8') as f:
        sql = {x['nt']: {k: x[k] for k in ('sql', 'tgt')} for x in json.load(f)}
    with open(D + '/tagged/data/training.tagged', encoding='utf-8') as f:
        head, *rest = [x.rstrip('\n').split('\t') for x in f]
    tagged = {r['id']: r for r in (dict(zip(head, x)) for x in rest)}
    with open(D + '/data/random-split-1-dev.tsv', encoding='utf-8') as f:
        dev = [x.split('\t')[0] for x in list(f)[1:]]
    split = lambda s: [un(v) for v in s.split('|')]
    own = lambda i: (split(tagged[i]['targetValue']), split(tagged[i]['targetCanon']))
    jobs = [(i, sql[i], tagged[i]['context'], own(i)) for i in dev if i in sql]
    with multiprocessing.Pool(max(1, min(8, (os.cpu_count() or 2) // 2))) as pool:
        made = {i: (state, out) for i, state, out in pool.imap(make, jobs, 8)}
    print('SQL のある質問', len(jobs), dict(collections.Counter(s for s, _ in made.values())))

    line = lambda i, path, a, c, changed: json.dumps(
        {'id': i, 'question': un(tagged[i]['utterance']), 'context': tagged[i]['context'], 'table': path, 'answer': a, 'canon': c, 'changed': changed}, ensure_ascii=False)
    plain = lambda i: line(i, f"{D}/{tagged[i]['context'].replace('.csv', '.tsv')}", *own(i), False)
    use = [i for i in dev if i in made and made[i][1] is not None]
    files = {'dev': [plain(i) for i in dev], 'base': [plain(i) for i in use]}
    for kind in KINDS:
        shutil.rmtree(f'{to}/{kind}', ignore_errors=True)
        os.makedirs(f'{to}/{kind}')
        files[kind], has = [], [i for i in use if kind in made[i][1]]
        for i in has:
            order, a, changed = made[i][1][kind]
            top, body = lines(tagged[i]['context'])
            path = f'{to}/{kind}/{i}.tsv'
            with open(path, 'w', encoding='utf-8', newline='\n') as f:
                f.write('\n'.join('\t'.join(r) for r in [top] + [[body[o[r]][c] for c, o in enumerate(order)] for r in range(len(order[0]))]) + '\n')
            files[kind].append(line(i, path, [r for r, _ in a], [c for _, c in a], changed))
        print(kind, '答えが元と違う', sum(made[i][1][kind][2] for i in has), '/', len(has))
    for name, rows in files.items():
        with open(f'{to}/{name}.jsonl', 'w', encoding='utf-8', newline='\n') as f: f.write('\n'.join(rows) + '\n')
        print(name, len(rows), '問、表', len({tagged[json.loads(r)['id']]['context'] for r in rows}), '枚')


if __name__ == '__main__': main()
