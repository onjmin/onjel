"""表の質問（WikiTableQuestions）を、小さな言語モデルに解かせて採点する（M1 の物差し、research/19.7）。

言語モデルは測るためだけに使い、onjel には組み込まない。

  単体     : 表と質問を渡し、答えだけを書かせる
  道具付き : SQLite の SQL を書かせ、表の上で実行した結果を答えにする

採点は配布の公式の採点（evaluator.py）を、規則を変えずに読み込んで使う（wtq_gold.py と同じ方法）。

使い方（モデルの置き場所は環境変数 HF_HOME で指定する）:
  python -I -X utf8 wtq_lm.py DATA_DIR QUESTIONS MODEL --mode direct|sql [--q4] [--limit N] --out OUT
    DATA_DIR  : WikiTableQuestions の v1.0.2 のフォルダ
    QUESTIONS : 質問の一覧。data/random-split-1-dev.tsv のような配布の TSV か、
                1行1問の JSONL（id, question, answer[リスト], table[表の TSV のパス] を持つ）
    MODEL     : Hugging Face のモデル名（Qwen/Qwen3.5-0.8B など）
  出力: OUT.tsv（公式の採点に渡せる形の答え）、OUT.jsonl（1問ごとの記録）、OUT.summary.json
"""
import argparse, functools, json, os, re, sqlite3, sys, time, types


def official(d):
    """配布されている公式の採点（Python 2 用）を、規則を変えずに読み込む。"""
    s = open(os.path.join(d, 'evaluator.py'), encoding='utf-8').read()
    s = s.replace('from codecs import open\n', '')
    s = s.replace("if not isinstance(x, unicode):\n        x = x.decode('utf8', errors='ignore')", "pass")
    s = re.sub(r'\bur"', 'r"', s); s = re.sub(r"\bur'", "r'", s); s = re.sub(r'\bu"""', '"""', s)
    s = s.replace('basestring', 'str').replace('unicode(', 'str(').replace('(int, long, float)', '(int, float)')
    m = types.ModuleType('evaluator'); exec(s[:s.index('def main():')], m.__dict__)
    m.normalize = functools.lru_cache(None)(m.normalize)
    return m


def un(x):
    return x.replace(r'\n', '\n').replace(r'\p', '|').replace('\\\\', '\\')


def esc(x):
    return x.replace('\\', '\\\\').replace('\n', r'\n').replace('|', r'\p').replace('\t', ' ')


def targets(d, E):
    """id → 正解の値。公式の採点と同じく、CoreNLP で正規化した値（targetCanon）も使う。"""
    out = {}
    tagged = os.path.join(d, 'tagged', 'data')
    for f in os.listdir(tagged):
        L = open(os.path.join(tagged, f), encoding='utf-8').read().split('\n')
        h = L[0].split('\t')
        for l in L[1:]:
            if not l:
                continue
            r = dict(zip(h, l.split('\t')))
            out[r['id']] = E.to_value_list([un(x) for x in r['targetValue'].split('|')],
                                           [un(x) for x in r['targetCanon'].split('|')])
    return out


def questions(d, path):
    if path.endswith('.jsonl'):
        for l in open(path, encoding='utf-8'):
            if l.strip():
                q = json.loads(l)
                yield q['id'], q['question'], q['table'], (q['answer'], q.get('canon') or q['answer'])
    else:
        L = open(path, encoding='utf-8').read().split('\n')
        h = L[0].split('\t')
        for l in L[1:]:
            if l:
                r = dict(zip(h, l.split('\t')))
                yield r['id'], r['utterance'], os.path.join(d, r['context'].replace('.csv', '.tsv')), None


def table(path):
    rows = [[un(c) for c in l.split('\t')] for l in open(path, encoding='utf-8').read().split('\n') if l != '']
    w = len(rows[0])
    return rows[0], [r + [''] * (w - len(r)) if len(r) < w else r[:w] for r in rows[1:]]


def as_text(head, body, cap):
    lines = [' | '.join(head)] + [' | '.join(r) for r in body[:cap]]
    note = f'\n(the table has {len(body)} rows; only the first {cap} are shown)' if len(body) > cap else ''
    return '\n'.join(lines) + note


NUM = re.compile(r'^[-+]?\d[\d,]*(\.\d+)?$')


def as_db(head, body):
    """表を SQLite に入れる。すべての値が数として読める列は数、それ以外は文字。"""
    names, seen = [], {}
    for h in head:
        n = h.strip() or 'column'
        k = seen.get(n, 0); seen[n] = k + 1
        names.append(n if k == 0 else f'{n}_{k + 1}')
    num = [all(NUM.match(r[i].strip()) for r in body if r[i].strip()) and any(r[i].strip() for r in body)
           for i in range(len(head))]
    db = sqlite3.connect(':memory:')
    # 文字の比較は大文字と小文字を区別しない（onjel の値の照合も正規化している）
    cols = ', '.join(f'"{n.replace(chr(34), "")}" {"REAL" if t else "TEXT COLLATE NOCASE"}' for n, t in zip(names, num))
    db.execute(f'CREATE TABLE t ({cols})')
    conv = lambda r: [(float(v.replace(',', '')) if num[i] and v.strip() else (v if v.strip() else None))
                      for i, v in enumerate(r)]
    db.executemany(f'INSERT INTO t VALUES ({",".join("?" * len(names))})', [conv(r) for r in body])
    schema = 'CREATE TABLE t (' + ', '.join(f'"{n}" {"REAL" if t else "TEXT"}' for n, t in zip(names, num)) + ')'
    return db, schema


PROMPT_DIRECT = """Answer the question using the table.
Reply with only the answer as a JSON list of strings, with no explanation. Examples: ["Paris"], ["3"], ["Tom", "Ann"].

Table:
{table}

Question: {question}
Answer:"""

PROMPT_SQL = """Write one SQLite query that answers the question using the table t.
Numbers are stored as REAL, other values as TEXT. Reply with only the SQL query, with no explanation.

Schema:
{schema}

First rows of t:
{table}

Question: {question}
SQL:"""


def parse_list(raw):
    """答えの JSON のリストを読む。読めなければ、1行目をそのまま1つの答えとする。"""
    m = re.search(r'\[.*?\]', raw, re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            if isinstance(v, list):
                return [cell(x).strip() for x in v if cell(x).strip()]
        except ValueError:
            pass
    line = raw.strip().split('\n')[0].strip()
    return [line] if line else []


def cell(v):
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return '' if v is None else str(v)


def run_sql(db, text):
    m = re.search(r'```(?:sql)?\s*(.*?)```', text, re.S | re.I)
    q = (m.group(1) if m else text).strip()
    m = re.search(r'\b(SELECT|WITH)\b.*', q, re.S | re.I)
    q = (m.group(0) if m else q).split(';')[0]
    try:
        rows = db.execute(q).fetchmany(50)
    except Exception as e:
        return q, [], f'{type(e).__name__}: {e}'
    return q, [cell(v) for r in rows for v in r], None


def load(name, q4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    kw = dict(dtype=torch.bfloat16, device_map='cuda')
    if q4:
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **kw)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, **kw)
    model.eval()
    return tok, model


def generate(tok, model, prompt, max_new):
    import torch
    msgs = [{'role': 'user', 'content': prompt}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt',
                                  return_dict=True, enable_thinking=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False)
    return tok.decode(out[0][ids['input_ids'].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('questions'); ap.add_argument('model')
    ap.add_argument('--mode', choices=['direct', 'sql'], required=True)
    ap.add_argument('--q4', action='store_true', help='4ビットに縮めて読み込む')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ids', default='', help='この番号の一覧（1行1つ）の質問だけ使う。版をまたいで同じ質問を測るため')
    ap.add_argument('--sample', type=int, default=0, help='質問を、種0で並べ替えた先頭の N 問だけ使う（測る前に固定する）')
    ap.add_argument('--rows', type=int, default=100, help='単体で見せる行の上限')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    import torch
    E = official(a.data)
    gold = targets(a.data, E)
    t0 = time.time(); tok, model = load(a.model, a.q4); t_load = time.time() - t0
    torch.cuda.reset_peak_memory_stats()

    n = ok = 0; times = []
    with open(a.out + '.tsv', 'w', encoding='utf-8') as fp, open(a.out + '.jsonl', 'w', encoding='utf-8') as fj:
        qs = list(questions(a.data, a.questions))
        if a.ids:
            keep = [l.strip() for l in open(a.ids, encoding='utf-8') if l.strip()]
            pos = {k: i for i, k in enumerate(keep)}
            qs = sorted((x for x in qs if x[0] in pos), key=lambda x: pos[x[0]])
        if a.sample:
            import random
            random.Random(0).shuffle(qs); qs = qs[:a.sample]
        for qid, q, tpath, ans in qs:
            if a.limit and n >= a.limit:
                break
            head, body = table(tpath)
            t1 = time.time()
            rec = {'id': qid, 'question': q}
            if a.mode == 'direct':
                raw = generate(tok, model, PROMPT_DIRECT.format(table=as_text(head, body, a.rows), question=q), 64)
                pred = parse_list(raw)
            else:
                db, schema = as_db(head, body)
                raw = generate(tok, model, PROMPT_SQL.format(schema=schema, table=as_text(head, body, 5), question=q), 256)
                sql, pred, err = run_sql(db, raw)
                rec.update(sql=sql, error=err)
            dt = time.time() - t1; times.append(dt)
            tgt = gold[qid] if ans is None else E.to_value_list(ans[0], ans[1])  # 配布の正解と同じく canon も使う
            good = bool(pred) and E.check_denotation(tgt, E.to_value_list(pred))
            n += 1; ok += good
            rec.update(raw=raw, pred=pred, correct=good, seconds=round(dt, 3), rows=len(body))
            fj.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fp.write('\t'.join([qid] + [esc(x) for x in pred]) + '\n')
            if n % 100 == 0:
                print(f'{n}\t{ok / n:.3f}\t{sum(times) / n:.2f}s/問', file=sys.stderr, flush=True)

    s = {'model': a.model, 'mode': a.mode, 'q4': a.q4, 'questions': a.questions, 'n': n, 'correct': ok,
         'accuracy': round(ok / max(n, 1), 4), 'seconds_per_question': round(sum(times) / max(n, 1), 3),
         'load_seconds': round(t_load, 1), 'peak_gpu_mb': round(torch.cuda.max_memory_allocated() / 2**20),
         'gpu': torch.cuda.get_device_name(0), 'rows_cap_direct': a.rows, 'sample': a.sample, 'ids': a.ids,
         'prompt': PROMPT_DIRECT if a.mode == 'direct' else PROMPT_SQL}
    json.dump(s, open(a.out + '.summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: s[k] for k in ('model', 'mode', 'n', 'accuracy', 'seconds_per_question')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
