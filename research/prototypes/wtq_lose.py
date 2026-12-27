"""SQL で作り直せる質問のうち、言語モデルが当てて onjel が外したものを、onjel の手順と次点の候補で分ける（research/19 の 19.12）。

    python -I -X utf8 research/prototypes/wtq_lose.py 言語モデルの dev の出力（jsonl）
"""
import json, sys, random, collections
sys.dont_write_bytecode = True
sys.path.insert(0, 'research/prototypes')
from wtq_m1 import lines
from wtq_lm import official
E_ = official('data/wtq/v1.0.2')
dev = lines('data/m1/dev.jsonl'); base = set(lines('data/m1/base.jsonl'))
o = lines('data/m1/onjel/onjel-dev.jsonl'); q4 = lines(sys.argv[1])
ok = lambda i, p: bool(p) and E_.check_denotation(E_.to_value_list(dev[i]['answer'], dev[i]['canon']), E_.to_value_list(p))
L = [i for i in q4 if i in base and ok(i, q4[i]['pred']) and not ok(i, o[i]['pred'])]
print(len(L), collections.Counter('候補に無い' if o[i]['rank'] is None else ('2位' if o[i]['rank']==2 else '3位以下') for i in L))
random.seed(0); random.shuffle(L)
for i in L[:40]:
    d = o[i]; good = [x for x in d['others'] if x.get('correct')]
    print(i, '|', dev[i]['question'][:80], '| 正解', dev[i]['answer'][:3], '| rank', d['rank'], 'share', round(d['share'],2))
    print('    選んだ:', d['program'], '| 列', d['answer_column'], '| 答え', d['pred'][:3])
    for x in good[:1]: print('    正しい次点:', x['program'], round(x['share'],2))
import re
cat = collections.Counter(); ex = collections.defaultdict(list)
for i in L:
    d = o[i]; good = [x for x in d['others'] if x.get('correct') and len(set(x.get('program','').split()) & {'数える'}) == 0 or (x.get('correct') and True)]
    good = [x for x in d['others'] if x.get('correct')]
    if not good:
        k = '次点4つに正しい手順なし' + ('（候補にもない）' if d['rank'] is None else '')
    else:
        a, b = re.sub(r'出す\[[^\]]*\]', '出す[]', d['program']), re.sub(r'出す\[[^\]]*\]', '出す[]', good[0]['program'])
        k = '出す列だけ違う' if a == b else '操作が違う'
    cat[k] += 1; ex[k].append(i)
print(cat)
