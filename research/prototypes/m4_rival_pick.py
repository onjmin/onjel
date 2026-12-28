"""M4 の相手の設定を、取り置きの成績で並べる（research/22.17）。試験の問題は読まない。

    python -I -X utf8 research/prototypes/m4_rival_pick.py kb 出力のフォルダ 'onjelの出力/onjel-{n}-s{seed}.jsonl'
    python -I -X utf8 research/prototypes/m4_rival_pick.py table 出力のフォルダ 'data/m2/onjel-hold/{n}-s{seed}.jsonl'
    python -I -X utf8 research/prototypes/m4_rival_pick.py follow 出力のフォルダ 種1の計画.jsonl 続きの計画.jsonl

m4_rival_run.py の出力（領域-設定-n段-s種.summary.json と .hold.jsonl）を読み、段ごとに、正答率の種の平均が高い順に並べる。
onjel との差は、同じ種どうしで、同じ質問の正誤の差を取り、95%の幅を付けたもの（表は、同じ表の質問をひとまとまりとする）。
3つ目の使い方は、種1の成績が段ごとに上位2つの設定を、種2・3でも学ばせる計画を書く（同じ成績なら、損失が低いほうを上とする）。
"""
import glob, json, os, re, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_m1 import lines, mean  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')


def summary(folder, name):
    with open(f'{folder}/{name}.summary.json', encoding='utf-8') as f: return json.load(f)


def follow(folder, plan, then):
    with open(plan, encoding='utf-8') as f: jobs = [json.loads(x) for x in f if x.strip()]
    def rank(job):
        s = summary(folder, job['name'])
        return -s['best'], s['log'][s['best_round'] - 1]['loss']
    with open(then, 'w', encoding='utf-8', newline='\n') as f:
        for key in sorted({(j['field'], j['n']) for j in jobs}):
            for job in sorted((j for j in jobs if (j['field'], j['n']) == key), key=rank)[:2]:
                print(*key, job['name'], '種1の正答率', f'{-100 * rank(job)[0]:.1f}', sep='\t')
                for seed in (2, 3): f.write(json.dumps({**job, 'name': job['name'][:-1] + str(seed), 'seed': seed}) + '\n')


def main():
    if sys.argv[1] == 'follow': return follow(*sys.argv[2:])
    field, folder, own = sys.argv[1:]
    hold = lines(f'{DATA}/{"m4" if field == "kb" else "m2"}/hold.jsonl')
    context = {i: q.get('context', i) for i, q in hold.items()}
    right = lambda path: {i: int(d['correct']) for i, d in lines(path).items()}
    got = {}
    for path in glob.glob(f'{folder}/{field}-*.summary.json'):
        name, n, seed = re.fullmatch(r'(.+)-n(\d+)-s(\d+)', os.path.basename(path)[:-len('.summary.json')]).groups()
        got.setdefault(int(n), {}).setdefault(name, {})[int(seed)] = summary(folder, f'{name}-n{n}-s{seed}'), right(path[:-len('.summary.json')] + '.hold.jsonl')
    print('段', '設定', '取り置きの正答率（種の平均）', '種ごと', 'onjel − 相手（同じ種どうし）', '最も良い回／回数', '学ぶ秒', 'GPU の最大GB', '重み', sep='\t')
    for n in sorted(got):
        base = {s: right(own.format(n=n, seed=s)) for s in (1, 2, 3)}
        rate = lambda x: 100 * sum(x.values()) / len(x)
        print(n, 'onjel', f'{sum(map(rate, base.values())) / 3:.1f}', '、'.join(f'{rate(x):.1f}' for x in base.values()), sep='\t')
        score = lambda runs: sum(rate(r) for _, r in runs.values()) / len(runs)
        for name, runs in sorted(got[n].items(), key=lambda x: -score(x[1])):
            seeds = sorted(runs)
            gap = mean({i: sum(base[s][i] - runs[s][1][i] for s in seeds) / len(seeds) for i in context}, context)
            of = lambda form: '、'.join(form(runs[s][0]) for s in seeds)
            print(n, name, f'{score(runs):.1f}', '、'.join(f'{rate(runs[s][1]):.1f}' for s in seeds), '{:+.1f} ±{:.1f}'.format(*gap), of(lambda s: f'{s["best_round"]}／{len(s["log"])}'),
                  of(lambda s: f'{s["seconds"]:.0f}'), of(lambda s: f'{s["memory_gb"]:.1f}'), f'{runs[seeds[0]][0]["weights"] / 1e6:.1f}M', sep='\t')


if __name__ == '__main__': main()
