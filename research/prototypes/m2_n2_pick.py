"""N2 の設定を、取り置きの1,005問の成績で並べる（research/20.13）。試験の問題は読まない。

    python -I -X utf8 research/prototypes/m2_n2_pick.py 出力のフォルダ [基準の設定の名前]
    python -I -X utf8 research/prototypes/m2_n2_pick.py 出力のフォルダ 種1の計画.jsonl 続きの計画.jsonl

m2_n2_run.py の出力（設定-n段-s種.summary.json と .hold.jsonl）を読み、段ごとに、正答率の種の平均が高い順に並べる。
差は、基準の設定と同じ種どうしで、同じ質問の正誤の差を取り、表をひとまとまりとして95%の幅を付けたもの。
2つ目の使い方は、種1の成績が段ごとに上位2つの設定を、種2・3でも学ばせる計画を書く（同じ成績なら、損失が低いほうを上とする）。
"""
import glob, json, os, re, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_m1 import lines, mean  # noqa: E402

HOLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'm2', 'hold.jsonl')


def follow(folder, plan, then):
    with open(plan, encoding='utf-8') as f: jobs = [json.loads(x) for x in f if x.strip()]
    def rank(job):
        with open(f'{folder}/{job["name"]}.summary.json', encoding='utf-8') as f: s = json.load(f)
        return -s['hold'], s['hold_loss']
    with open(then, 'w', encoding='utf-8', newline='\n') as f:
        for n in sorted({j['n'] for j in jobs}):
            for job in sorted((j for j in jobs if j['n'] == n), key=rank)[:2]:
                print(n, job['name'], '種1の正答率', -rank(job)[0], sep='\t')
                for seed in (2, 3): f.write(json.dumps({**job, 'name': job['name'][:-1] + str(seed), 'seed': seed}) + '\n')


def main():
    if len(sys.argv) == 4: return follow(*sys.argv[1:])
    folder, base = sys.argv[1], (sys.argv[2:] or [None])[0]
    context = {i: q['context'] for i, q in lines(HOLD).items()}
    got = {}
    for path in glob.glob(f'{folder}/*.summary.json'):
        name, n, seed = re.fullmatch(r'(.+)-n(\d+)-s(\d+)', os.path.basename(path)[:-len('.summary.json')]).groups()
        with open(path, encoding='utf-8') as f: s = json.load(f)
        got.setdefault(int(n), {}).setdefault(name, {})[int(seed)] = s, {i: d['correct'] for i, d in lines(path[:-len('.summary.json')] + '.hold.jsonl').items()}
    print('段', '設定', '取り置きの正答率（種の平均）', '種ごと', '基準との差（同じ種どうし）', '最も良い時点／終わった歩数', '損失', '学習の秒', 'GPU の最大MB', '重み', sep='\t')
    average = {}
    for n in sorted(got):
        rate = lambda runs: sum(s['hold'] for s, _ in runs.values()) / len(runs)
        for name, runs in sorted(got[n].items(), key=lambda x: -rate(x[1])):
            average.setdefault(name, {})[n] = rate(runs)
            seeds = sorted(runs)
            both = [s for s in seeds if s in got[n].get(base, {})] if base and name != base else []
            gap = '{:+.1f} ±{:.1f}'.format(*mean({i: sum(runs[s][1][i] - got[n][base][s][1][i] for s in both) / len(both) for i in context}, context)) if both else ''
            of = lambda form: '、'.join(form(runs[s][0]) for s in seeds)
            print(n, name, f'{rate(runs):.1f}', of(lambda s: f'{s["hold"]:.1f}'), gap, of(lambda s: f'{s["best_step"]}／{s["steps_done"]}'), of(lambda s: f'{s["hold_loss"]:.2f}'),
                  of(lambda s: f'{s["learn_seconds"]:.0f}'), of(lambda s: str(s['peak_gpu_mb'])), f'{runs[seeds[0]][0]["params"] / 1e6:.2f}M', sep='\t')
    print('\n設定', '段の平均（すべての段があるものだけ）', sep='\t')
    for name, by in sorted(average.items(), key=lambda x: -sum(x[1].values()) / len(x[1])):
        if len(by) == len(got): print(name, f'{sum(by.values()) / len(by):.2f}', sep='\t')


if __name__ == '__main__': main()
