"""M2 の onjel の側：学ぶ問題の量（400・1,600・6,400問）と種（1〜3）を変えて学ばせ、同じ問題で測る（research/20）。

    python -I -X utf8 research/prototypes/m2_onjel.py data/wtq/v1.0.2 data/m2 hold 出力のフォルダ onjelの実行ファイル

3つ目は測る問題（hold か test）。test（試験の問題）は、網の設定を research/20 に記録した後に1回だけ測る。
出力：段-s種.jsonl（1問ごとの答えと手順）、段-s種.summary.json（学習の CPU 秒、最大メモリ、1問に答える時間など）。
PC を重くしないよう、優先度を最低にして3本ずつ、合わせて9スレッドで動かす。
"""
import collections, concurrent.futures, ctypes, json, os, subprocess, sys
from ctypes import wintypes
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_lm import official  # noqa: E402
from wtq_m1 import lines  # noqa: E402

SIZES, SEEDS = (400, 1600, 6400), (1, 2, 3)


class Memory(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
        'peak', 'now', 'a', 'b', 'c', 'd', 'page', 'peak_page')]


def used(process):
    """終わったプロセスの、CPU 秒と最大メモリ（MB）"""
    handle, times, m = wintypes.HANDLE(int(process._handle)), [wintypes.FILETIME() for _ in range(4)], Memory()
    m.cb = ctypes.sizeof(m)
    ctypes.windll.kernel32.GetProcessTimes(handle, *map(ctypes.byref, times))
    ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(m), m.cb)
    return sum((t.dwHighDateTime << 32) + t.dwLowDateTime for t in times[2:]) / 1e7, m.peak / 2 ** 20


def run(job):
    size, seed, folder, kind, to, exe = job
    out = f'{to}/{size}-s{seed}'
    args = [exe, 'experiment', 'train', '--learn', f'{folder}/learn-{size}-s{seed}.jsonl', '--questions', f'{folder}/{kind}.jsonl', '--set', f'seed={seed}', '--dump', out]
    p = subprocess.Popen(args, env={**os.environ, 'RAYON_NUM_THREADS': '3'}, creationflags=subprocess.IDLE_PRIORITY_CLASS, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _, error = p.communicate()
    if p.returncode: raise SystemExit(error.decode('utf-8'))
    with open(out + '.summary.json', encoding='utf-8') as f: s = json.load(f)
    s['cpu_seconds'], s['peak_mb'] = used(p)
    with open(out + '.summary.json', 'w', encoding='utf-8') as f: json.dump(s, f, ensure_ascii=False)
    return size, seed, s


def main():
    data, folder, kind, to, exe = sys.argv[1:]
    if os.path.exists(to): raise SystemExit(f'{to} がすでにあります。前の結果を上書きしないよう、別の場所を指定してください')
    os.makedirs(to)
    asked, E = lines(f"{folder}/{kind}.jsonl"), official(data)
    jobs = [(n, s, folder, kind, to, exe) for n in sorted(SIZES, reverse=True) for s in SEEDS]
    with concurrent.futures.ThreadPoolExecutor(3) as pool: done = {(n, s): d for n, s, d in pool.map(run, jobs)}
    value = E.to_value_list
    print('学ぶ問題', '正答率（種3つの平均、±は95%の幅）', '種ごと', 'CPU秒', '最大メモリMB', '1問に答えるミリ秒', '部品', sep='\t')
    for n in SIZES:
        right = {}
        for s in SEEDS:
            got = lines(f'{to}/{n}-s{s}.jsonl')
            right[s] = {i: int(bool(d['pred']) and E.check_denotation(value(asked[i]['answer'], asked[i]['canon']), value(d['pred']))) for i, d in got.items()}
        mean = {i: sum(right[s][i] for s in SEEDS) / len(SEEDS) for i in asked}
        m, by = sum(mean.values()) / len(mean), collections.defaultdict(float)
        for i, v in mean.items(): by[asked[i]['context']] += v - m
        of = lambda key, form: '、'.join(form.format(done[n, s][key]) for s in SEEDS)
        print(n, f'{100 * m:.1f} ±{196 * sum(x * x for x in by.values()) ** .5 / len(mean):.1f}', '、'.join(f'{100 * sum(right[s].values()) / len(asked):.1f}' for s in SEEDS),
              of('cpu_seconds', '{:.0f}'), of('peak_mb', '{:.0f}'), of('answer_ms', '{:.2f}'), of('parts', '{}'), sep='\t')


if __name__ == '__main__': main()
