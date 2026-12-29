"""M4 の相手の学習を、計画の順に1本ずつ流す（research/22.17）。途中で止めても、同じ指定で動かせば続きから始まる。

    python -I -X utf8 research/prototypes/m4_rival_run.py onjelの実行ファイル kb.json 計画.jsonl 出力のフォルダ

計画は1行に1本で、{"name": 出力の名前, "field": "kb" か "table", "n": 学ぶ問題の数, "seed": 種, ほか m4_rival.py の指定}。学ぶ問題と
取り置きは、一覧（知識ベースは data/m4、表は data/m2）で決まる。試験の問題は、ここからは読まない。
GPU をほかのプログラムが使っていれば、空くまで待つ。出力のフォルダに stop というファイルを置くと、いまの1本の区切りで止まる。
PC を重くしないよう、優先度は最低にする。
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', '..', 'data')
LISTS = {'kb': 'm4', 'table': 'm2'}
LIMIT_MB, SPARE_MB = 6144, 200  # 画面の分も入れて使ってよい量と、網の計算のほかに GPU を使う分
FREE_MB, FREE_LOAD = 2600, 50  # これより多く使われていれば、ほかのプログラムが使っているとみなして待つ


def busy():
    """GPU の使用中のメモリ（MB）と、5回測った負荷の中央の値（%）"""
    used, loads = 0, []
    for _ in range(5):
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
        used, load = map(int, out.split('\n')[0].split(','))
        loads.append(load)
        time.sleep(1)
    return used, sorted(loads)[2]


def main():
    exe, base, plan, to = sys.argv[1:]
    os.makedirs(to, exist_ok=True)
    say = lambda s: print(time.strftime('%H:%M:%S'), s, flush=True)
    with open(plan, encoding='utf-8') as f: jobs = [json.loads(x) for x in f if x.strip()]
    for at, job in enumerate(jobs, 1):
        job = dict(job)
        out, field, n = f'{to}/{job.pop("name")}', job.pop('field'), job.pop('n')
        lists = f'{DATA}/{LISTS[field]}'
        args = ['--exe', exe, '--learn', f'{lists}/learn-{n}-s{job["seed"]}.jsonl', '--hold', f'{lists}/hold.jsonl', '--first', f'{to}/first-{field}-{n}-s{job["seed"]}.npz', '--out', out]
        if field == 'kb': args += ['--base', base]
        args += [x for k, v in job.items() for x in (f'--{k.replace("_", "-")}', str(v))]
        failed = 0
        while not os.path.exists(out + '.summary.json'):
            if os.path.exists(f'{to}/stop'): return say('stop があるので止めます')
            used, load = busy()
            if used > min(FREE_MB, LIMIT_MB - SPARE_MB - 1024 * job.get('memory', 4.2)) or load > FREE_LOAD:
                say(f'GPU が使われています（{used}MB、{load}%）。空くのを待ちます')
                time.sleep(60)
                continue
            with open(out + '.log', 'a', encoding='utf-8') as log:
                p = subprocess.run([sys.executable, '-I', '-X', 'utf8', f'{HERE}/m4_rival.py', *args], stdout=log, stderr=log, creationflags=subprocess.IDLE_PRIORITY_CLASS)
            if p.returncode:  # まれに GPU の計算が途中で落ちる。成績は見ずに、同じ指定で最初からやり直す
                failed += 1
                say(f'{out} が失敗しました（{failed}回目。{out}.log を見てください）')
                if failed > 2: raise SystemExit(1)
                time.sleep(20)
                continue
            with open(out + '.summary.json', encoding='utf-8') as f: s = json.load(f)
            say(f'{at}/{len(jobs)}\t{os.path.basename(out)}\t{100 * s["best"]:.1f}%（{s["best_round"]}/{len(s["log"])}回目）\t{s["seconds"]:.0f}秒\t{s["memory_gb"]:.1f}GB')
    say('すべて済みました')


if __name__ == '__main__': main()
