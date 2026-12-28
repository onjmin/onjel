"""N2 の学習を、計画の順に1本ずつ流す（research/20.13）。途中で止めても、同じ指定で動かせば続きから始まる。

    python -I -X utf8 research/prototypes/m2_n2_run.py 計画.jsonl data/m2 まとめた候補のフォルダ 出力のフォルダ

計画は1行に1本で、{"name": 出力の名前, "n": 学ぶ問題の数, "seed": 種, ほか m2_n2.py learn の指定}。学ぶ問題は、data/m2 の一覧
（learn-数-s種.jsonl）で決まる。まとめた候補は、学ぶ問題すべての learn.pack と、取り置きの hold.pack。
GPU をほかのプログラムが使っていれば、空くまで待つ。出力のフォルダに stop というファイルを置くと、いまの1本の区切りで止まる。
PC を重くしないよう、優先度は最低にする。
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
FREE_MB, FREE_LOAD = 1700, 50  # 画面の分を含めて、これより多く使われていれば待つ（網の分の上限 4,300MB と合わせて 6GB）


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
    plan, lists, packs, to = sys.argv[1:]
    os.makedirs(to, exist_ok=True)
    say = lambda s: print(time.strftime('%H:%M:%S'), s, flush=True)
    with open(plan, encoding='utf-8') as f: jobs = [json.loads(x) for x in f if x.strip()]
    for at, job in enumerate(jobs, 1):
        job = dict(job)
        out = f'{to}/{job.pop("name")}'
        given = f'{lists}/learn-{job.pop("n")}-s{job["seed"]}.jsonl'
        args = [x for k, v in job.items() for x in (f'--{k.replace("_", "-")}', str(v))]
        while not os.path.exists(out + '.summary.json'):
            if os.path.exists(f'{to}/stop'): return say('stop があるので止めます')
            used, load = busy()
            if used > FREE_MB or load > FREE_LOAD:
                say(f'GPU が使われています（{used}MB、{load}%）。空くのを待ちます')
                time.sleep(60)
                continue
            with open(out + '.log', 'a', encoding='utf-8') as log:
                p = subprocess.Popen([sys.executable, '-I', '-X', 'utf8', f'{HERE}/m2_n2.py', 'learn', given, f'{packs}/learn.pack', f'{packs}/hold.pack', out, *args],
                                     stdout=subprocess.PIPE, stderr=log, text=True, encoding='utf-8', creationflags=subprocess.IDLE_PRIORITY_CLASS)
                text = p.communicate()[0].strip()
            if p.returncode == 0: say(f'{at}/{len(jobs)}\t{text}')
            elif p.returncode != 75: raise SystemExit(f'{out} が失敗しました（{out}.log を見てください）')
    say('すべて済みました')


if __name__ == '__main__': main()
