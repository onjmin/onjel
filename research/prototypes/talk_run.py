"""雑談の段1（research/21 の 21.9）の測定をまとめて流す。設定はここで固定し、済んだものは飛ばすので、途中から再開できる。

    python -I -X utf8 research/prototypes/talk_run.py onjel の実行ファイル talk_split.py の出力のフォルダ 結果のフォルダ 組 [種,…]

    組 : onjel（onjel と検索。CPU だけを使う）か、net（網。GPU を使う。python は torch の入った環境のものにする）

結果は 系-対話の数-種.jsonl。網に渡す手がかりの控えは大きい（6,400対話で約5GB）ので、使い終わったら消す。
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES, SEEDS, ASK = (400, 1600, 6400), (1, 2, 3), 'test.jsonl'
# どれも、開発用の問題だけで選んだ
ONJEL = {400: 'epochs=6', 1600: 'epochs=6', 6400: 'epochs=4'}
BM25 = {400: 5, 1600: 5, 6400: 5}
POOL = {400: 36, 1600: 36, 6400: 18}
N2 = {400: '--dim 256 --drop .3 --epochs 10', 1600: '--dim 128 --drop .2 --epochs 6', 6400: '--dim 128 --drop .2 --epochs 4'}
N1 = {400: '--dim 256 --drop .3 --epochs 20', 1600: '--dim 256 --drop .2 --epochs 8', 6400: '--dim 256 --drop .2 --epochs 4'}


def run(name, out, *command):
    if os.path.exists(out):
        return
    start = time.time()
    r = subprocess.run([str(c) for c in command], capture_output=True, text=True, encoding='utf-8')
    if r.returncode:
        if os.path.exists(out): os.remove(out)
        raise SystemExit(f'{name} が失敗しました\n{r.stdout[-500:]}\n{r.stderr[-1500:]}')
    # 試験の成績は、すべてそろうまで見ない。成績の行は出さず、時間だけを記録する
    print(f'{name}\t{time.time() - start:.0f}秒', flush=True)


def main():
    onjel, data, to, kind = sys.argv[1:5]
    seeds = [int(x) for x in sys.argv[5].split(',')] if sys.argv[5:] else SEEDS
    ask = f'{data}/{ASK}'
    os.makedirs(to, exist_ok=True)
    for seed in seeds:
        learn = f'{data}/learn-s{seed}.jsonl'
        for n in STAGES:
            at = lambda name: f'{to}/{name}-{n}-{seed}.jsonl'
            if kind == 'onjel':
                run(f'onjel {n} 種{seed}', at('onjel'), onjel, 'experiment', 'talk', '--learn', learn, '--questions', ask, '--set', f'talks={n},seed={seed},{ONJEL[n]}', '--dump', at('onjel'))
                run(f'検索 {n} 種{seed}', at('bm25'), sys.executable, '-X', 'utf8', f'{HERE}/talk_bm25.py', learn, n, ask, at('bm25'), BM25[n])
                continue
            nets = [('n2', N2, ['--tools'])] + ([('n1', N1, [])] if seed == SEEDS[0] else [])  # 文字だけの網は、合否に使わないので種は1つ
            if all(os.path.exists(at(name)) for name, *_ in nets):
                continue
            clues = f'{to}/clues-{n}-{seed}'
            done = subprocess.run([onjel, 'experiment', 'talk-clues', '--learn', learn, '--questions', ask, '--set', f'talks={n},seed={seed},others={POOL[n]}', '--dump', clues], capture_output=True, text=True, encoding='utf-8')
            if done.returncode:
                raise SystemExit(done.stderr)
            for name, sets, more in nets:
                run(f'{name} {n} 種{seed}', at(name), sys.executable, '-X', 'utf8', f'{HERE}/talk_net.py', learn, n, ask, clues, at(name), '--last', '--seed', seed, '--pool', POOL[n], *more, *sets[n].split())
            for tail in ('learn.i32', 'learn.f32', 'ask.f32'):
                os.remove(f'{clues}.{tail}')


if __name__ == '__main__':
    main()
