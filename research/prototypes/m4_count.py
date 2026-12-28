"""人が手で書いたものを数える（research/22.8）。領域を足した後も、同じ数え方で比べるためのもの。

    python -I -X utf8 research/prototypes/m4_count.py 核 src/domain.rs src/words.rs src/guide.rs src/learn.rs \
        表の専用 src/table/cell.rs src/table/lang.rs src/table/link.rs src/table/score.rs src/table/mod.rs src/table/sheet.rs

引数は「まとまりの名前 ファイル...」の繰り返し。行は、試験・コメント・空行を除いて数える。
"""
import hashlib, re, sys

NAMES = {9, 10, 11}  # 選ぶものの側の名前（穴、素子、部品）で、手がかりではない
PLAIN = 3  # 番号のない手がかり：質問の語、隣り合う2語、結び付けの費用


def main():
    groups = []
    for a in sys.argv[1:]:
        if a.endswith('.rs'): groups[-1][1].append(a)
        else: groups.append((a, []))
    cues, ops, words = set(), [], []
    for name, paths in groups:
        total = 0
        for p in paths:
            with open(p, 'rb') as f: raw = f.read().replace(b'\r\n', b'\n')
            body = raw.decode('utf-8').split('#[cfg(test)]')[0]
            n = sum(bool(x.strip()) and not x.strip().startswith('//') for x in body.split('\n'))
            total += n
            cues |= {int(x) for x in re.findall(r'\bfeature\(\s*(\d+)\s*,', body)}
            for block in re.findall(r'^ops! \{(.*?)^\}', body, re.S | re.M): ops += re.findall(r'\w+ "([^"]+)" (\w+)', block)
            for size in re.findall(r'^const \w+: \[&str; (\d+)\]', body, re.M): words.append(int(size))
            print(name, p, f'{n}行', hashlib.sha256(raw).hexdigest()[:16], sep='\t')
        print(name, '計', f'{total}行', sep='\t')
    cues -= NAMES
    print('手がかりの種類', len(cues) + PLAIN, f'番号のあるもの {len(cues)}：{" ".join(map(str, sorted(cues)))}', sep='\t')
    print('素子', len(ops), ' '.join(o for o, _ in ops), sep='\t')
    print('表記の読み方の語', sum(words), ' + '.join(map(str, words)), sep='\t')


if __name__ == '__main__': main()
