"""同じ話しかけに、小さな公開モデルならどう返すかを見る（research/21 の 21.12）。onjel の返事と並べて読むためだけに使う。

    python -X utf8 research/prototypes/talk_ask_lm.py 話しかけの一覧.txt モデル 結果.txt [--taught 直し.jsonl] [--gpu]

--taught には `onjel talk` が残す talk_lessons.jsonl を渡す。直しを、返事の例として指示に並べて見せる。
いつも最もありそうな文字を選ぶので、何度やっても同じ返事になる。
"""
import json, sys
sys.dont_write_bytecode = True
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PLAIN = 'あなたは、日本語で気軽に雑談する相手です。ふつうの人どうしの会話のように、1〜2文で短く返事をしてください。'
TAUGHT = 'あなたは「onjel」という名前の、日本語で雑談する相手です。相手の発言に、ふつうの人どうしの会話のように、1〜2文で短く返事をしてください。\n\n返事の例：\n'


@torch.no_grad()
def main():
    asks, name, to = sys.argv[1:4]
    role = PLAIN
    if '--taught' in sys.argv:
        lessons = map(json.loads, open(sys.argv[sys.argv.index('--taught') + 1], encoding='utf-8'))
        role = TAUGHT + ''.join(f"「{x['before'][-1]}」→「{x['say']}」\n" for x in lessons)
    device = 'cuda' if '--gpu' in sys.argv else 'cpu'
    if device == 'cuda': torch.cuda.set_per_process_memory_fraction(.7)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
    with open(to, 'w', encoding='utf-8', newline='\n') as f:
        for said in filter(None, map(str.strip, open(asks, encoding='utf-8'))):
            talk = [{'role': 'system', 'content': role}, {'role': 'user', 'content': said}]
            ids = tok.apply_chat_template(talk, add_generation_prompt=True, enable_thinking=False, return_tensors='pt', return_dict=True).to(device)
            out = model.generate(**ids, max_new_tokens=80, do_sample=False)[0, ids['input_ids'].shape[1]:]
            f.write(said + '\t' + ' '.join(tok.decode(out, skip_special_tokens=True).split()) + '\n')
            f.flush()


if __name__ == '__main__':
    main()
