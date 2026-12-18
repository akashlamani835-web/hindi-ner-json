import zipfile,json,sys
sys.stdout.reconfigure(encoding='utf8')
from tokenizers import Tokenizer
z=zipfile.ZipFile('raw/hi.zip'); V=[json.loads(l)['words'] for l in z.open('hi_val.json')][:3000]
S=[' '.join(w) for w in V]; nw=sum(map(len,V))
for m in ['Qwen/Qwen3-1.7B','Qwen/Qwen3.5-0.8B','unsloth/gemma-3-1b-it','LiquidAI/LFM2-1.2B','HuggingFaceTB/SmolLM2-1.7B-Instruct','ibm-granite/granite-4.0-1b','bigscience/bloomz-1b7','unsloth/Llama-3.2-1B-Instruct','sarvamai/sarvam-1']:
    try:
        t=Tokenizer.from_pretrained(m); n=sum(len(e.ids) for e in t.encode_batch(S,add_special_tokens=False))
        rt=sum(t.decode(t.encode(s,add_special_tokens=False).ids)==s for s in S[:500])
        print(f'{m:40} vocab {t.get_vocab_size():7} tok/sent {n/len(S):7.1f} tok/word {n/nw:.2f} exact round trip {rt}/500')
    except Exception as e: print(m,'ERR',str(e)[:120])
