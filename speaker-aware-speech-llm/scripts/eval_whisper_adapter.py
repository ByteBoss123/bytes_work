"""Run identical greedy decoding of a Whisper baseline and a compatible Whisper LoRA adapter."""
import argparse
import json
import sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root",required=True,type=Path)
    p.add_argument("--adapter",required=True,help="Local PEFT adapter directory or HF adapter ID")
    p.add_argument("--model",default="openai/whisper-base")
    p.add_argument("--split",choices=("test-clean","test-other"),default="test-clean")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    import torch
    from peft import PeftConfig,PeftModel
    from transformers import WhisperForConditionalGeneration,WhisperProcessor
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
    from speechlab import speechdata as D
    from paired_asr_audit import compare,read_jsonl
    if a.batch<1: p.error("--batch must be positive")
    if a.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable; choose --device cpu")
    config=PeftConfig.from_pretrained(a.adapter)
    if config.base_model_name_or_path!=a.model:
        raise ValueError(f"Adapter base {config.base_model_name_or_path!r} does not match {a.model!r}")
    items, dropped=D.filter_by_duration(D.librispeech_items(a.data_root/"LibriSpeech",a.split))
    if not items: raise ValueError("No held-out LibriSpeech audio")
    if len({i['id'] for i in items})!=len(items): raise ValueError("Duplicate test IDs")
    a.out.mkdir(parents=True,exist_ok=True)
    proc=WhisperProcessor.from_pretrained(a.model)
    dtype=torch.float16 if a.device=="cuda" else torch.float32
    model=WhisperForConditionalGeneration.from_pretrained(a.model,torch_dtype=dtype).to(a.device).eval()
    ds=D.ItemDataset(items)
    def run(m,path):
        with path.open("w") as f, torch.inference_mode():
            for k in range(0,len(items),a.batch):
                batch=[ds[i] for i in range(k,min(k+a.batch,len(items)))]
                feats=proc.feature_extractor([x[1] for x in batch],sampling_rate=16000,return_tensors="pt",return_attention_mask=True)
                ids=m.generate(input_features=feats.input_features.to(a.device,dtype=dtype),
                    attention_mask=feats.attention_mask.to(a.device),language="en",task="transcribe",do_sample=False,num_beams=1,max_new_tokens=128)
                for (i,_),text in zip(batch,proc.batch_decode(ids,skip_special_tokens=True)):
                    f.write(json.dumps({"id":items[i]["id"],"ref":items[i]["text"],"hyp":text.strip()})+"\n")
    base=a.out/"baseline.jsonl"; tuned=a.out/"adapter.jsonl"
    run(model,base)
    adapted=PeftModel.from_pretrained(model,a.adapter).merge_and_unload().eval()
    run(adapted,tuned)
    res=compare(read_jsonl(base),read_jsonl(tuned),proc.tokenizer.normalize,"librispeech-speaker")
    res.update({"base_model":a.model,"adapter":a.adapter,"split":a.split,"dropped_over_30s":dropped,"decode":"greedy, English, transcribe, max_new_tokens=128"})
    (a.out/"paired_wer.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res,indent=2))
if __name__=="__main__": main()
