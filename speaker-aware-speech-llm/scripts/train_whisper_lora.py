"""Train a fresh Whisper-base LoRA on real LibriSpeech train-clean-100 audio.

A deterministic training-speaker split is used for validation; the official test
data is not loaded here. Weights and provenance are saved for paired ASR evaluation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np


def split_items(items, train_count=4000, dev_count=256, seed=42):
    """Hold out development speakers, then sample without replacement."""
    if train_count<1 or dev_count<1:
        raise ValueError("Sample counts must be positive")
    by_speaker={}
    ids=set()
    for x in items:
        uid=x["id"]
        parts=uid.split("-")
        if len(parts)!=3 or not all(p.isdigit() for p in parts) or uid in ids:
            raise ValueError("Invalid or duplicated LibriSpeech ID")
        ids.add(uid)
        by_speaker.setdefault(parts[0],[]).append(x)
    speakers=sorted(by_speaker)
    if len(speakers)<2:
        raise ValueError("At least two speakers required")
    rng=np.random.default_rng(seed)
    speakers=list(rng.permutation(speakers))
    ndev=max(1,round(.1*len(speakers)))
    dev_sp=set(speakers[:ndev])
    dev_pool=[x for sp in speakers if sp in dev_sp for x in by_speaker[sp]]
    train_pool=[x for sp in speakers if sp not in dev_sp for x in by_speaker[sp]]
    if len(dev_pool)<dev_count or len(train_pool)<train_count:
        raise ValueError(f"Insufficient eligible data: train={len(train_pool)}, dev={len(dev_pool)}")
    def draw(pool,n):
        return [pool[int(i)] for i in rng.choice(len(pool),size=n,replace=False)]
    return draw(train_pool,train_count),draw(dev_pool,dev_count)


def fingerprint(items):
    rows=sorted((x["id"],x["text"]) for x in items)
    return hashlib.sha256(json.dumps(rows,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",default="openai/whisper-base")
    p.add_argument("--train_count",type=int,default=4000)
    p.add_argument("--dev_count",type=int,default=256)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--accum",type=int,default=4)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if min(a.epochs,a.batch,a.accum,a.rank)<1 or a.lr<=0: p.error("Invalid hyperparameters")
    if a.out.exists() and any(a.out.iterdir()): p.error("Use a fresh output directory")
    import torch
    from torch.utils.data import DataLoader
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_linear_schedule_with_warmup
    from peft import LoraConfig,get_peft_model
    import transformers,peft
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
    from speechlab import speechdata as D
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this training experiment")
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed); random.seed(a.seed)
    devname=torch.cuda.get_device_name(0)
    # Do not inspect official test audio, labels or predictions during training.
    all_items,dropped=D.filter_by_duration(D.librispeech_items(a.data_root/"LibriSpeech","train-clean-100"))
    if len(all_items)+dropped!=28539:
        raise ValueError("Expected official train-clean-100 (28,539 utterances)")
    train,dev=split_items(all_items,a.train_count,a.dev_count,a.seed)
    assert not ({x["id"].split("-")[0] for x in train}&{x["id"].split("-")[0] for x in dev})
    proc=WhisperProcessor.from_pretrained(a.model,language="English",task="transcribe")
    base=WhisperForConditionalGeneration.from_pretrained(a.model)
    base.config.use_cache=False
    # Generic PEFT wrapper preserves native Whisper input_features signature.
    model=get_peft_model(base,LoraConfig(r=a.rank,lora_alpha=2*a.rank,lora_dropout=.05,target_modules=["q_proj","v_proj"],bias="none")).cuda()
    model.print_trainable_parameters()
    trainable=[q for q in model.parameters() if q.requires_grad]
    n_trainable=sum(q.numel() for q in trainable)
    total=sum(q.numel() for q in model.parameters())
    if not trainable: raise RuntimeError("No trainable LoRA parameters")
    def collator(items):
        def collate(batch):
            idx=[i for i,_ in batch]
            wave=[w for _,w in batch]
            feats=proc.feature_extractor(wave,sampling_rate=16000,return_tensors="pt",return_attention_mask=True)
            tokens=proc.tokenizer([items[i]["text"] for i in idx],padding=True,return_tensors="pt")
            labels=tokens.input_ids.masked_fill(tokens.attention_mask.ne(1),-100)
            if bool((labels[:,0]==base.config.decoder_start_token_id).all()):
                labels=labels[:,1:]
            return feats.input_features,feats.attention_mask,labels
        return collate
    gen=torch.Generator().manual_seed(a.seed)
    train_dl=DataLoader(D.ItemDataset(train),batch_size=a.batch,shuffle=True,generator=gen,collate_fn=collator(train),num_workers=0)
    dev_dl=DataLoader(D.ItemDataset(dev),batch_size=a.batch,shuffle=False,collate_fn=collator(dev),num_workers=0)
    opt=torch.optim.AdamW(trainable,lr=a.lr)
    steps=math.ceil(len(train_dl)/a.accum)*a.epochs
    sched=get_linear_schedule_with_warmup(opt,num_warmup_steps=max(1,int(.05*steps)),num_training_steps=steps)
    scaler=torch.amp.GradScaler("cuda")
    a.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    def loss(batch):
        feats,mask,labels=(x.cuda() for x in batch)
        with torch.autocast("cuda",dtype=torch.float16):
            v=model(input_features=feats,attention_mask=mask,labels=labels).loss
        if not torch.isfinite(v): raise RuntimeError("Nonfinite training/validation loss")
        return v
    history=[]
    best=float("inf")
    for ep in range(1,a.epochs+1):
        model.train(); opt.zero_grad(set_to_none=True)
        seen=loss_sum=0
        for k,batch in enumerate(train_dl):
            v=loss(batch)
            denom=min(a.accum,len(train_dl)-(k//a.accum)*a.accum)
            scaler.scale(v/denom).backward()
            seen+=len(batch[0]); loss_sum+=float(v.detach())*len(batch[0])
            if (k+1)%a.accum==0 or k+1==len(train_dl):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(trainable,1.0)
                old_scale=scaler.get_scale()
                scaler.step(opt); scaler.update()
                if scaler.get_scale()>=old_scale: sched.step()
                opt.zero_grad(set_to_none=True)
            if (k+1)%50==0:
                print(f"epoch={ep} batch={k+1}/{len(train_dl)} mean_loss={loss_sum/seen:.4f}",flush=True)
        model.eval(); dv_n=dv_sum=0
        with torch.inference_mode():
            for batch in dev_dl:
                v=loss(batch); dv_n+=len(batch[0]); dv_sum+=float(v)*len(batch[0])
        metrics={"epoch":ep,"train_loss":loss_sum/seen,"dev_loss":dv_sum/dv_n}
        history.append(metrics); print(json.dumps(metrics),flush=True)
        if metrics["dev_loss"]<best:
            best=metrics["dev_loss"]
            model.save_pretrained(a.out/"adapter"); proc.save_pretrained(a.out/"processor")
        meta={"base_model":a.model,"source":"OpenSLR 12 LibriSpeech train-clean-100",
              "train_examples":len(train),"dev_examples":len(dev),"train_speakers":len({x["id"].split("-")[0] for x in train}),
              "dev_speakers":len({x["id"].split("-")[0] for x in dev}),"speaker_disjoint":True,
              "train_sha256":fingerprint(train),"dev_sha256":fingerprint(dev),"dropped_over_30s":dropped,
              "rank":a.rank,"seed":a.seed,"batch":a.batch,"gradient_accumulation":a.accum,
              "learning_rate":a.lr,"trainable_parameters":n_trainable,"total_parameters":total,
              "gpu":devname,"torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__,
              "elapsed_s":time.monotonic()-start,"peak_gpu_memory_bytes":torch.cuda.max_memory_allocated(),
              "history":history,"best_dev_loss":best,"completed":ep==a.epochs}
        path=a.out/"training_report.json"; path.write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
        (a.out/"split_ids.json").write_text(json.dumps({"train":[x["id"] for x in train],"dev":[x["id"] for x in dev]},indent=2)+"\n")
    print(json.dumps(meta,indent=2))
if __name__=="__main__": main()
