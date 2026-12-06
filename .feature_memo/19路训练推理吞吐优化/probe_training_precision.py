"""Bounded MPS training-step profile; never saves updated model weights."""
import json
from pathlib import Path
import statistics
import time
import types
import numpy as np
import torch
from torch.nn import functional as F
from transformer_go.checkpoint import load_checkpoint
from transformer_go.data import read_shard
from transformer_go.train import losses


def direct(block, x, mask=None):
    h=block.norm1(x)
    b,t,d=h.shape
    heads=block.attention.num_heads
    q,k,v=F.linear(h,block.attention.in_proj_weight,block.attention.in_proj_bias).reshape(b,t,3,heads,d//heads).permute(2,0,3,1,4).unbind(0)
    h=F.scaled_dot_product_attention(q,k,v,attn_mask=None if mask is None else ~mask,dropout_p=0.0)
    x=x+block.attention.out_proj(h.transpose(1,2).reshape(b,t,d))
    a,c=block.up(block.norm2(x)).chunk(2,-1)
    return x+block.down(F.silu(a)*c)


def main():
    torch.set_num_threads(2)
    path=next(Path('runs/transfer-19x19/replay').glob('*.npz'))
    data,_=read_shard(path)
    batch={k:torch.from_numpy(np.ascontiguousarray(v[np.arange(32)%len(v)])).to('mps') for k,v in data.items()}
    results=[]
    for mode in ['original','bfloat16']:
        model,config,_=load_checkpoint('runs/transfer-19x19/initial.pt',torch.device('mps'))
        if mode=='direct_sdpa':
            for block in model.blocks: block.forward=types.MethodType(direct,block)
        model.train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=config.train.lr,weight_decay=config.train.weight_decay)
        rows=[]
        for step in range(7):
            row={}
            optimizer.zero_grad(set_to_none=True)
            torch.mps.synchronize();start=time.perf_counter()
            with torch.autocast('mps', dtype=torch.bfloat16, enabled=mode == 'bfloat16'):
                out=model(batch['features'],batch['legal'])
            loss=losses({k:v.float() for k,v in out.items()},batch,config.train)
            torch.mps.synchronize();row['forward']=time.perf_counter()-start;start=time.perf_counter()
            loss['total'].backward();torch.mps.synchronize();row['backward']=time.perf_counter()-start;start=time.perf_counter()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),config.train.grad_clip,error_if_nonfinite=True)
            optimizer.step();torch.mps.synchronize();row['optimizer']=time.perf_counter()-start
            row['loss']=float(loss['total'].detach().cpu());row['grad']=float(grad.cpu())
            row['allocated']=torch.mps.current_allocated_memory();row['driver']=torch.mps.driver_allocated_memory()
            rows.append(row)
        report={'mode':mode,'rows':rows,'median_seconds':{k:statistics.median(r[k] for r in rows[2:]) for k in ('forward','backward','optimizer')}}
        results.append(report);print(json.dumps(report),flush=True)
        del model,optimizer,out,loss,grad
        torch.mps.empty_cache()
    Path('.feature_memo/19路训练推理吞吐优化/training-bfloat16-probe.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
