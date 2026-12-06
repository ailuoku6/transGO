import json
from collections import Counter
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
import coremltools as ct
from transformer_go.checkpoint import load_checkpoint
from transformer_go.coreml import ExportNetwork, OUTPUT_NAMES
from transformer_go._native import Board

class NativeAttentionExport(ExportNetwork):
    def forward(self, features):
        batch=self.batch_size
        x=self.net.stem(features).flatten(2).transpose(1,2)+self.position
        x=torch.cat([x,self.net.pass_token.expand(batch,-1,-1)],dim=1)
        for index,block in enumerate(self.net.blocks):
            normalized=block.norm1(x)
            q,k,v=F.linear(normalized,block.attention.in_proj_weight,block.attention.in_proj_bias).chunk(3,dim=-1)
            q=q.reshape(batch,self.tokens,self.heads,self.head_dim).transpose(1,2)
            k=k.reshape(batch,self.tokens,self.heads,self.head_dim).transpose(1,2)
            v=v.reshape(batch,self.tokens,self.heads,self.head_dim).transpose(1,2)
            bias=self.attention_bias if (index+1)%self.net.config.global_every else None
            attended=F.scaled_dot_product_attention(q,k,v,attn_mask=bias,dropout_p=0.0)
            attended=attended.transpose(1,2).reshape(batch,self.tokens,-1)
            x=x+block.attention.out_proj(attended)
            a,b=block.up(block.norm2(x)).chunk(2,dim=-1)
            x=x+block.down(F.silu(a)*b)
        x=self.net.norm(x)
        pooled=x.mean(1)
        score=self.net.score(pooled)
        return (self.net.policy(x).squeeze(-1),self.net.value(pooled),score[:,0],score[:,1].clamp(-8,8),
                self.net.ownership(x[:,:-1]).reshape(batch,self.board_size,self.board_size,3),
                F.softplus(self.net.moves(pooled).squeeze(-1)))

torch.set_num_threads(2)
model,config,_=load_checkpoint('runs/transfer-19x19/initial.pt',torch.device('cpu'))
reference=ExportNetwork(model,19,1).eval()
native=NativeAttentionExport(model,19,1).eval()
errors=[]
with torch.inference_mode():
    for name,features in [('empty',torch.as_tensor(Board(19).features()).float()[None]),('random',torch.randn(1,21,19,19))]:
        expected=reference(features)
        actual=native(features)
        diff={key:float((left-right).abs().max()) for key,left,right in zip(OUTPUT_NAMES,expected,actual)}
        for left,right in zip(expected,actual):
            torch.testing.assert_close(left,right,rtol=2e-5,atol=5e-6)
        errors.append({'input':name,'max_absolute_errors':diff})
    example=torch.zeros(1,21,19,19)
    traced=torch.jit.trace(native,example)
start=time.perf_counter()
program=ct.convert(traced,convert_to='milinternal',minimum_deployment_target=ct.target.macOS15,
                   inputs=[ct.TensorType(name='features',shape=example.shape,dtype=np.float32)],
                   compute_precision=ct.precision.FLOAT16)
counts=Counter(operation.op_type for operation in program.functions['main'].operations)
assert counts['scaled_dot_product_attention']==8
report={'probe':'Core ML native SDPA feasibility','target':'macOS15','model':'actual 19x19 initial.pt, width192/layers8/heads6','batch_size':1,'pytorch_fp32_parity':errors,'MIL_native_sdpa_count':counts['scaled_dot_product_attention'],'MIL_matmul_count':counts['matmul'],'conversion_seconds':time.perf_counter()-start,'hardware_execution_tested':False,'speedup_measured':False}
Path('.feature_memo/19路权重迁移初始化/sdpa-feasibility-2026-12-06.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
