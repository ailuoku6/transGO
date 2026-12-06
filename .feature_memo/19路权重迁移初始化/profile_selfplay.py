import json
from pathlib import Path
import time
import numpy as np
import torch
from transformer_go._native import Board
from transformer_go.checkpoint import load_checkpoint
from transformer_go.search import Evaluator, search
from transformer_go.sgf import parse
from transformer_go.runtime import synchronize

root=Path('/Users/ailuoku6/web_project/transformerGo')
checkpoint=root/'runs/transfer-19x19/initial.pt'
model,config,_=load_checkpoint(checkpoint,torch.device('cpu'))
positions={'empty':Board(19,config.komi,config.rules)}
sgf=next((root/'runs/transfer-19x19/replay').glob('*.sgf'))
board=positions['empty']
for node in parse(sgf.read_text())[1:201]:
    key='B' if 'B' in node else 'W'
    point=node[key][0]
    action=361 if not point else (ord(point[1])-97)*19+ord(point[0])-97
    board=board.play(action)
positions['move_200']=board

class TimedEvaluator(Evaluator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.feature_seconds=self.inference_seconds=0.
    def __call__(self,boards):
        start=time.perf_counter()
        features=np.stack([b.features() for b in boards])
        legal=np.asarray([b.legal_mask() for b in boards],dtype=bool)
        self.feature_seconds+=time.perf_counter()-start
        start=time.perf_counter()
        out=self.evaluate_arrays(features,legal)
        synchronize(self.device)
        self.inference_seconds+=time.perf_counter()-start
        return out
    def reset_metrics(self):
        self.feature_seconds=self.inference_seconds=0.
        self.calls=self.positions=0

records=[]
for backend in ('coreml','torch'):
    device=torch.device('cpu' if backend=='coreml' else 'mps')
    if device.type=='mps' and not torch.backends.mps.is_available():
        print(json.dumps({'backend':backend,'unavailable':'MPS unavailable'}),flush=True)
        continue
    start=time.perf_counter()
    evaluator=TimedEvaluator(model.to(device),device,backend=backend,coreml_batch_size=16,coreml_cache_dir=str(root/'runs/coreml'))
    evaluator.prepare(19)
    evaluator([positions['empty']]*16)
    startup=time.perf_counter()-start
    print(json.dumps({'backend':backend,'startup_seconds':startup}),flush=True)
    for name,board in positions.items():
        search(board,evaluator,config.search,seed=41,min_moves=180,score_utility=0.05)
        for unused in range(3):
            evaluator.reset_metrics()
            start=time.perf_counter()
            result=search(board,evaluator,config.search,seed=42,min_moves=180,score_utility=0.05)
            synchronize(device)
            elapsed=time.perf_counter()-start
            record={'backend':backend,'position':name,'seconds':elapsed,
                    'inference_seconds':evaluator.inference_seconds,'feature_seconds':evaluator.feature_seconds,
                    'other_seconds':elapsed-evaluator.inference_seconds-evaluator.feature_seconds,
                    'calls':evaluator.calls,'positions':evaluator.positions,
                    'mean_batch':evaluator.positions/evaluator.calls,'simulations':result['simulations']}
            records.append(record)
            print(json.dumps(record),flush=True)
    del evaluator
    model=model.cpu()
    if device.type=='mps':
        torch.mps.empty_cache()

report={'measurement':'19x19 search, 400 simulations, 16 leaf batch, no tree reuse, live training concurrently using ANE; timings include contention, not isolated backend ranking','warmup':'16-row inference plus one search per position/backend, then three repetitions','records':records}
(root/'.feature_memo/19路权重迁移初始化/performance-2026-12-06.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
