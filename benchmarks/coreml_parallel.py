"""Check whether concurrent Core ML predictions accelerate identical work."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import statistics
import time
import numpy as np
import torch
from transformer_go.checkpoint import load_checkpoint
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES
from benchmarks.throughput import positions


def main():
    torch.set_num_threads(2)
    model,config,_=load_checkpoint('runs/transfer-19x19/initial.pt',torch.device('cpu'))
    boards,_=positions(config,next(Path('runs/transfer-19x19/replay').glob('*.sgf')))
    features=np.stack([boards[i%len(boards)].features() for i in range(128)])
    large=CoreMLBackend(model,64,layout='auto')
    small=CoreMLBackend(model,16,layout='auto')
    large.prepare(19);small.prepare(19)
    def serial():return small.predict(features)
    with ThreadPoolExecutor(4) as pool:
        def parallel():
            pieces=list(pool.map(small.predict,[features[i:i+16] for i in range(0,128,16)]))
            return {key:np.concatenate([piece[key] for piece in pieces]) for key in OUTPUT_NAMES}
        functions={'batch64':lambda:large.predict(features),'batch16_serial':serial,'batch16_parallel4':parallel}
        reference=large.predict(features)
        result={}
        for name,call in functions.items():
            value=call()
            result[name]={'errors':{key:float(np.max(np.abs(value[key]-reference[key]))) for key in OUTPUT_NAMES},'seconds':[]}
            for _ in range(2):call()
        for repeat in range(9):
            for name in (list(functions) if repeat%2 else list(reversed(functions))):
                started=time.perf_counter();functions[name]();result[name]['seconds'].append(time.perf_counter()-started)
        for row in result.values():row['median_ms']=1000*statistics.median(row['seconds'])
    Path('.feature_memo/19路训练推理吞吐优化/coreml-parallel.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
