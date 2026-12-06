"""Compare compute-unit mappings of the same immutable Core ML package."""
from pathlib import Path
import json
import statistics
import time
import numpy as np
import torch
from transformer_go.checkpoint import load_checkpoint
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES
from benchmarks.throughput import positions, softmax


def main():
    torch.set_num_threads(2)
    import coremltools as ct
    model, config, _ = load_checkpoint('runs/transfer-19x19/initial.pt', torch.device('cpu'))
    boards, _ = positions(config, next(Path('runs/transfer-19x19/replay').glob('*.sgf')))
    features = np.stack([boards[i%len(boards)].features() for i in range(64)])
    backend = CoreMLBackend(model, 64, layout='auto')
    original = backend._load_model(19)
    path = backend.cache_dir / f'{backend.fingerprint}-19x19.mlpackage'
    models = {'CPU_AND_NE': original}
    for name in ('CPU_AND_GPU', 'ALL'):
        models[name] = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit,name))
    baseline = models['CPU_AND_NE'].predict({'features':features})
    rows = {}
    for name, compiled in models.items():
        output = compiled.predict({'features':features})
        rows[name] = {'seconds': [], 'max_abs_errors': {key:float(np.max(np.abs(output[key]-baseline[key]))) for key in OUTPUT_NAMES},
                      'probability_errors': {key:float(np.max(np.abs(softmax(output[key])-softmax(baseline[key])))) for key in ('policy_logits','value_logits','ownership_logits')}}
        for _ in range(2): compiled.predict({'features':features})
        print(json.dumps({'ready':name,**rows[name]}),flush=True)
    for repeat in range(9):
        for name in (list(models) if repeat%2 else list(reversed(models))):
            start=time.perf_counter();models[name].predict({'features':features})
            rows[name]['seconds'].append(time.perf_counter()-start)
    for row in rows.values():row['median_ms']=statistics.median(row['seconds'])*1000
    Path('.feature_memo/19路训练推理吞吐优化/hardware-mapping.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows),flush=True)


if __name__=='__main__':main()
