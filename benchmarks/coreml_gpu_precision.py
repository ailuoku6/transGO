"""Validate full-float Core ML GPU execution against FP32 PyTorch."""
from pathlib import Path
import json
import statistics
import time
import numpy as np
import torch
from transformer_go.checkpoint import load_checkpoint
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES
from transformer_go.coreml_layout import ChannelFirstNetwork
from benchmarks.throughput import positions, softmax


def main():
    torch.set_num_threads(2)
    import coremltools as ct
    model,config,_=load_checkpoint('runs/transfer-19x19/initial.pt',torch.device('cpu'))
    boards,_=positions(config,next(Path('runs/transfer-19x19/replay').glob('*.sgf')))
    samples=np.stack([b.features() for b in boards]);indices=np.arange(64)%len(samples);features=samples[indices]
    with torch.inference_mode():reference={k:v.numpy()[indices] for k,v in model(torch.from_numpy(samples)).items()}
    original=CoreMLBackend(model,64,layout='auto');original.prepare(19)
    package=Path('runs/coreml/experiment-gpu-float32-19-b64.mlpackage')
    if not package.exists():
        graph=ChannelFirstNetwork(model,19,64).eval()
        with torch.inference_mode():traced=torch.jit.trace(graph,torch.from_numpy(features),check_trace=False)
        converted=ct.convert(traced,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS13,
            inputs=[ct.TensorType(name='features',shape=features.shape,dtype=np.float32)],
            outputs=[ct.TensorType(name=name,dtype=np.float32) for name in OUTPUT_NAMES],
            compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_AND_GPU,skip_model_load=True)
        converted.save(str(package))
    gpu=ct.models.MLModel(str(package),compute_units=ct.ComputeUnit.CPU_AND_GPU)
    functions={'ane_fp16':lambda:original.predict(features),'gpu_fp32':lambda:gpu.predict({'features':features})}
    result={}
    for name,call in functions.items():
        values=call()
        result[name]={'seconds':[],'errors':{key:float(np.max(np.abs(values[key]-reference[key]))) for key in OUTPUT_NAMES},
                      'probability_errors':{key:float(np.max(np.abs(softmax(values[key])-softmax(reference[key])))) for key in ('policy_logits','value_logits','ownership_logits')}}
        for _ in range(2):call()
    for repeat in range(9):
        for name in (list(functions) if repeat%2 else list(reversed(functions))):
            start=time.perf_counter();functions[name]();result[name]['seconds'].append(time.perf_counter()-start)
    for row in result.values():row['median_ms']=statistics.median(row['seconds'])*1000
    Path('.feature_memo/19路训练推理吞吐优化/coreml-gpu-fp32.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
