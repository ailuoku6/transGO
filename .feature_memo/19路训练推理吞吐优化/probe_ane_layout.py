import argparse
import json
from pathlib import Path
import statistics
import time
import numpy as np
import torch
from transformer_go.checkpoint import load_checkpoint
from transformer_go.coreml import CoreMLBackend, OUTPUT_NAMES
from transformer_go._native import Board
from transformer_go.sgf import parse
from ane_layout import ChannelFirstNetwork
from benchmarks.coreml_attention import softmax


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--norm',default='manual')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    model, config, _=load_checkpoint('runs/transfer-19x19/initial.pt',torch.device('cpu'))
    board=Board(19)
    boards=[board]
    sgf=next(Path('runs/transfer-19x19/replay').glob('*.sgf'))
    for node in parse(sgf.read_text())[1:]:
        point=node['B' if 'B' in node else 'W'][0]
        board=board.play(361 if not point else (ord(point[1])-97)*19+ord(point[0])-97)
        if board.move_number in (100,200,300): boards.append(board)
    features=np.stack([boards[i%len(boards)].features() for i in range(args.batch)])
    output=Path(args.output)
    report={'batch':args.batch,'norm':args.norm}
    import coremltools as ct
    original=CoreMLBackend(model,args.batch)
    original._load_model(19)
    baseline=original.predict(features)
    graph=ChannelFirstNetwork(model,19,args.batch,norm=args.norm).eval()
    with torch.inference_mode():
        expected=model(torch.from_numpy(features))
        actual=graph(torch.from_numpy(features))
        report['torch_errors']={name:float((a-expected[name]).abs().max()) for name,a in zip(OUTPUT_NAMES,actual)}
        traced=torch.jit.trace(graph,torch.from_numpy(features),check_trace=False)
    package=Path(f'runs/coreml/experiment-channel-first-{args.norm}-b{args.batch}.mlpackage')
    if not package.exists():
        converted=ct.convert(traced,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS13,
            inputs=[ct.TensorType(name='features',shape=features.shape,dtype=np.float32)],
            outputs=[ct.TensorType(name=name,dtype=np.float32) for name in OUTPUT_NAMES],
            compute_precision=ct.precision.FLOAT16,compute_units=ct.ComputeUnit.CPU_AND_NE,skip_model_load=True)
        converted.save(str(package))
    compiled=ct.models.MLModel(str(package),compute_units=ct.ComputeUnit.CPU_AND_NE)
    result=compiled.predict({'features':features})
    report['vs_baseline']={name:float(np.max(np.abs(result[name]-baseline[name]))) for name in OUTPUT_NAMES}
    report['prob_errors']={name:float(np.max(np.abs(softmax(result[name])-softmax(baseline[name])))) for name in ('policy_logits','value_logits','ownership_logits')}
    print(json.dumps(report),flush=True)
    times={'explicit':[],'channel_first':[]}
    functions={'explicit':lambda:original.predict(features),'channel_first':lambda:compiled.predict({'features':features})}
    for f in functions.values():
        for _ in range(2): f()
    for repeat in range(9):
        for key in (list(functions) if repeat%2 else list(reversed(functions))):
            start=time.perf_counter();functions[key]();times[key].append(time.perf_counter()-start)
    report['times']=times
    report['median_ms']={k:1000*statistics.median(v) for k,v in times.items()}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
