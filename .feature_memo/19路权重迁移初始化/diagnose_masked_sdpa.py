import json
from pathlib import Path
import numpy as np
import torch
from transformer_go.checkpoint import load_checkpoint
from transformer_go.coreml import CoreMLBackend,ExportNetwork
from transformer_go._native import Board
from transformer_go.sgf import parse

torch.set_num_threads(2)
model,config,_=load_checkpoint('runs/transfer-19x19/initial.pt',torch.device('cpu'))
board=Board(19)
boards=[board]
for node in parse(Path('runs/transfer-19x19/replay/68fc5106-f3c5-4f09-9e81-a9ec145b44fd.sgf').read_text())[1:301]:
 p=node['B' if 'B' in node else 'W'][0]
 board=board.play(361 if not p else (ord(p[1])-97)*19+ord(p[0])-97)
 if board.move_number in (100,200,300): boards.append(board)
features=np.stack([boards[i%4].features() for i in range(16)])
backend=CoreMLBackend(model,16,attention='sdpa')
compiled=backend._load_model(19)
ane=backend.predict(features)
package=Path('runs/coreml')/f'{backend.fingerprint}-19x19.mlpackage'
cpu=backend.ct.models.MLModel(str(package),compute_units=backend.ct.ComputeUnit.CPU_ONLY)
cpu_out=cpu.predict({'features':features})
print(json.dumps({'cpu_vs_ane':{key:float(np.max(np.abs(cpu_out[key]-ane[key]))) for key in ane}}),flush=True)
with torch.inference_mode():
 model.config.global_every=1
 allglobal=model(torch.from_numpy(features))
 model.config.global_every=2
 ref=model(torch.from_numpy(features))
 for name,output in [('cpu',cpu_out),('ane',ane)]:
  print(json.dumps({'device':name,'max_errors_reference':{key:float(np.max(np.abs(output[key]-ref[key].numpy()))) for key in output},'max_errors_all_global':{key:float(np.max(np.abs(output[key]-allglobal[key].numpy()))) for key in output}}),flush=True)
