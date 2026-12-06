"""Compare exact-input inference caching on actual self-play/evaluation prefixes.

Every worker plays its own game with unchanged 400-visit searches, tree reuse,
seeds and action-selection settings. Prefixes are diagnostics, never replay.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np
import torch
from transformer_go._native import Board
from transformer_go.checkpoint import load_checkpoint
from transformer_go.config import from_dict
from transformer_go.coreml import CoreMLBackend
from transformer_go.evaluate import gatekeeper_temperature
from transformer_go.exploration import selfplay_temperature
from transformer_go.inference import InferenceServer, worker_evaluators
from transformer_go.search import Evaluator, SearchSession, search, choose_action

_STATE=None


def init_worker(channels,raw,phase,moves):
    global _STATE
    torch.set_num_threads(1)
    keys=('selfplay',) if phase=='selfplay' else ('candidate','baseline')
    _STATE=worker_evaluators(channels,keys),from_dict(raw),phase,moves


def play(index):
    evaluators,config,phase,moves=_STATE
    rng=np.random.default_rng(42000+index*100)
    board=Board(config.board_size,config.komi,config.rules)
    sessions=[SearchSession() for _ in evaluators]
    rows=[]
    for move in range(moves):
        chosen=0 if phase=='selfplay' else (move+index)%2
        start=time.perf_counter()
        result=search(board,evaluators[chosen],config.search,seed=int(rng.integers(2**31)),
            noise=phase=='selfplay',min_moves=150 if phase=='selfplay' else 0,score_utility=.05,
            session=sessions[chosen],shaped_noise=phase=='selfplay',policy_correction=phase=='selfplay')
        temperature=(selfplay_temperature(move,board.size,'katago',config.search.temperature_moves)
                     if phase=='selfplay' else gatekeeper_temperature(move,board.size))
        policy=result['selection_policy'] if phase=='selfplay' else result['visits']
        action=choose_action(policy,temperature,rng)
        rows.append({'move':move,'action':action,'seconds':time.perf_counter()-start,
                     'new_simulations':result['new_simulations'],'reused_simulations':result['reused_simulations'],
                     'value':result['value'],'policy_sha256':hashlib.sha256(np.asarray(policy,dtype=np.float64).tobytes()).hexdigest()})
        board=board.play(action)
        for session in sessions:session.advance(action)
        if board.terminal():break
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--moves',type=int,default=16)
    parser.add_argument('--phases',nargs='+',choices=('selfplay','evaluation'),default=['selfplay','evaluation'])
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    model,config,_=load_checkpoint('runs/transfer-19x19/initial.pt',torch.device('cpu'))
    coreml=CoreMLBackend(model,64,layout='auto',adaptive=True)
    coreml.prepare(19)
    destination=Path(args.output)
    report={'workers':args.workers,'moves':args.moves,'simulations':config.search.simulations,
            'note':'Real game prefixes. Evaluation routes two separately cached model keys with identical frozen initial weights.', 'records':[]}
    for phase in args.phases:
        for capacity in (0,16384):
            evaluators={}
            for key in (('selfplay',) if phase=='selfplay' else ('candidate','baseline')):
                evaluator=Evaluator(model,torch.device('cpu'),inference_cache_size=capacity)
                evaluator.coreml,evaluator.backend=coreml,'coreml'
                evaluators[key]=evaluator
            coreml._stats.clear()
            context=multiprocessing.get_context('spawn')
            server=InferenceServer(evaluators,args.workers,context,128,2,
                report=lambda event:print(json.dumps(event),flush=True),phase=phase)
            started=time.perf_counter()
            with server,ProcessPoolExecutor(args.workers,mp_context=context,initializer=init_worker,
                    initargs=(server.channels,config.to_dict(),phase,args.moves)) as pool:
                games=list(pool.map(play,range(args.workers)))
            record={'phase':phase,'cache_capacity':capacity,'seconds':time.perf_counter()-started,
                    'games':games,'inference':server.stats()}
            if capacity:
                baseline=report['records'][-1]['games']
                record['identical_actions']=all([m['action'] for m in a]==[m['action'] for m in b] for a,b in zip(games,baseline))
                record['identical_search']=all([(m['policy_sha256'],m['value']) for m in a]==[(m['policy_sha256'],m['value']) for m in b] for a,b in zip(games,baseline))
            report['records'].append(record)
            destination.write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps({key:value for key,value in record.items() if key!='games'}),flush=True)


if __name__=='__main__':main()
