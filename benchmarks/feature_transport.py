"""CPU diagnostic for lossless bit-packed IPC candidates; not production."""
import argparse
import json
from pathlib import Path
import pickle
import statistics
import time

import numpy as np

from transformer_go._native import Board
from transformer_go.sgf import parse


def pack(features, legal):
    # Check exact float bits, including signed zero; arbitrary inputs fall back.
    if features.dtype != np.float32 or features.ndim != 4 or features.shape[1] != 21:
        return 'raw', features, legal
    binary = features[:, :19]
    constants = features[:, 19:, :1, :1]
    bits = binary.view(np.uint32)
    if (not np.logical_or(bits == 0, bits == 0x3f800000).all()
            or not np.all(features[:, 19:].view(np.uint32) == constants.view(np.uint32))):
        return 'raw', features, legal
    return ('packed', features.shape,
            np.packbits(binary.astype(np.uint8).reshape(len(features), -1), axis=1),
            constants[:, :, 0, 0].copy(), legal)


def unpack(payload):
    if payload[0] == 'raw':
        return payload[1:]
    _, shape, bits, constants, legal = payload
    batch, channels, n, m = shape
    features = np.empty(shape, np.float32)
    features[:, :19] = np.unpackbits(bits, axis=1, count=19*n*m).reshape(batch, 19, n, m)
    features[:, 19:] = constants[:, :, None, None]
    return features, legal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    sgf = json.loads(Path('.feature_memo/19路训练推理吞吐优化/async-production.json').read_text())['sgf']
    board = Board(19)
    boards = [board]
    for node in parse(Path(sgf).read_text())[1:]:
        move = node.get('B', node.get('W'))
        if move is None:
            continue
        coord = move[0]
        board = board.play(361 if not coord else (ord(coord[1])-97)*19 + ord(coord[0])-97)
        if board.move_number in (100, 200, 300):
            boards.append(board)
        if board.move_number >= 300:
            break
    source = np.stack([b.features() for b in boards])
    masks = np.asarray([b.legal_mask() for b in boards], bool)
    report = dict(scope='CPU pickle/codec microbenchmark; excludes actual IPC and network inference', records=[])
    for count in (1, 16):
        indices = np.arange(count) % len(source)
        features, legal = source[indices], masks[indices]
        timings = {'raw': [], 'packed': []}
        payload_bytes = {}
        for repeat in range(11):
            for mode in (['raw', 'packed'] if repeat % 2 == 0 else ['packed', 'raw']):
                began = time.perf_counter()
                for _ in range(100):
                    payload = ('raw', features, legal) if mode == 'raw' else pack(features, legal)
                    serialized = pickle.dumps(payload, protocol=4)
                    actual, mask = unpack(pickle.loads(serialized))
                timings[mode].append((time.perf_counter()-began)/100)
                payload_bytes[mode] = len(serialized)
                assert actual.tobytes() == features.tobytes() and mask.tobytes() == legal.tobytes()
        report['records'].append(dict(count=count, serialized_bytes=payload_bytes,
                                      median_us={k:statistics.median(v)*1e6 for k,v in timings.items()},
                                      samples_seconds=timings, bitwise_equal=True))
    atypical = source.copy()
    for value in (-0., .5, np.nan):
        atypical[:, 0, 0, 0] = value
        payload = pack(atypical, masks)
        assert payload[0] == 'raw' and unpack(payload)[0].tobytes() == atypical.tobytes()
    report['noncanonical_fallback_verified'] = True
    Path(args.output).write_text(json.dumps(report, indent=2)+chr(10))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
