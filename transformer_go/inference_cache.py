"""Bounded exact-input cache for an immutable inference model.

Keys contain losslessly compressed input bytes, shape and dtype. Python's
mapping compares the full key, so a hash collision cannot reuse another input.
No board-hash, symmetry or approximate position matching is used.
"""
from collections import Counter, OrderedDict
import time
import zlib

import numpy as np


class InferenceCache:
    def __init__(self, capacity, max_bytes=128 * 1024 * 1024):
        if type(capacity) is not int or capacity < 0:
            raise ValueError('inference_cache_size must be a nonnegative integer')
        self.capacity, self.max_bytes = capacity, max_bytes
        self.entries = OrderedDict()
        self.bytes = 0
        self.generation = None
        self.counts = Counter()
        self.lookup_seconds = 0.0

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def stats(self):
        positions = self.counts['positions']
        avoided = self.counts['hits'] + self.counts['deduplicated']
        return {**self.counts, 'entries': len(self.entries), 'capacity': self.capacity,
                'payload_bytes': self.bytes, 'lookup_seconds': self.lookup_seconds,
                'avoided_fraction': avoided / positions if positions else 0.0}

    def evaluate(self, features, legal, forward, generation):
        if generation != self.generation:
            self.clear()
            self.generation = generation
        if not self.capacity:
            return forward(features, legal)
        features, legal = np.asarray(features), np.asarray(legal)
        if len(features) == 0 or len(features) != len(legal):
            raise ValueError('inference requires matching nonempty features and legal masks')
        started = time.perf_counter()
        geometry = (features.shape[1:], features.dtype.str, legal.shape[1:], legal.dtype.str)
        keys, missing, found = [], OrderedDict(), {}
        for row in range(len(features)):
            key = (*geometry, zlib.compress(features[row].tobytes() + legal[row].tobytes(), 1))
            keys.append(key)
            entry = self.entries.get(key)
            if entry is not None:
                found[key] = entry[0]
                self.entries.move_to_end(key)
                self.counts['hits'] += 1
            elif key in missing:
                self.counts['deduplicated'] += 1
            else:
                missing[key] = row
        self.counts['calls'] += 1
        self.counts['positions'] += len(features)
        self.lookup_seconds += time.perf_counter() - started
        if missing:
            indices = np.fromiter(missing.values(), dtype=np.int64)
            batch = (features, legal) if len(indices) == len(features) else (features[indices], legal[indices])
            outputs = forward(*batch)
            if len(outputs) != 3 or any(len(value) != len(indices) for value in outputs):
                raise ValueError('invalid evaluator output shapes for inference cache')
            if any(not np.isfinite(value).all() for value in outputs):
                raise RuntimeError('non-finite predictions cannot enter the inference cache')
            self.counts['forward_positions'] += len(indices)
            for row, key in enumerate(missing):
                result = tuple(np.array(value[row], dtype=np.float32, copy=True) for value in outputs)
                found[key] = result
                size = len(key[-1]) + sum(value.nbytes for value in result)
                if size <= self.max_bytes:
                    self.entries[key] = (result, size)
                    self.bytes += size
                    while len(self.entries) > self.capacity or self.bytes > self.max_bytes:
                        _, (_, removed_bytes) = self.entries.popitem(last=False)
                        self.bytes -= removed_bytes
        # Independent storage for callers, including duplicate rows and cache hits.
        return tuple(np.stack([found[key][head] for key in keys]) for head in range(3))
