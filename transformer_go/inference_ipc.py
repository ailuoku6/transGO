"""Shared slots for synchronous, single-request-per-client inference.

The client owns its input until a response arrives, then copies the server's
output before another request. RawArray lifetime follows process references;
there are no named shared-memory segments requiring unlink after failures.
"""
import numpy as np


class SharedInferenceSlots:
    def __init__(self, context, workers, rows, geometry):
        self.workers, self.rows, self.geometry = workers, rows, tuple(geometry)
        channels, size, other = self.geometry
        if workers < 1 or rows < 1 or channels < 1 or size != other or size < 1:
            raise ValueError("invalid shared inference dimensions")
        self.actions = size * size + 1
        self.features = context.RawArray('f', workers * rows * channels * size * size)
        self.legal = context.RawArray('b', workers * rows * self.actions)
        self.outputs = context.RawArray('f', workers * rows * (self.actions + 2))

    def views(self, client):
        if not 0 <= client < self.workers:
            raise ValueError("invalid shared inference client")
        prefix = (self.workers, self.rows)
        features = np.frombuffer(self.features, np.float32).reshape(*prefix, *self.geometry)[client]
        legal = np.frombuffer(self.legal, np.bool_).reshape(*prefix, self.actions)[client]
        outputs = np.frombuffer(self.outputs, np.float32).reshape(*prefix, self.actions + 2)[client]
        return features, legal, outputs

    def accepts(self, features, legal):
        return (features.dtype == np.float32 and legal.dtype == np.bool_
                and features.shape[1:] == self.geometry and legal.shape == (len(features), self.actions)
                and 0 < len(features) <= self.rows)
