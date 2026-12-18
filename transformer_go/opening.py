"""19x19 empty-board search and independent self-play starts."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def geometry():
    """D4 orbits identified by the sorted pair of distances to nearest edges."""
    groups = {}
    masks = {k: [] for k in ("corner", "side", "center", "star", "outer_two_lines")}
    for action in range(361):
        y, x = divmod(action, 19)
        a, b = sorted((min(x+1, 19-x), min(y+1, 19-y)))
        groups.setdefault((a, b), []).append(action)
        masks["corner" if b <= 5 else "center" if a >= 6 else "side"].append(action)
        if a == b == 4:
            masks["star"].append(action)
        if a <= 2:
            masks["outer_two_lines"].append(action)
    return tuple(groups.values()), masks


class OpeningRounds:
    """Schedule root edges. Each round uses the backed-up Q of the previous one."""
    def __init__(self, seed):
        self.groups, _ = geometry()
        rng = np.random.default_rng([seed, 5501])
        self.points = np.array([rng.choice(group) for group in self.groups])
        self.active = rng.permutation(len(self.groups))
        self.rounds = []
        self.max_count = 0

    def scores(self, priors, q):
        # Compare per-point priors, so an orbit of eight has no automatic
        # advantage over the four stars. Temper the inherited 9x9 prior.
        priors = np.asarray(priors)
        prior = np.array([priors[g].mean() for g in self.groups])
        return .5 * np.log(np.maximum(prior, 1e-12)) + (50 + self.max_count) * np.asarray(q)[self.points]

    def __call__(self, priors, q, remaining):
        if self.rounds:
            scores = self.scores(priors, q)
            order = np.argsort(-scores[self.active], kind="stable")
            self.active = self.active[order[:min(len(order)//2, remaining)]]
        count = len(self.active)
        # 400 visits -> 55x2, 27x3, 13x5, 6x12, 3x24. Scale for other budgets.
        stages = (2, 3, 5, 12, 24)
        planned = (400, 290, 209, 144, 72)
        i = len(self.rounds)
        repeats = max(1, round(remaining * stages[i] / planned[i]))
        budget = remaining if count <= 3 or remaining < 2*count else count*repeats
        self.rounds.append((count, budget))
        self.max_count += (budget + count - 1)//count
        return np.resize(self.points[self.active], budget).tolist()

    def finish(self, result):
        # Root visits encode the schedule. Use a value-improved, noise-free
        # policy for learning. All members of the same orbit get equal mass.
        scores = self.scores(result["base_priors"], result["action_values"])
        policy = np.zeros(362)
        for group, weight in zip(self.groups, np.exp(scores - scores.max())):
            policy[group] = weight
        policy /= policy.sum()
        # Play a searched representative so advancing the tree remains valid.
        # Self-play noise influences selection but is never a direct label.
        final = self.scores(result["root_priors"], result["action_values"])[self.active]
        decision = np.zeros(362)
        decision[self.points[self.active]] = np.exp(final - final.max())
        decision /= decision.sum()
        result.update(opening_rounds=self.rounds, decision_policy=decision.tolist(),
                      selection_policy=policy.tolist(),
                      selection_weights=(policy * result["simulations"]).tolist())
        return result


def random_opening(config, seed):
    """Use the same draw as fork selection, with disjoint probability intervals."""
    probability = config.search.random_opening_probability
    if not probability:
        return [], None
    rng = np.random.default_rng([seed, 7129])
    draw = rng.random() - config.search.fork_probability
    if not 0 <= draw < probability:
        return [], None
    from ._native import Board
    board = Board(config.board_size, config.komi, config.rules)
    _, regions = geometry()
    kinds = ("corner", "side", "center")
    kind = str(rng.choice((*kinds, "mixed"), p=[.4, .2, .2, .2]))
    length = int(rng.integers(2 if kind == "mixed" else 1, 5))
    # Use interior points and distinct regions at the start of a mixed line.
    order = rng.permutation(kinds)
    actions = []
    for i in range(length):
        region = order[i % 3] if kind == "mixed" else kind
        points = [a for a in regions[region] if a not in regions["outer_two_lines"] and board.legal(a)]
        action = int(rng.choice(points))
        board = board.play(action)
        actions.append(action)
    return actions, kind
