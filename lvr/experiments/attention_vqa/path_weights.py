"""CPU scalar registry; random controls never consume the generation RNG."""
import random
import math

MODES = ('uniform', 'lv_weighted', 'lv_weighted_normalized', 'random_weighted')


class LVMassRegistry:
    def __init__(self, seed=0):
        self.masses = {}
        self.seed = seed
        self.permutations = {}

    def commit(self, position, mass):
        if position in self.masses or not math.isfinite(mass) or mass < 0:
            raise ValueError('Invalid or duplicate latent LV mass')
        self.masses[position] = float(mass)

    def weights(self, positions, query_position, mode):
        if mode not in MODES:
            raise ValueError('Unknown TL weighting mode')
        if any(p >= query_position or p not in self.masses for p in positions):
            raise ValueError('TL requires completed previous latent positions')
        values = [self.masses[p] for p in positions]
        if mode == 'uniform':
            return [1.0] * len(values)
        if mode in ('lv_weighted_normalized', 'random_weighted') and values:
            average = sum(values) / len(values)
            # No visual evidence: do not invent a uniform boost.
            values = [v / average for v in values] if average else [0.0] * len(values)
        if mode == 'random_weighted':
            key = tuple(positions)
            if key not in self.permutations:
                order = list(range(len(values)))
                random.Random(f'{self.seed}:{key}').shuffle(order)
                self.permutations[key] = order
            values = [values[i] for i in self.permutations[key]]
        return values
