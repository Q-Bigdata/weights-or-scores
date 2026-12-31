"""Four-factor allocation, scalar feasibility and boundary examples. Python 3.10+."""
import itertools as it
import json
import math
import random

PLAYERS = range(4)  # dilution/new criterion, relative weight, certainty, assessment


def evaluate(before, after, added):
    """Rows are retained criteria. added is the signed contribution of new criteria."""
    def value(coalition):
        z = sum(math.prod((b if j in coalition else a)[j] for j in PLAYERS)
                for a, b in zip(before, after, strict=True))
        return z + (added if 0 in coalition else 0)

    phi = [0.] * 4
    for order in it.permutations(PLAYERS):
        s = set()
        old = value(s)
        for j in order:
            s.add(j)
            new = value(s)
            phi[j] += (new - old) / 24
            old = new
    formula = [added, 0., 0., 0.]
    for a, b in zip(before, after):
        for j in PLAYERS:
            for n in PLAYERS:
                for s in it.combinations(set(PLAYERS) - {j}, n):
                    mix = math.prod((b if k in s else a)[k] for k in PLAYERS if k != j)
                    formula[j] += (b[j] - a[j]) * mix / (4 * math.comb(3, n))
    inter = sum((value(s | {0, 3}) - value(s | {0}) - value(s | {3}) + value(s))
                / (3 * math.comb(2, len(s))) for s in (set(), {1}, {2}, {1, 2}))
    closed = sum((b[0]-a[0]) * (b[3]-a[3]) *
                 (2*a[1]*a[2] + 2*b[1]*b[2] + a[1]*b[2] + b[1]*a[2])/6
                 for a, b in zip(before, after))
    err = max(abs(inter-closed), abs(sum(phi)-value(set(PLAYERS))+value(set())),
              *(abs(x-y) for x, y in zip(phi, formula)))
    return dict(error=err, shapley=phi, interaction=inter)


def check():
    rng = random.Random(60226)
    def weights(n):
        raw = [rng.uniform(.01, 1) for _ in range(n)]
        return [x / sum(raw) for x in raw]
    maxerr = excess = 0.
    for i in range(600):
        n = rng.randint(1, 6)
        mass = (0, 1, rng.random())[i % 3]
        w, v = weights(n), weights(n)
        a = [(1, x, rng.random(), rng.uniform(-1, 1)) for x in w]
        b = [(1-mass, x, rng.random(), rng.uniform(-1, 1)) for x in v]
        if mass == 1:
            b = [(0, *x[1:]) for x in a]
        got = evaluate(a, b, mass * rng.uniform(-1, 1))
        maxerr = max(maxerr, got['error'])
        if mass == 1:
            assert got['shapley'][1:] == [0., 0., 0.]
        if mass == 0:
            assert got['shapley'][0] == 0.
        # The sets of held criteria overlap except at their two endpoints.
        pi = [z * rng.random() for z in w] + [0.]
        pj = [0.] + [z * rng.random() for z in v]
        si, sj = [[rng.uniform(-1, 1) for _ in pi] for _ in range(2)]
        dot = lambda p, s: sum(x*y for x, y in zip(p, s))
        lam = rng.random()
        update = [si[0]] + [(1-lam)*x + lam*y for x, y in zip(si[1:], sj[1:])]
        scalar = (1-lam)*dot(pi, si) + lam*dot(pj, sj)
        bound = lam * sum(abs(x-y) for x, y in zip(pi, pj))
        excess = max(excess, abs(dot(pi, update)-scalar)-bound)
    assert max(maxerr, excess) < 1e-12
    # Proportional unequal effective weights. Receiver s=.2, c=.5, sender c=1.
    rates = []
    for k in range(601, 800):
        xj = k / 1000
        xi = .1
        xp = .5 * (.2 + .5 * (xj-.2))
        rates.append((xp-xi)/(xj-xi))
    assert 0 < min(rates) <= max(rates) < 1
    # Only the second coordinate has zero weight. Its distinct rate has no effect.
    for x, y, u, v in it.product([-1., 0., 1.], repeat=4):
        assert (x+.25*(y-x)) + 0*(u+.75*(v-u)) == x+.25*(y-x)
    # Pure third-order term in C, W, S plus a W,S term.
    triple = evaluate([(1,.5,1,0),(1,.5,1,0)], [(.5,.75,1,1),(.5,.25,1,0)], 0)
    assert abs(triple["shapley"][0] - triple["interaction"]/2) > .001
    return dict(trials=600, max_error=maxerr, bound_excess=excess,
                unequal_complements_rate_range=[min(rates),max(rates)],
                zero_weight_grid=81, higher_order=triple)


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
