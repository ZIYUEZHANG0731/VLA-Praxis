"""Pure evaluation rules. No simulator, network or model imports."""
from hashlib import sha256
import json
import math

SUITES = ('libero_goal_swap', 'libero_spatial_swap')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def derived(*fields):
    raw = json.dumps(fields, separators=(',', ':')).encode()
    return int.from_bytes(sha256(raw).digest()[:8], 'big') % (2**63)


def test_key(suite, arm, task, trial, repeat):
    """A public seed namespace for new experiments using a 50-state bank."""
    require(suite in SUITES and isinstance(arm, str) and arm and task in range(10)
            and trial in range(1, 51) and type(repeat) is int and repeat >= 0, 'Invalid test key')
    return trial % 50, derived('example-pure-v1', suite, arm, task, trial, repeat)


def test_reset(vectors, task, trial, actual_task, actual_rid, actual_seed):
    """Input is the vetted task's 50-element pruned state array."""
    require(task in range(10) and trial in range(1, 51) and len(vectors) == 50, 'Wrong state bank')
    require((actual_task, actual_rid, actual_seed) == (task, trial % 50, trial), 'Wrong native TEST key')
    return vectors[trial % 50]


def test_episode(observation, step, predict, seed):
    """Unassisted loop. Call on a freshly initialized test environment."""
    calls = steps = 0
    terminated = truncated = False
    while steps < 1000 and not (terminated or truncated):
        calls += 1
        actions, _ = predict(observation, seed, calls)
        require(len(actions) == 5 and all(len(a) == 7 and all(map(math.isfinite, a)) for a in actions),
                'Expected a finite 5 x 7 proposal')
        for action in actions[:1000-steps]:
            observation, _, terminated, truncated, _ = step(action)
            steps += 1
            if terminated or truncated:
                break
    return dict(steps=steps, calls=calls, success=bool(terminated), truncated=bool(truncated),
                success_at={n: bool(terminated and steps <= n) for n in (300, 600, 1000)})
