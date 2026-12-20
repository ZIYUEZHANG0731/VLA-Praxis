"""Exercise the scoring rules and optionally audit one policy's local results."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.protocol import derived, require, test_episode, test_reset
from scenes.verify import PARAMS, load_case


def exercise():
    require(test_reset(list(range(50)), 3, 50, 3, 0, 50) == 0, 'Final trial maps to RID zero')
    for count, terminated, truncated in [(2, False, True), (301, True, False), (1000, False, False)]:
        def step(action):
            nonlocal n
            n += 1
            return n, 0, n == count and terminated, n == count and truncated, {}

        def predict(obs, seed, call):
            require(obs == 5 * (call - 1), 'Unexpected query boundary')
            return [[0.0] * 7 for _ in range(5)], {}

        n = 0
        result = test_episode(0, step, predict, 17)
        require(n == count and result['success'] == terminated and result['truncated'] == truncated
                and not result['success_at'][300] and result['success_at'][600] == terminated
                and result['calls'] == (n + 4) // 5, result)


def audit(starts, results):
    """Match each expected start to exactly one rollout, regardless of record order."""
    remaining = {}
    for start in starts:
        key = start['id']
        require(key not in remaining, f'Duplicate start {key}')
        remaining[key] = start
    require(remaining, 'No input cases')
    limit = PARAMS['steps_per_episode_limit']
    for result in results:
        key = result['case']
        require(key in remaining, f'Duplicate or unexpected result {key}')
        start = remaining.pop(key)
        require(result['suite'] == PARAMS['suite'], f'Wrong suite {key}')
        for field in ('task', 'ordinal', 'reset_seed', 'policy_seed', 'state_sha256', 'scene_sha256'):
            require(result[field] == start[field], f'Wrong {field} for {key}')
        steps, queries = result['steps'], result['policy_queries']
        require(type(steps) is int and 0 < steps <= limit and len(queries) == (steps + 4) // 5,
                f'Invalid action count {key}')
        for i, query in enumerate(queries):
            require(query['first_action_index'] == 5 * i and
                    query['seed'] == derived(start['policy_seed'], i + 1), f'Unexpected query {key}')
        for field in ('success', 'native_terminated', 'native_truncated'):
            require(type(result[field]) is bool, f'Invalid {field} for {key}')
        done = result['native_terminated'] or result['native_truncated']
        require((done or steps == limit) and result['reached_frozen_horizon'] is (steps == limit),
                f'Unexpected halt {key}')
        terminal = 'task_success' if result['success'] else ('native_terminal' if done else 'action_horizon')
        require(result['terminal'] == terminal, f'Unexpected terminal {key}')
    require(not remaining, f'Missing {len(remaining)} results')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', nargs=2, type=Path, action='append', metavar=('START_DIR', 'RESULT_JSON'),
                        help='Local input and result. Repeat for multiple starts.')
    args = parser.parse_args()
    exercise()
    print('Synthetic checks passed for action blocks, termination, truncation and horizon.')
    if args.case:
        starts = [load_case(folder)[0] for folder, _ in args.case]
        results = [json.loads(path.read_bytes()) for _, path in args.case]
        audit(starts, results)
        print(f'Checked {len(starts)} local episode summaries.')


if __name__ == '__main__':
    main()
