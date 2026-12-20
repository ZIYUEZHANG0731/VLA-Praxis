"""Check bundled LIBERO-PRO tasks or two locally generated, paired starts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
PARAMS = json.loads((ROOT / 'physics.json').read_bytes())
# LIBERO goal task IDs also index the kinematic targets in simulate.py.
TASKS = (
    'open_the_middle_drawer_of_the_cabinet.bddl',
    'put_the_bowl_on_the_stove.bddl',
    'put_the_wine_bottle_on_top_of_the_cabinet.bddl',
    'open_the_top_drawer_and_put_the_bowl_inside.bddl',
    'put_the_bowl_on_top_of_the_cabinet.bddl',
    'push_the_plate_to_the_front_of_the_stove.bddl',
    'put_the_cream_cheese_in_the_bowl.bddl',
    'turn_on_the_stove.bddl',
    'put_the_bowl_on_the_plate.bddl',
    'put_the_wine_bottle_on_the_rack.bddl',
)
TAGS = 'WAPCKSR'
NAMES = 'wine_bottle akita_black_bowl plate cream_cheese wooden_cabinet flat_stove wine_rack'.split()
REGIONS = 'wine_bottle akita_black_bowl plate cream_cheese cabinet stove wine_rack'.split()
ON = re.compile(r'\(On (\w+)_1 main_table_(\w+)_region\)')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def layout_of(raw):
    initial = raw.decode().split('(:init')[1].split('(:goal')[0]
    pairs = ON.findall(initial)
    check([obj for obj, _ in pairs] == NAMES, 'Object order')
    layout = ''.join(TAGS[REGIONS.index(r)] for _, r in pairs)
    check(sorted(layout) == sorted(TAGS), 'Repeated region in BDDL')
    return layout


def generate(raw, layout):
    """Only substitute the region in each original (:init ...) placement."""
    check(isinstance(layout, str) and sorted(layout) == sorted(TAGS), f'Expected a permutation of {TAGS}')
    before, rest = raw.decode().split('(:init')
    initial, goal = rest.split('(:goal')

    def replace(match):
        tag = layout[NAMES.index(match[1])]
        return f"(On {match[1]}_1 main_table_{REGIONS[TAGS.index(tag)]}_region)"

    return (before + '(:init' + ON.sub(replace, initial) + '(:goal' + goal).encode()


def case_spec(task, ordinal, layout=None):
    """Use the same reset and policy streams across layouts for a task and ordinal."""
    check(type(task) is int and task in range(len(TASKS)), 'Invalid task')
    check(type(ordinal) is int and ordinal >= 0, 'Invalid ordinal')
    raw = (ROOT / 'original' / TASKS[task]).read_bytes()
    base = layout_of(raw)
    layout = base if layout is None else layout
    variant = generate(raw, layout)
    row = dict(id=f't{task:02d}/k{ordinal}/{layout}', task=task, ordinal=ordinal, layout=layout,
               original_sha256=sha256(raw).hexdigest(), bddl_sha256=sha256(variant).hexdigest())
    for stream in ('reset', 'policy'):
        key = f"example-scenes-v1/{PARAMS['suite']}/{task}/{ordinal}/{stream}"
        row[stream + '_seed'] = int.from_bytes(sha256(key.encode()).digest()[:4], 'big')
    return row, variant


def load_case(folder):
    """Verify a local sample. The simulator checks the numerical state on replay."""
    row = json.loads((folder / 'case.json').read_bytes())
    expected, variant = case_spec(row['task'], row['ordinal'], row['layout'])
    check(all(row[k] == v for k, v in expected.items()), 'Case metadata differs from task or seed key')
    path = folder / TASKS[row['task']]
    check(path.read_bytes() == variant, 'Modified language, goal or layout')
    data = (folder / 'state.npy').read_bytes()
    check(sha256(data).hexdigest() == row['file_sha256'], 'NPY digest differs')
    check(data.startswith(b'\x93NUMPY\x01\x00'), 'Expected a version 1 NPY')
    offset = 10 + int.from_bytes(data[8:10], 'little')
    check(10 < offset < len(data) and sha256(data[offset:]).hexdigest() == row['state_sha256'],
          'State digest differs')
    check(set(row['cpu_replay']['cameras']) == set(PARAMS['cameras']), 'Expected both cameras')
    check(sha256((row['scene_sha256'] + ':' + row['state_sha256']).encode()).hexdigest()
          == row['scene_state_sha256'], 'Scene and state digest differs')
    return row, data, path


def verify_pair(left, right):
    for key in ('task', 'ordinal', 'reset_seed', 'policy_seed'):
        check(left[key] == right[key], f'Different {key} in pair')
    check(left['bddl_sha256'] != right['bddl_sha256'], 'Repeated layout')
    identities = set()
    for row in (left, right):
        identities.update([row['state_sha256'], row['cpu_replay']['settled_state_sha256']])
    check(len(identities) == 4, 'Repeated raw or settled state')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', type=Path, nargs=2, metavar=('LEFT', 'RIGHT'),
                        help='Two directories created by simulate.py')
    args = parser.parse_args()
    check(set(TASKS) == {p.name for p in (ROOT / 'original').glob('*.bddl')}, 'Unexpected task list')
    for task, name in enumerate(TASKS):
        _, rebuilt = case_spec(task, 0)
        check(rebuilt == (ROOT / 'original' / name).read_bytes(), name)
    print(f'Checked {len(TASKS)} upstream BDDL tasks. No simulation performed.')
    if args.pair:
        verify_pair(*(load_case(folder)[0] for folder in args.pair))
        print('Local pair verified.')


if __name__ == '__main__':
    main()
