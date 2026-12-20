"""Check a locally generated LIBERO-PRO start and optionally evaluate a policy."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.protocol import derived, require
from scenes.verify import PARAMS, load_case


def predictor(weights, norm):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from rpent.robots.components.pi05_vla_client import _encode_obs_libero
    from rpent.robots.components import pi05_vla_server as server

    require(norm.is_file() and weights.exists(), 'Need a checkpoint and parent normalization statistics')
    base_cfg = server.build_model_cfg

    def with_norm(model_path, emb_cfg):
        cfg = base_cfg(model_path, emb_cfg)
        OmegaConf.update(cfg, 'openpi_data.norm_stats_path', str(norm.resolve()), force_add=True)
        return cfg

    torch.manual_seed(0)
    np.random.seed(0)
    server.build_model_cfg = with_norm
    try:
        model = server.Pi05VLAFacade(model_path=str(weights.resolve()), embodiment='libero')._model
    finally:
        server.build_model_cfg = base_cfg
    device = next(model.parameters()).device

    def predict(observation, episode_seed, call):
        seed = derived(episode_seed, call)
        generator = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn((1,model.action_horizon,model.action_dim), device=device, generator=generator)
        with torch.no_grad():
            actions, _ = model.predict_action_batch(_encode_obs_libero(observation), mode='eval',
                                                    rng=generator, noise=noise)
        action_block = actions.detach().cpu().numpy().astype(np.float32)[0]
        return action_block, {'seed': seed, 'noise_sha256': sha256(noise.cpu().numpy().tobytes()).hexdigest()}
    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path, help='Directory created by scenes/simulate.py')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--norm', type=Path)
    parser.add_argument('--out', type=Path, help='New directory for the result and trajectory')
    args = parser.parse_args()
    row, data, bddl = load_case(args.case.resolve())
    print('Verified input', row['id'], row['file_sha256'])
    if not any((args.out, args.weights, args.norm)):
        return
    if not all((args.out, args.weights, args.norm)):
        parser.error('To run an episode, supply --out, --weights and --norm together')
    require(not os.path.lexists(args.out), 'Output path exists')
    for name in ('LIBERO_PERTURBATION','LIBERO_SUFFIX','LIBERO_ROBOT_BASE'):
        os.environ.pop(name, None)
    os.environ['LIBERO_TYPE'] = 'pro'
    os.environ['VLA_LIBERO_MP_START_METHOD'] = 'spawn'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import numpy as np
    from evaluation.runtime import rollout
    predict = predictor(args.weights, args.norm)
    result, arrays = rollout(PARAMS, row, data, bddl, predict)
    args.out.mkdir()
    with (args.out/'trajectory.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    with (args.out/'result.json').open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(result['terminal'], result['steps'])


if __name__ == '__main__':
    main()
