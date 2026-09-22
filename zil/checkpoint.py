"""Strict tensor-only release checkpoint loading."""
import json
from pathlib import Path

SCHEMA = 'zil.pose.v1'
DEFAULT_MODEL_ID = 'ZijunLi/ZIL'
DEFAULT_FILENAME = 'zil-inference.safetensors'


def resolve_checkpoint(source=DEFAULT_MODEL_ID, filename=DEFAULT_FILENAME, revision=None,
                       token=None, cache_dir=None, local_files_only=False):
    """Resolve a local checkpoint/directory or a Hugging Face model repo."""
    path = Path(source).expanduser()
    if path.is_file():
        return path.resolve()
    if path.is_dir():
        candidate = path / filename
        if candidate.is_file():
            return candidate.resolve()
        candidates = sorted(path.glob('*.safetensors'))
        if len(candidates) == 1:
            return candidates[0].resolve()
        raise FileNotFoundError(
            f'Could not select a checkpoint in {path}; expected {filename!r} '
            'or exactly one .safetensors file'
        )

    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(
        repo_id=str(source), filename=filename, revision=revision, token=token,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        local_files_only=local_files_only,
    ))


def validate_config(config):
    from .config import DEFAULT_CONFIG
    if config != DEFAULT_CONFIG:
        raise ValueError('Unsupported inference configuration for zil.pose.v1')
    return config


def validate_state(model, state):
    expected = model.state_dict()
    missing, unexpected = sorted(expected.keys() - state.keys()), sorted(state.keys() - expected.keys())
    mismatches = {k: {'expected': [list(expected[k].shape), str(expected[k].dtype)],
                       'provided': [list(state[k].shape), str(state[k].dtype)]}
                  for k in expected.keys() & state.keys()
                  if expected[k].shape != state[k].shape or expected[k].dtype != state[k].dtype}
    if missing or unexpected or mismatches:
        raise ValueError(json.dumps(dict(missing=missing, unexpected=unexpected, mismatches=mismatches)))


def load_model(path, device='cuda:0'):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from .models.zil import ZIL
    if torch.device(device).type != 'cuda':
        raise ValueError(
            'Full ZIL inference requires CUDA because the sparse-convolution '
            'backbone has no supported CPU path'
        )
    path = Path(path)
    if path.suffix != '.safetensors':
        raise ValueError('Public inference accepts .safetensors checkpoints only')
    with safe_open(path, framework='pt', device='cpu') as f:
        metadata = f.metadata() or {}
    if metadata.get('schema') != SCHEMA:
        raise ValueError('Missing or unsupported ZIL checkpoint schema')
    config = validate_config(json.loads(metadata['inference_config']))
    model = ZIL(config)
    state = load_file(path, device='cpu')
    validate_state(model, state)
    model.load_state_dict(state, strict=True, assign=True)
    model.to(torch.device(device)).eval().requires_grad_(False)
    return model, config
