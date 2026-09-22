# Adapted from the internal Pi3-licensed source snapshot for the ZIL
# research candidate. See license/THIRD_PARTY_NOTICES.md#pi3-source-license.
"""Exact point preparation extracted for ZIL inference."""
import numpy as np
import torch
from ..models.utonia import transform as utonia_transform
from ..models.utonia.data import collate_fn as utonia_collate_fn
_transform = utonia_transform.default(scale=1.0, apply_z_positive=False)

def prepare_pc_data(coord_list, device, rigid_aug_params=None):
    """
    Preprocess a batch of point clouds for Utonia encoder.

    Coords are expected to be already normalized by
    BaseDataset._normalize_for_zil.
    This function optionally applies the configured rotation/translation,
    then runs GridSample voxelization and tensor conversion.  No CenterShift
    is done at this stage.

    Args:
        coord_list: list of np.ndarray [N_b, 3], one per scene
        device:     torch device
        rigid_aug_params: optional dict containing per-scene ``rot_mat``
            [B, 3, 3] and ``translation_pc`` [B, 3].  The transform
            ``coord' = R @ coord + t`` is applied before GridSample and the
            Utonia encoder.  Values may be numpy arrays or torch tensors.

    Returns:
        dict with keys matching Utonia's collate_fn output:
            coord      [total_pts, 3]
            grid_coord [total_pts, 3]
            feat       [total_pts, 9]
            offset     [B]
    """
    point_list = []

    rotations = translations = None
    if rigid_aug_params is not None:
        rotations = rigid_aug_params['rot_mat']
        translations = rigid_aug_params['translation_pc']
        if isinstance(rotations, torch.Tensor):
            rotations = rotations.detach().float().cpu().numpy()
        else:
            rotations = np.asarray(rotations, dtype=np.float32)
        if isinstance(translations, torch.Tensor):
            translations = translations.detach().float().cpu().numpy()
        else:
            translations = np.asarray(translations, dtype=np.float32)

        batch_size = len(coord_list)
        if rotations.shape != (batch_size, 3, 3):
            raise ValueError(
                'rot_mat must have shape '
                f'({batch_size}, 3, 3), got {rotations.shape}'
            )
        if translations.shape != (batch_size, 3):
            raise ValueError(
                'translation_pc must have shape '
                f'({batch_size}, 3), got {translations.shape}'
            )

    for scene_idx, coord in enumerate(coord_list):
        coord = np.asarray(coord, dtype=np.float32)
        if rotations is not None:
            # Row-vector form of coord' = R @ coord + t.  This deliberately
            # happens before _transform so voxelization and encoder features
            # are built from the augmented reference frame.
            coord = (
                coord @ rotations[scene_idx].T + translations[scene_idx]
            ).astype(np.float32, copy=False)
        point = {
            'coord': coord.copy(),
            'color': np.zeros_like(coord),   # [N, 3] placeholder
            'normal': np.zeros_like(coord),  # [N, 3] placeholder
            'index_valid_keys': ['coord', 'color', 'normal'],
        }
        point = _transform(point)
        point_list.append(point)

    # Utonia's collate_fn: concatenates tensors, builds offset from coord
    pc_data = utonia_collate_fn(point_list)

    # Move all tensors to device
    for k, v in pc_data.items():
        if isinstance(v, torch.Tensor):
            pc_data[k] = v.to(device)

    return pc_data
