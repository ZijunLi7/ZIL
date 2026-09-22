# Adapted from the Pi3-licensed source snapshot for the ZIL
# research candidate. See license/THIRD_PARTY_NOTICES.md#pi3-source-license.
"""
NetworkWrapper — unified inference interface for ZIL benchmark.

ZIL is the project's own model. This wrapper loads the ZIL model and runs
inference compatible with the benchmark framework. Since ZIL is the "home"
model, this wrapper directly uses the project's model infrastructure.

The ZIL model predicts cam2ref (camera → lidar/reference frame) poses in
VGGT-normalized coordinates. The wrapper scales translations back to physical
meters using translation_scale for direct comparison with GT cam2ref poses.
"""

import torch
import numpy as np

from .utils.pc_utils import prepare_pc_data


class NetworkWrapper:
    """Unified inference wrapper for ZIL benchmark evaluation."""

    def __init__(
        self,
        ckpt_path: str = '',
        device: str = 'cuda',
        use_random_pc: bool = False,
        post_encoder_z_shift: bool = True,
        max_pc_tokens: int = 2048,
        point_scale: float = 75.0,
        translation_scale: float = 10.0,
        utonia_input_scale: float = 5.0,
        pc_truncate_radius_m: float = 75.0,
        adaptive_grid_sampling: bool = True,
        adaptive_grid_max_iters: int = 8,
        adaptive_grid_upper_ratio: float = 2.0,
        use_bf16_autocast: bool = True,
    ):
        self.device = torch.device(device)
        self.use_bf16_autocast = bool(use_bf16_autocast) and self.device.type == 'cuda'

        from .checkpoint import load_model
        self.model, self.config = load_model(ckpt_path, self.device)
        actual = self.config['model']
        expected = dict(use_random_pc=use_random_pc, post_encoder_z_shift=post_encoder_z_shift,
            max_pc_tokens=max_pc_tokens, point_scale=point_scale, translation_scale=translation_scale,
            utonia_input_scale=utonia_input_scale, adaptive_grid_sampling=adaptive_grid_sampling,
            adaptive_grid_max_iters=adaptive_grid_max_iters, adaptive_grid_upper_ratio=adaptive_grid_upper_ratio)
        if expected != actual:
            raise ValueError(f'Runtime model configuration differs from checkpoint: {expected} != {actual}')

    @staticmethod
    def _pose_enc_to_c2r(pose_enc_query):
        """
        Decode VGGT pose encoding to 4×4 cam-to-ref matrices (numpy, float64).

        Args:
            pose_enc_query: (Nq, 7|9) numpy array — query cameras only.
                            - 7D: [T(3), quat(4)]
                            - 9D: [T(3), quat(4), FoV_h, FoV_w]
        Returns:
            c2rs: (Nq, 4, 4) numpy float64 cam-to-ref matrices.
        """
        from .models.vggt.utils.pose_enc import pose_encoding_to_extri_intri

        enc_t = torch.from_numpy(pose_enc_query).float()  # (Nq, D)
        if enc_t.ndim != 2:
            raise ValueError(f'Expected pose_enc_query with shape (Nq, D), got {tuple(enc_t.shape)}')

        # ZIL camera head may output 7D pose encoding (T + quat) without FoV.
        # VGGT helper expects 9D, so we pad two dummy FoV values when needed.
        if enc_t.shape[-1] == 7:
            fov_pad = torch.zeros(enc_t.shape[0], 2, dtype=enc_t.dtype, device=enc_t.device)
            enc_t = torch.cat([enc_t, fov_pad], dim=-1)
        elif enc_t.shape[-1] != 9:
            raise ValueError(f'Unsupported pose encoding dim: {enc_t.shape[-1]} (expected 7 or 9)')

        enc_t = enc_t.unsqueeze(0)  # (1, Nq, 9)
        extrinsics, _ = pose_encoding_to_extri_intri(enc_t, build_intrinsics=False)
        extrinsics = extrinsics[0].numpy().astype(np.float64)  # (Nq, 3, 4)
        R = extrinsics[:, :3, :3]   # (Nq, 3, 3)
        t = extrinsics[:, :3, 3:]   # (Nq, 3, 1)
        # invert w2c → c2w (= cam2ref)
        R_c2r = R.transpose(0, 2, 1)
        t_c2r = -np.einsum('nij,njk->nik', R_c2r, t)   # (Nq, 3, 1)
        Nq = R.shape[0]
        c2rs = np.eye(4, dtype=np.float64)[None].repeat(Nq, axis=0)
        c2rs[:, :3, :3] = R_c2r
        c2rs[:, :3, 3] = t_c2r[:, :, 0]
        return c2rs

    @torch.no_grad()
    def predict(self, data: dict) -> dict:
        """
        Run ZIL inference.

        Args:
            data: output of adapt_batch(), containing:
                - imgs:       [1, 1, 3, H, W] float32 [0, 1]
                - pc_coords:  list of [N, 3] float32 (lidar frame, Utonia-scaled)
                - translation_scale: float, physical t = normalized t * translation_scale
                - pose_right_rotation_compensation: optional 3x3 rotation
                  derived from K and an automatically selected image-center crop

        Returns:
            dict with pred_pose (4×4 np.ndarray) — cam2ref in physical meters
        """
        for key in ('point_scale', 'translation_scale', 'utonia_input_scale'):
            if float(data[key]) != self.config['model'][key]:
                raise ValueError(f'{key} differs from the checkpoint inference configuration')
        imgs = data['imgs'].to(self.device)  # [1, 1, 3, H, W]

        pc_data = prepare_pc_data(data['pc_coords'], self.device)

        # ZIL forward pass. Training/validation use Accelerate bf16 autocast;
        # mirror that here so benchmark inference follows the same numeric path.
        with torch.amp.autocast(
            device_type='cuda',
            dtype=torch.bfloat16,
            enabled=self.use_bf16_autocast,
        ):
            pred = self.model(imgs, pc_data=pc_data)

        # Post-encoder reference shift (if enabled in model config).
        # Model predicts cam->ref' where ref' = ref - shift. For benchmark
        # comparison against original cam->ref GT, we unshift prediction by
        # adding shift back to translation after scale recovery.
        pc_ref_shift_meter = None
        if 'pc_ref_shift_meter' in pred:
            shift_t = pred['pc_ref_shift_meter']
            if isinstance(shift_t, torch.Tensor) and shift_t.numel() >= 3:
                pc_ref_shift_meter = shift_t[0].detach().cpu().numpy().astype(np.float64)

        # Decode pose_enc → cam2ref (camera → reference) in normalized coords
        if 'pose_enc_list' in pred:
            pose_enc_last = pred['pose_enc_list'][-1]  # (1, Nq, 9)
            query_enc = pose_enc_last[0].detach().cpu().numpy()      # (Nq, 9)
            pred_c2rs = self._pose_enc_to_c2r(query_enc)  # (Nq, 4, 4)
            pred_pose = pred_c2rs[0]  # (4, 4) — first (only) query camera
        elif 'pose_enc' in pred:
            query_enc = pred['pose_enc'][0].detach().cpu().numpy()
            pred_c2rs = self._pose_enc_to_c2r(query_enc)
            pred_pose = pred_c2rs[0]
        else:
            raise RuntimeError('ZIL prediction has no pose_enc output')

        # Scale translation from normalized coords to physical meters
        # physical_translation = normalized_translation * translation_scale
        translation_scale = data['translation_scale']
        pred_pose[:3, 3] *= translation_scale

        # Convert cam->ref' back to original cam->ref for evaluation.
        if pc_ref_shift_meter is not None:
            pred_pose[:3, 3] += pc_ref_shift_meter

        # If the automatic crop uses the image center for an off-axis principal
        # point, the adapter treats the crop center ray as a virtual optical axis.
        # Convert the decoded T_ref_from_virtual back to T_ref_from_cam with the GT-free
        # right-rotation derived from K and the actual crop bbox.  This pure
        # rotation intentionally leaves the camera origin / translation intact.
        pose_right_rotation_compensation = data.get(
            'pose_right_rotation_compensation'
        )
        compensation_angle_deg = None
        if pose_right_rotation_compensation is not None:
            R_right = np.asarray(
                pose_right_rotation_compensation,
                dtype=np.float64,
            )
            if R_right.shape != (3, 3):
                raise ValueError(
                    'pose_right_rotation_compensation must have shape (3, 3), '
                    f'got {R_right.shape}'
                )
            if not np.allclose(R_right.T @ R_right, np.eye(3), atol=1e-6):
                raise ValueError('pose_right_rotation_compensation is not orthogonal')
            if not np.isclose(np.linalg.det(R_right), 1.0, atol=1e-6):
                raise ValueError('pose_right_rotation_compensation has det != 1')

            pred_pose[:3, :3] = pred_pose[:3, :3] @ R_right
            compensation_angle_deg = float(np.degrees(np.arccos(np.clip(
                (np.trace(R_right) - 1.0) / 2.0,
                -1.0,
                1.0,
            ))))

        out = {
            'pred_pose': pred_pose.astype(np.float64),
        }
        diag = {}
        if pc_ref_shift_meter is not None:
            diag.update({
                'pc_ref_shift_z_m': float(pc_ref_shift_meter[2]),
            })
        if compensation_angle_deg is not None:
            diag.update({
                'image_center_pose_compensation_deg': compensation_angle_deg,
            })
        if diag:
            out['diag'] = diag
        return out
