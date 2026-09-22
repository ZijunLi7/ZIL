"""Versioned, inference-only configuration; no optimizer or training recipe."""
DEFAULT_CONFIG = {
    'model': {
        'use_random_pc': False, 'post_encoder_z_shift': True,
        'max_pc_tokens': 2048, 'point_scale': 75.0, 'translation_scale': 10.0,
        'utonia_input_scale': 5.0, 'adaptive_grid_sampling': True,
        'adaptive_grid_max_iters': 8, 'adaptive_grid_upper_ratio': 2.0,
    },
    'point_encoder': {
        'in_channels': 9, 'order': ['z','z-trans','hilbert','hilbert-trans'],
        'stride': [2,2,2,2], 'enc_depths': [3,3,3,12,3],
        'enc_channels': [54,108,216,432,576], 'enc_num_head': [3,6,12,24,32],
        'enc_patch_size': [1024,1024,1024,1024,1024], 'mlp_ratio': 4,
        'qkv_bias': True, 'qk_scale': None, 'shuffle_orders': True, 'pre_norm': True,
        'enable_rpe': False, 'enable_flash': True, 'upcast_attention': False,
        'upcast_softmax': False, 'traceable': True, 'enc_mode': True,
        'rope_base': 10,
    },
    'preprocessing': {
        'img_W': 518, 'img_H': 280, 'patch_size': 14, 'grid_size': 0.01,
        'point_scale': 75.0, 'translation_scale': 10.0, 'utonia_input_scale': 5.0,
        'pc_truncate_radius_m': 75.0, 'intrinsic_normalize': True,
        'target_fov_x_deg': 45.5, 'crop_original_top_rows': 0,
        'intrinsic_normalize_pp_offset_thresh': 0.1,
    },
}
