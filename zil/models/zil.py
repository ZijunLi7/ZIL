"""ZIL inference graph extracted from the source model; see license/THIRD_PARTY_NOTICES.md."""
import os
from functools import partial
import torch
from torch import nn
import spconv.pytorch as spconv
try:
    if os.environ.get('ZIL_DISABLE_FLASH_ATTN') == '1':
        raise ImportError
    import flash_attn
except ImportError:
    flash_attn = None
from .utonia.module import PointSequential
from .utonia.structure import Point as UtoniaPoint
from .utonia.model import PointTransformerV3
from .dinov2.models.vision_transformer import vit_large
from .dinov2.layers.mlp import Mlp
from .layers.block import BlockRope
from .layers.attention import FlashAttentionRope
from .layers.pos_embed import RoPE2D, PositionGetter
from .layers.camera_head import CameraHead
from ..utils.attention import sdpa_varlen_qkvpacked

class Point3DRoPEFlex(nn.Module):
    """3D Rotary Position Embedding for point clouds.

    Generalised version of Utonia's Point3DRoPE that works with *any* even
    head_dim (the original requires head_dim % 3 == 0).  Splits head_dim
    into three as-equal-as-possible even-sized chunks for x, y, z rotations.
    When all coords are zero the rotation is identity, so this can be safely
    applied to non-PC tokens that carry coord=(0,0,0).
    """

    def __init__(self, head_dim: int, base: float = 10.0):
        super().__init__()
        assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"
        self.head_dim = head_dim

        # Split into 3 even-sized chunks: [d0, d1, d2] with d0+d1+d2 = head_dim
        base_chunk = head_dim // 6 * 2          # largest even s.t. 3*base_chunk <= head_dim
        remainder = head_dim - 3 * base_chunk   # always 0, 2, or 4
        chunk_dims = [base_chunk, base_chunk, base_chunk]
        for i in range(remainder // 2):
            chunk_dims[i] += 2
        self.chunk_dims = chunk_dims  # e.g. [22, 22, 20] for head_dim=64

        for i, d in enumerate(chunk_dims):
            inv_freq = 1.0 / (base ** (torch.arange(0, d, 2).float() / d))
            self.register_buffer(f"inv_freq_{i}", inv_freq)

    @staticmethod
    def rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q, k, xyz):
        """Apply 3D RoPE.

        Args:
            q, k: [N, H, head_dim]  (flat packed format)
            xyz:  [N, 3]
        Returns:
            q_rot, k_rot: same shape as input
        """
        coords = [xyz[:, 0:1], xyz[:, 1:2], xyz[:, 2:3]]
        q_chunks = list(q.split(self.chunk_dims, dim=-1))
        k_chunks = list(k.split(self.chunk_dims, dim=-1))

        q_out, k_out = [], []
        for i in range(3):
            inv_freq = getattr(self, f"inv_freq_{i}")           # [d_i/2]
            freqs = coords[i] * inv_freq.unsqueeze(0)           # [N, d_i/2]
            emb = torch.cat([freqs, freqs], dim=-1)             # [N, d_i]
            cos = emb.cos().unsqueeze(1)                        # [N, 1, d_i]
            sin = emb.sin().unsqueeze(1)

            q_out.append(q_chunks[i] * cos + self.rotate_half(q_chunks[i]) * sin)
            k_out.append(k_chunks[i] * cos + self.rotate_half(k_chunks[i]) * sin)

        return torch.cat(q_out, dim=-1), torch.cat(k_out, dim=-1)

class ZIL(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = vit_large(img_size=518, patch_size=14, init_values=1.0,
            ffn_layer='mlp', block_chunks=0, num_register_tokens=4,
            interpolate_antialias=True, interpolate_offset=0.0)
        del self.encoder.mask_token
        self.patch_size = 14
        self.pos_type = 'rope100'
        self.rope = RoPE2D(freq=100.0)
        self.position_getter = PositionGetter()
        self.dec_embed_dim = 1024
        self.decoder = nn.ModuleList([BlockRope(dim=1024, num_heads=16,
            mlp_ratio=4, qkv_bias=True, proj_bias=True, ffn_bias=True, drop_path=0.,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), act_layer=nn.GELU,
            ffn_layer=Mlp, init_values=.01, qk_norm=True,
            attn_class=FlashAttentionRope, rope=self.rope) for _ in range(36)])
        self.patch_start_idx = 6
        self.camera_token = nn.Parameter(torch.zeros(1, 2, 1, 1024))
        self.register_token = nn.Parameter(torch.zeros(1, 2, 5, 1024))
        self.camera_head = CameraHead(dim_in=2048)
        self.register_buffer('image_mean', torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('image_std', torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.pc_encoder = PointTransformerV3(**config['point_encoder'])
        self.pc_proj = nn.Linear(576, 1024)
        self.pc_cpe = PointSequential(
            spconv.SubMConv3d(
                1024,
                1024,
                kernel_size=3,
                bias=True,
                indice_key='dec_cpe',
                algo=(
                    spconv.ConvAlgo.Native
                    if os.environ.get("ZIL_SPCONV_NATIVE") == "1"
                    else None
                ),
            ),
            nn.Linear(1024,1024), nn.LayerNorm(1024))
        self.pc_rope3d = Point3DRoPEFlex(head_dim=64, base=10.0)
        self._freeze_utonia = True
        for key, value in config['model'].items():
            setattr(self, key, value)
        self.eval().requires_grad_(False)


    def encode_point_cloud(
        self,
        pc_data,
        max_tokens_per_scene=None,
    ):
        """
        Encode point cloud using Utonia encoder and project to decoder dim.

        For scenes exceeding `max_pc_tokens`, random output subsampling is
        applied per-scene AFTER encoding + projection. This preserves the
        frozen Utonia encoder's pretrained input distribution while keeping
        total token count manageable for the decoder.

        Returns flat format:
            pc_feat:   [total_pts, dec_embed_dim]  — projected features
            pc_coord:  [total_pts, 3]              — 3D coordinates
            pc_offset: [B]                         — cumulative point counts
            pc_sparse: SparseConvTensor             — for SubMConv3d CPE
        """
        ctx = torch.no_grad() if self._freeze_utonia else torch.enable_grad()
        with ctx:
            point = self.pc_encoder(pc_data)

        feat = point.feat        # [total_pts, utonia_enc_dim]
        coord = point.coord      # [total_pts, 3]
        offset = point.offset    # [B]

        # Project to decoder dim
        pc_feat = self.pc_proj(feat)  # [total_pts, dec_embed_dim]

        # Sparse indices for CPE (batch_idx, z, y, x)
        sparse_indices = point.sparse_conv_feat.indices      # [total_pts, 4]
        sparse_shape = point.sparse_conv_feat.spatial_shape
        batch_size = point.sparse_conv_feat.batch_size

        # --- Output subsampling: cap per-scene tokens at max_pc_tokens ---
        if self.max_pc_tokens is not None:
            pc_feat, coord, offset, sparse_indices = self._subsample_pc_output(
                pc_feat, coord, offset, sparse_indices,
                max_tokens_per_scene=max_tokens_per_scene,
            )

        # Build SparseConvTensor for SubMConv3d CPE in decoder.
        pc_sparse = spconv.SparseConvTensor(
            features=pc_feat,
            indices=sparse_indices,
            spatial_shape=sparse_shape,
            batch_size=batch_size,
        )

        outputs = (pc_feat, coord, offset, pc_sparse)
        return outputs

    @staticmethod
    def _build_voxel_inverse(pts, grid_size, max_cells=5_000_000):
        """Build voxel inverse map with cell-count safety coarsening."""
        if not torch.is_tensor(grid_size):
            grid_size = pts.new_tensor(float(grid_size))
        grid_size = grid_size.clamp(min=1e-6)

        pts_min = pts.min(dim=0).values
        grid_idx = torch.floor((pts - pts_min) / grid_size).long()
        dims = grid_idx.max(dim=0).values + 1

        n_cells = int((dims[0] * dims[1] * dims[2]).item())
        if n_cells > max_cells:
            grid_size = grid_size * (n_cells / max_cells) ** (1.0 / 3.0)
            grid_idx = torch.floor((pts - pts_min) / grid_size).long()
            dims = grid_idx.max(dim=0).values + 1

        keys = (
            grid_idx[:, 0] * (dims[1] * dims[2])
            + grid_idx[:, 1] * dims[2]
            + grid_idx[:, 2]
        )
        _, inverse = keys.unique(return_inverse=True)
        n_voxels = int(inverse.max().item()) + 1
        return inverse, n_voxels, grid_size

    @staticmethod
    def _infer_grid_dim_exponent(extent):
        """Infer area-like (1/2) vs volume-like (1/3) scaling exponent."""
        ext_sorted = extent.sort(descending=True).values
        if float(ext_sorted[2]) < 0.25 * float(ext_sorted[1]):
            return 0.5
        return 1.0 / 3.0

    def _resolve_pc_token_targets(self, offset, max_tokens_per_scene=None):
        """Return the effective token budget for every scene in a batch."""
        max_tok = int(self.max_pc_tokens)
        batch_size = int(offset.shape[0])
        if max_tokens_per_scene is None:
            limits = [max_tok] * batch_size
        else:
            if len(max_tokens_per_scene) != batch_size:
                raise ValueError(
                    f'Expected {batch_size} per-scene token limits, '
                    f'got {len(max_tokens_per_scene)}'
                )
            limits = [
                max_tok if limit is None else min(max_tok, int(limit))
                for limit in max_tokens_per_scene
            ]
        if any(limit <= 0 for limit in limits):
            raise ValueError(f'Per-scene token limits must be positive, got {limits}')
        return torch.tensor(limits, device=offset.device, dtype=offset.dtype)

    def _random_subsample_pc_output(
        self,
        pc_feat,
        coord,
        offset,
        sparse_indices,
        max_tokens_per_scene=None,
    ):
        """Per-scene random subsampling to a fixed token budget."""
        max_tok = self.max_pc_tokens
        if max_tok is None:
            return pc_feat, coord, offset, sparse_indices

        B = offset.shape[0]
        counts = torch.diff(offset, prepend=offset.new_zeros(1))  # [B]
        target_tokens = self._resolve_pc_token_targets(offset, max_tokens_per_scene)

        new_feats = []
        new_coords = []
        new_sindices = []
        new_counts = []

        start = 0
        for i in range(B):
            n = int(counts[i].item())
            feats = pc_feat[start:start + n]
            pts = coord[start:start + n]
            sidx = sparse_indices[start:start + n]

            target_tok = int(target_tokens[i].item())
            if n <= 0:
                # Defensive fallback: keep one dummy token per empty scene.
                new_feats.append(pc_feat.new_zeros(1, pc_feat.shape[-1]))
                new_coords.append(coord.new_zeros(1, 3))
                new_sindices.append(sparse_indices.new_zeros(1, sparse_indices.shape[-1]))
                new_counts.append(1)
                start += n
                continue

            if n >= target_tok:
                if self.training:
                    pick = torch.randperm(n, device=pts.device)[:target_tok]
                    pick = pick.sort().values
                else:
                    step = n / target_tok
                    pick = (
                        torch.arange(target_tok, device=pts.device, dtype=torch.float32) * step
                    ).long().clamp(max=n - 1)
            else:
                # Keep all points, then repeat with replacement to reach target.
                base = torch.arange(n, device=pts.device)
                need = target_tok - n
                if self.training:
                    extra = torch.randint(0, n, (need,), device=pts.device)
                else:
                    extra = torch.arange(need, device=pts.device) % n
                pick = torch.cat([base, extra], dim=0)
                if self.training:
                    pick = pick[torch.randperm(target_tok, device=pts.device)]

            new_feats.append(feats[pick])
            new_coords.append(pts[pick])
            new_sindices.append(sidx[pick])
            new_counts.append(target_tok)

            start += n

        pc_feat = torch.cat(new_feats)
        coord = torch.cat(new_coords)
        sparse_indices = torch.cat(new_sindices)
        offset = torch.tensor(new_counts, device=pc_feat.device, dtype=offset.dtype).cumsum(0)
        return pc_feat, coord, offset, sparse_indices

    def _subsample_pc_output(
        self,
        pc_feat,
        coord,
        offset,
        sparse_indices,
        max_tokens_per_scene=None,
    ):
        """
        Grid-based per-scene voxel pooling of Utonia output tokens.

        Each coarse voxel cell produces one output token whose feature and
        coordinate are the mean of all points falling into that cell.  This
        gives a proper average-pooling aggregation instead of arbitrarily
        selecting a single representative, while still guaranteeing uniform
        spatial coverage (one token per occupied cell).

        sparse_indices (integer spconv coords) are kept as a single
        representative per voxel because averaging integer indices is
        ill-defined and they are only used for the (optional) SubMConv3d CPE.

        Args:
            pc_feat:        [total_pts, D]
            coord:          [total_pts, 3]
            offset:         [B]  — cumulative counts
            sparse_indices: [total_pts, 4]  — (batch_idx, z, y, x)

        Returns:
            Voxel-pooled (pc_feat, coord, offset, sparse_indices)
        """
        max_tok = self.max_pc_tokens
        if max_tok is None:
            return pc_feat, coord, offset, sparse_indices

        use_random_pc = bool(getattr(self, 'use_random_pc', False))
        if use_random_pc:
            return self._random_subsample_pc_output(
                pc_feat,
                coord,
                offset,
                sparse_indices,
                max_tokens_per_scene=max_tokens_per_scene,
            )

        adaptive_grid_sampling = bool(getattr(self, 'adaptive_grid_sampling', True))
        adaptive_grid_max_iters = max(1, int(getattr(self, 'adaptive_grid_max_iters', 8)))
        adaptive_grid_upper_ratio = max(1.0, float(getattr(self, 'adaptive_grid_upper_ratio', 2.0)))

        B = offset.shape[0]

        # Per-scene counts from cumulative offset
        counts = torch.diff(offset, prepend=offset.new_zeros(1))  # [B]
        target_tokens = self._resolve_pc_token_targets(offset, max_tokens_per_scene)

        # Fast path: every scene already within budget
        if (counts <= target_tokens).all():
            return pc_feat, coord, offset, sparse_indices

        new_feats    = []
        new_coords   = []
        new_sindices = []
        new_counts   = []
        start = 0
        for i in range(B):
            n     = counts[i].item()
            feats = pc_feat[start:start + n]        # [n, D]
            pts   = coord[start:start + n]          # [n, 3]
            sidx  = sparse_indices[start:start + n] # [n, 4]
            target_tok = int(target_tokens[i].item())

            if n <= target_tok:
                new_feats.append(feats)
                new_coords.append(pts)
                new_sindices.append(sidx)
                new_counts.append(n)
            else:
                # --- Adaptive voxel grid to keep token budget stable ---
                # Initial estimate from the two largest extents (quasi-2D LiDAR).
                extent = (pts.max(dim=0).values - pts.min(dim=0).values).clamp(min=1e-6)
                ext_sorted = extent.sort(descending=True).values
                grid_size = (ext_sorted[0] * ext_sorted[1] / target_tok).sqrt().clamp(min=1e-6)

                inverse = None
                n_voxels = 0
                if adaptive_grid_sampling:
                    adapt_exp = self._infer_grid_dim_exponent(extent)
                    for _ in range(adaptive_grid_max_iters):
                        inverse, n_voxels, grid_size = self._build_voxel_inverse(pts, grid_size)

                        # Too few voxels: make grid finer.
                        if n_voxels < target_tok:
                            ratio = max(float(n_voxels), 1.0) / float(target_tok)
                            grid_size = (grid_size * (ratio ** adapt_exp)).clamp(min=1e-6)
                            continue

                        # Excessively many voxels: coarsen for efficiency.
                        if n_voxels > target_tok * adaptive_grid_upper_ratio:
                            ratio = float(n_voxels) / float(target_tok * adaptive_grid_upper_ratio)
                            grid_size = (grid_size * (ratio ** adapt_exp)).clamp(min=1e-6)
                            continue

                        break

                if inverse is None:
                    inverse, n_voxels, grid_size = self._build_voxel_inverse(pts, grid_size)

                D = feats.shape[-1]

                # --- Mean aggregation of features per voxel ---
                voxel_cnt = feats.new_zeros(n_voxels)
                voxel_cnt.scatter_add_(0, inverse,
                                       torch.ones(n, device=feats.device,
                                                  dtype=feats.dtype))

                inv_D      = inverse.unsqueeze(1).expand(-1, D)
                voxel_feat = feats.new_zeros(n_voxels, D)
                voxel_feat.scatter_add_(0, inv_D, feats)
                voxel_feat.div_(voxel_cnt.unsqueeze(1).clamp(min=1))

                # --- Mean aggregation of coordinates per voxel ---
                inv_3       = inverse.unsqueeze(1).expand(-1, 3)
                voxel_coord = pts.new_zeros(n_voxels, 3)
                voxel_coord.scatter_add_(0, inv_3, pts)
                voxel_coord.div_(voxel_cnt.unsqueeze(1).clamp(min=1).to(pts.dtype))

                # --- Representative sparse_indices per voxel ---
                # Integer spconv indices cannot be meaningfully averaged;
                # pick one point per voxel (random during train, first otherwise).
                if self.training:
                    order = torch.randperm(n, device=pts.device)
                else:
                    order = torch.arange(n, device=pts.device)
                rep = torch.empty(n_voxels, dtype=torch.long, device=pts.device)
                rep.scatter_(0, inverse[order], order)
                voxel_sidx = sidx[rep]

                if n_voxels >= target_tok:
                    # Keep decoder token count stable at target_tok.
                    if self.training:
                        voxel_pick = (
                            torch.randperm(n_voxels, device=pts.device)[:target_tok]
                            .sort().values
                        )
                    else:
                        step = n_voxels / target_tok
                        voxel_pick = (
                            torch.arange(target_tok, device=pts.device, dtype=torch.float32) * step
                        ).long().clamp(max=n_voxels - 1)

                    new_feats.append(voxel_feat[voxel_pick])
                    new_coords.append(voxel_coord[voxel_pick])
                    new_sindices.append(voxel_sidx[voxel_pick])
                    new_counts.append(target_tok)
                elif n >= target_tok:
                    # Rare fallback: if voxelization under-fills target_tok,
                    # append raw points to keep a stable token budget.
                    extra = target_tok - n_voxels
                    if self.training:
                        extra_pick = torch.randperm(n, device=pts.device)[:extra]
                    else:
                        step = n / extra
                        extra_pick = (
                            torch.arange(extra, device=pts.device, dtype=torch.float32) * step
                        ).long().clamp(max=n - 1)

                    merged_feat = torch.cat([voxel_feat, feats[extra_pick]], dim=0)
                    merged_coord = torch.cat([voxel_coord, pts[extra_pick]], dim=0)
                    merged_sidx = torch.cat([voxel_sidx, sidx[extra_pick]], dim=0)

                    new_feats.append(merged_feat)
                    new_coords.append(merged_coord)
                    new_sindices.append(merged_sidx)
                    new_counts.append(target_tok)
                else:
                    new_feats.append(voxel_feat)
                    new_coords.append(voxel_coord)
                    new_sindices.append(voxel_sidx)
                    new_counts.append(n_voxels)

            start += n

        pc_feat        = torch.cat(new_feats)
        coord          = torch.cat(new_coords)
        sparse_indices = torch.cat(new_sindices)
        offset         = torch.tensor(new_counts, device=pc_feat.device,
                                      dtype=offset.dtype).cumsum(0)

        return pc_feat, coord, offset, sparse_indices

    def _zil_block_forward(self, blk, x_packed, pos_packed, cu_seqlens, max_seqlen,
                            pc_rope3d=None, coord_packed=None):
        """
        Run a single BlockRope on packed variable-length sequences.

        Manually decomposes the block into its sub-modules and uses
        flash_attn_varlen for the attention, so that each sequence in
        the batch can have a different length (different n_pts per scene).
        Reuses all learned weights from the original Pi3 decoder blocks.

        Image tokens receive 2D RoPE (via blk.attn.rope with pos_packed).
        Point-cloud tokens receive 3D RoPE (via pc_rope3d with coord_packed).
        Both RoPE are identity when positions/coords are zero, so applying
        them sequentially to all tokens is correct.

        Args:
            blk:            BlockRope module (from self.decoder)
            x_packed:       [total_tokens, D]    — flat packed tokens
            pos_packed:     [total_tokens, 2]    — 2D RoPE positions (0 for PC)
            cu_seqlens:     [num_seqs + 1]       — cumulative sequence lengths
            max_seqlen:     int
            pc_rope3d:      Point3DRoPEFlex instance (or None)
            coord_packed:   [total_tokens, 3]    — 3D coords (0 for image)
        Returns:
            x_packed:       [total_tokens, D]    — updated tokens
        """
        attn = blk.attn
        H = attn.num_heads
        total, D = x_packed.shape
        head_dim = D // H

        # ---- Self-attention with RoPE + QK-Norm ----
        x_normed = blk.norm1(x_packed)                          # [total, D]
        qkv = attn.qkv(x_normed)                               # [total, 3*D]
        qkv = qkv.reshape(total, 3, H, head_dim)

        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]             # [total, H, head_dim]

        # QK-Norm (Identity if qk_norm=False)
        q = attn.q_norm(q).to(v.dtype)
        k = attn.k_norm(k).to(v.dtype)

        # 2D RoPE: expects [B, H, N, head_dim], positions [B, N, 2]
        # Image tokens get real 2D positions; PC tokens have pos=0 → identity.
        q = attn.rope(q.unsqueeze(0).transpose(1, 2),
                       pos_packed.unsqueeze(0)).transpose(1, 2).squeeze(0)
        k = attn.rope(k.unsqueeze(0).transpose(1, 2),
                       pos_packed.unsqueeze(0)).transpose(1, 2).squeeze(0)

        # 3D RoPE: PC tokens get real 3D coords; image tokens have coord=0 → identity.
        if pc_rope3d is not None and coord_packed is not None:
            q, k = pc_rope3d(q, k, coord_packed)

        # Pack for flash_attn_varlen: [total, 3, H, head_dim]
        qkv_packed = torch.stack([q, k, v], dim=1)
        qkv_packed = qkv_packed.to(torch.bfloat16)
        if flash_attn is not None:
            out = flash_attn.flash_attn_varlen_qkvpacked_func(
                qkv_packed,
                cu_seqlens,
                max_seqlen,
                softmax_scale=attn.scale,
            )
        else:
            out = sdpa_varlen_qkvpacked(
                qkv_packed,
                cu_seqlens,
                softmax_scale=attn.scale,
            )
        out = out.to(x_packed.dtype)                            # [total, H, head_dim]
        out = out.reshape(total, D)

        # Projection + layer scale + residual
        out = attn.proj(out)
        out = attn.proj_drop(out)
        out = blk.ls1(out)
        x_packed = x_packed + blk.drop_path1(out)

        # ---- FFN ----
        ffn_out = blk.ls2(blk.mlp(blk.norm2(x_packed)))
        x_packed = x_packed + blk.drop_path2(ffn_out)

        return x_packed

    @staticmethod
    def _pack_global(hidden, pc_feat, pos, pc_starts, pc_counts, B, N, hw,
                     pc_coord=None):
        """
        Pack for global (inter-frame) attention.

        Each scene b → [N*hw img tokens, n_pts_b PC tokens].
        Pre-allocates output to avoid repeated torch.cat in the loop.
        Optionally packs 3D coords for Point3DRoPE (zeros for image tokens).
        """
        device, D = hidden.device, hidden.shape[-1]
        img_len = N * hw
        scene_lens = torch.tensor(pc_counts, device=device, dtype=torch.int32) + img_len
        total = int(scene_lens.sum())

        packed = torch.empty(total, D, device=device, dtype=hidden.dtype)
        pos_packed = torch.zeros(total, 2, device=device, dtype=pos.dtype)
        coord_packed = torch.zeros(total, 3, device=device,
                                   dtype=pc_coord.dtype) if pc_coord is not None else None

        cu_seqlens = torch.zeros(B + 1, device=device, dtype=torch.int32)
        torch.cumsum(scene_lens, dim=0, out=cu_seqlens[1:])

        hidden_g = hidden.reshape(B, img_len, D)
        pos_g = pos.reshape(B, img_len, 2)

        for b in range(B):
            sl = cu_seqlens[b].item()
            packed[sl:sl + img_len] = hidden_g[b]
            pos_packed[sl:sl + img_len] = pos_g[b]
            n_b = pc_counts[b]
            packed[sl + img_len:sl + img_len + n_b] = pc_feat[pc_starts[b]:pc_starts[b] + n_b]
            if coord_packed is not None:
                coord_packed[sl + img_len:sl + img_len + n_b] = \
                    pc_coord[pc_starts[b]:pc_starts[b] + n_b]

        return packed, pos_packed, cu_seqlens, int(scene_lens.max()), coord_packed

    @staticmethod
    def _unpack_global(packed, cu_seqlens, pc_starts, pc_counts, B, N, hw):
        """Unpack global: pre-allocate hidden, collect PC slices."""
        D = packed.shape[-1]
        img_len = N * hw
        hidden = torch.empty(B, img_len, D, device=packed.device, dtype=packed.dtype)
        pc_parts = []
        for b in range(B):
            sl = cu_seqlens[b].item()
            hidden[b] = packed[sl:sl + img_len]
            pc_parts.append(packed[sl + img_len:sl + img_len + pc_counts[b]])
        return hidden.reshape(B * N, hw, D), torch.cat(pc_parts, dim=0)

    def decode(
        self,
        hidden,
        N,
        H,
        W,
        pc_feat=None,
        pc_offset=None,
        pc_sparse=None,
        pc_coord=None,
    ):
        """Exact global fusion path; retain only the two final pose taps."""
        BN, hw_orig, _ = hidden.shape
        B = BN // N

        hidden = hidden.reshape(B * N, hw_orig, -1)

        # Prepend register tokens (same as vggt)
        lidar_token, camera_token = slice_expand_and_flatten(self.camera_token, B, N + 1)
        lidar_regist_token, camera_regist_token = slice_expand_and_flatten(self.register_token, B, N + 1)

        hidden = torch.cat([camera_token, camera_regist_token, hidden], dim=1)
        hw = hidden.shape[1]  # num_register_tokens + patch_h * patch_w

        # Image RoPE positions: [B*N, hw, 2]
        if self.pos_type.startswith('rope'):
            pos = self.position_getter(
                B * N, H // self.patch_size, W // self.patch_size, hidden.device
            )
        if self.patch_start_idx > 0:
            pos = pos + 1
            pos_special = torch.zeros(
                B * N, self.patch_start_idx, 2,
                device=hidden.device, dtype=pos.dtype
            )
            pos = torch.cat([pos_special, pos], dim=1)

        # Per-scene counts from cumulative offset (as tensors for efficiency)
        orig_counts = pc_offset.diff(prepend=pc_offset.new_zeros(1))  # [B]
        orig_starts = pc_offset - orig_counts                         # [B]

        # Insert lidar_token [B,1,D] + lidar_regist_token [B,5,D] before
        # each scene's PC tokens.  Pre-allocate to avoid repeated cat.
        n_special = self.patch_start_idx
        special = torch.cat([lidar_token, lidar_regist_token], dim=1)  # [B, n_special, D]
        new_counts = orig_counts + n_special
        total_new = int(new_counts.sum())
        D = pc_feat.shape[-1]

        new_pc_feat = pc_feat.new_empty(total_new, D)
        new_start = 0
        for b in range(B):
            nc = int(orig_counts[b])
            new_pc_feat[new_start:new_start + n_special] = special[b]
            new_pc_feat[new_start + n_special:new_start + n_special + nc] = \
                pc_feat[int(orig_starts[b]):int(orig_starts[b]) + nc]
            new_start += n_special + nc
        pc_feat = new_pc_feat

        pc_counts = new_counts.long().tolist()
        pc_starts = [0] + new_counts[:-1].cumsum(0).long().tolist() if B > 1 else [0]

        # Build Utonia Point for CPE (PointSequential operates on Point).
        # CPE only applies to real PC tokens (not lidar/register specials).
        # Precompute indices of real tokens inside the flat pc_feat.
        real_indices = []
        for b in range(B):
            r_start = pc_starts[b] + n_special
            r_end = pc_starts[b] + pc_counts[b]
            real_indices.extend(range(r_start, r_end))
        real_indices = torch.tensor(real_indices, dtype=torch.long,
                                    device=pc_feat.device)

        # Prepare 3D coords for RoPE (zeros for special / image tokens).
        # new_pc_coord has [total_new, 3] with zeros for special slots,
        # real coords for real tokens — used both by pack_global and RoPE.
        if pc_coord is not None:
            C = pc_coord.shape[-1]
            new_pc_coord = pc_coord.new_zeros(total_new, C)
            new_start = 0
            for b in range(B):
                nc = int(orig_counts[b])
                os_b = int(orig_starts[b])
                new_pc_coord[new_start + n_special:new_start + n_special + nc] = \
                    pc_coord[os_b:os_b + nc]
                new_start += n_special + nc
        else:
            new_pc_coord = None

        image_output = []
        lidar_output = []

        for i in range(len(self.decoder)):
            blk = self.decoder[i]

            # --- CPE: apply to real PC tokens only (per-layer, matching Utonia) ---
            if pc_sparse is not None and i==0:  # Only apply CPE in the first block for efficiency
                real_feat = pc_feat[real_indices]
                # spconv (SubMConv3d) does not support bfloat16; cast to float32
                cpe_input_dtype = real_feat.dtype
                if cpe_input_dtype == torch.bfloat16:
                    real_feat = real_feat.float()
                pc_sparse = pc_sparse.replace_feature(real_feat)
                pc_point = UtoniaPoint(dict(feat=real_feat,
                                            sparse_conv_feat=pc_sparse))
                shortcut = pc_point.feat
                pc_point = self.pc_cpe(pc_point)
                pc_point.feat = shortcut + pc_point.feat
                # Cast back to match pc_feat dtype
                cpe_feat = pc_point.feat.to(cpe_input_dtype)
                # Keep sparse_conv_feat in sync for next CPE application
                pc_sparse = pc_point.sparse_conv_feat.replace_feature(cpe_feat)
                # Write updated features back — index_copy avoids full clone
                pc_feat = pc_feat.index_copy(0, real_indices, cpe_feat)
            # --- Pack tokens for global attention ---
            packed, pos_packed, cu_seqlens, max_seqlen, coord_packed = \
                self._pack_global(
                    hidden, pc_feat, pos, pc_starts, pc_counts, B, N, hw,
                    pc_coord=new_pc_coord)

            # --- Block forward (flash_attn_varlen with dual RoPE) ---
            packed = self._zil_block_forward(
                blk, packed, pos_packed, cu_seqlens, max_seqlen,
                pc_rope3d=self.pc_rope3d, coord_packed=coord_packed)

            # --- Unpack ---
            hidden, pc_feat = self._unpack_global(
                packed, cu_seqlens, pc_starts, pc_counts, B, N, hw)

            if i + 1 in [len(self.decoder) - 1, len(self.decoder)]:
                image_output.append(hidden.reshape(B, N, hw, -1))
                lidar_output.append(pc_feat)

        image_output = torch.cat(image_output, dim=-1)
        lidar_output = torch.cat(lidar_output, dim=-1)
        pose_tokens = torch.empty(B, N, image_output.shape[-1],
                                  device=hidden.device, dtype=hidden.dtype)
        for b in range(B):
            lidar_token = lidar_output[pc_starts[b]]
            cam_token = image_output[b, :, 0, :]
            pose_tokens[b] = cam_token + lidar_token.unsqueeze(0)
        return pose_tokens


    @staticmethod
    def _apply_post_encoder_z_shift(pc_coord, pc_offset):
        """Shift encoded pc_coord by per-scene z-min (CenterShift-style z term).

        This applies only the z component used by Utonia's CenterShift(apply_z=True):
        z <- z - z_min(scene).  x/y are unchanged.

        Args:
            pc_coord:  [total_pts, 3] encoded-space coordinates
            pc_offset: [B] cumulative point counts

        Returns:
            shifted_pc_coord: [total_pts, 3]
            shift_pc:         [B, 3] (encoded-space), only z is non-zero
        """
        B = int(pc_offset.shape[0])
        shift_pc = pc_coord.new_zeros((B, 3))

        if B == 0 or pc_coord.numel() == 0:
            return pc_coord, shift_pc

        counts = pc_offset.diff(prepend=pc_offset.new_zeros(1)).to(torch.long)
        starts = (pc_offset - counts).to(torch.long)

        for b in range(B):
            n_b = int(counts[b].item())
            if n_b <= 0:
                continue
            s_b = int(starts[b].item())
            z_min = pc_coord[s_b:s_b + n_b, 2].amin().detach()
            shift_pc[b, 2] = z_min

        batch_idx = torch.arange(B, device=pc_coord.device).repeat_interleave(counts)
        shifted_pc_coord = pc_coord - shift_pc[batch_idx]
        return shifted_pc_coord, shift_pc

    @staticmethod
    def _augment_pc_coord(pc_coord, pc_offset, aug_params):
        """Finish per-scene augmentation on encoded point coordinates.

        Transform: new = s * R_z @ coord + t + noise

        When ``rigid_pre_encoder`` is true, rotation/translation have already
        been applied to the raw Utonia input.  Only scale and jitter are done
        here.  Scaling is centered on ``translation_pc`` so the complete
        transform remains ``s * R_z @ original + t`` rather than scaling the
        configured translation as well.

        Args:
            pc_coord:   [total_pts, 3] flat point coordinates (encoded space)
            pc_offset:  [B] cumulative point counts
            aug_params: dict with rot_mat [B,3,3], translation_pc [B,3],
                        scale [B], jitter_std_pc [B], jitter_clip_pc [B]
        Returns:
            augmented pc_coord [total_pts, 3]
        """
        B = pc_offset.shape[0]
        counts = pc_offset.diff(prepend=pc_offset.new_zeros(1))
        batch_idx = torch.arange(B, device=pc_coord.device).repeat_interleave(counts)

        R = aug_params['rot_mat']           # [B, 3, 3]
        t = aug_params['translation_pc']    # [B, 3]
        s = aug_params['scale']             # [B]

        if aug_params.get('rigid_pre_encoder', False):
            # pc_coord is already R @ original + t. Scale around t:
            #   s * (pc_coord - t) + t == s * R @ original + t
            scene_t = t[batch_idx]
            new_coord = (
                (pc_coord - scene_t) * s[batch_idx, None] + scene_t
            )
        else:
            # Backward-compatible path for callers that still provide an
            # unaugmented point cloud.
            rotated = torch.einsum('bij,bj->bi', R[batch_idx], pc_coord)
            new_coord = rotated * s[batch_idx, None] + t[batch_idx]

        # Jitter: Gaussian noise clipped to [-clip, clip]
        jitter_std = aug_params.get('jitter_std_pc', None)
        if jitter_std is not None:
            jitter_clip = aug_params['jitter_clip_pc']
            generator = aug_params.get('generator', None)
            noise = torch.randn(
                new_coord.shape,
                dtype=new_coord.dtype,
                device=new_coord.device,
                generator=generator,
            ) * jitter_std[batch_idx, None]
            noise.clamp_(min=-jitter_clip[batch_idx, None],
                         max=jitter_clip[batch_idx, None])
            new_coord = new_coord + noise

        return new_coord

    def forward(self, imgs, pc_data, aug_params=None, max_tokens_per_scene=None):
        # --- Image encoding (same as Pi3) ---
        imgs = (imgs - self.image_mean) / self.image_std
        B, N, _, H, W = imgs.shape

        imgs = imgs.reshape(B * N, _, H, W)
        hidden = self.encoder(imgs, is_training=True)
        if isinstance(hidden, dict):
            hidden = hidden["x_norm_patchtokens"]

        # --- Point cloud encoding (flat, no padding, no downsampling) ---
        pc_feat, pc_coord, pc_offset, pc_sparse = self.encode_point_cloud(
            pc_data,
            max_tokens_per_scene=max_tokens_per_scene,
        )

        # --- Finish augmentation (scale/jitter after encoding) ---
        if aug_params is not None:
            pc_coord = self._augment_pc_coord(pc_coord, pc_offset, aug_params)

        # --- Post-encoder z-shift (CenterShift z term) ---
        pc_ref_shift_pc = None
        if self.post_encoder_z_shift:
            pc_coord, pc_ref_shift_pc = self._apply_post_encoder_z_shift(pc_coord, pc_offset)

        # Dataset side provides lidar_pcd / utonia_input_scale, so dividing by
        # (point_scale / utonia_input_scale) maps decoder coords to lidar/point_scale.
        decoder_coord_divisor = self.point_scale / self.utonia_input_scale
        pc_coord = pc_coord / decoder_coord_divisor

        # --- Fusion decode (PC context injected into image hidden inside decode) ---
        pose_tokens = self.decode(
            hidden, N, H, W,
            pc_feat=pc_feat, pc_offset=pc_offset, pc_sparse=pc_sparse,
            pc_coord=pc_coord,
        )

        with torch.amp.autocast(device_type='cuda', enabled=False):
            poses = self.camera_head(pose_tokens)
        result = {'pose_enc': poses[-1], 'pose_enc_list': poses}
        if pc_ref_shift_pc is not None:
            result['pc_ref_shift_meter'] = pc_ref_shift_pc * self.utonia_input_scale
        return result


def slice_expand_and_flatten(token_tensor, B, S):
    """
    Processes specialized tokens with shape (1, 2, X, C) for multi-frame processing:
    1) Uses the first position (index=0) for the first frame only
    2) Uses the second position (index=1) for all remaining frames (S-1 frames)
    3) Expands both to match batch size B
    4) return (B*S-1, X, C), (B*S-1, X, C) for processing 

    Returns:
        torch.Tensor: Processed tokens with shape (B*S-1, X, C), (B*S-1, X, C)
    """

    # Slice out the "query" tokens => shape (1, 1, ...)
    query = token_tensor[:, 0:1, ...].expand(B, 1, *token_tensor.shape[2:])
    # Slice out the "other" tokens => shape (1, S-1, ...)
    others = token_tensor[:, 1:, ...].expand(B, S - 1, *token_tensor.shape[2:])

    # Finally flatten => shape (B*S-1, ...)
    query = query.view(B, *query.shape[2:])
    others = others.view(B * (S - 1), *others.shape[2:])
    return query, others
