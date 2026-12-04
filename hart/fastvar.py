"""FastVAR cached token pruning for HART's PyTorch inference path.

This follows the published HART policy from https://github.com/csguoh/FastVAR:
cache each transformer block's outputs at 36x36, then drop 50% of the 48x48
tokens and 75% of the 64x64 tokens. Pruned outputs are restored from the
resized cache.
"""

import torch
import torch.nn.functional as F

DROP_RATIOS = {48: 0.50, 64: 0.75}
CACHE_SIZE = 36
_AREA_MATRICES = {}


def _area_resize(x, size):

    # PyTorch MPS cannot area-resize HART's uneven grids, so express the same separable resize as two matrix products.
    if x.device.type != "mps":
        return F.interpolate(x, size=(size, size), mode="area")
    source = x.shape[-1]
    key = (source, size, x.dtype, x.device)
    if key not in _AREA_MATRICES:
        identity = torch.eye(source, dtype=torch.float64).reshape(source, 1, source, 1)
        matrix = F.interpolate(identity, size=(size, 1), mode="area")
        _AREA_MATRICES[key] = matrix.reshape(source, size).T.to(
            dtype=x.dtype, device=x.device
        )
    matrix = _AREA_MATRICES[key]
    with torch.autocast("mps", enabled=False):
        return matrix @ x @ matrix.T


def _select_tokens(x, keep):

    # FastVAR keeps positions whose hidden states differ most from the current scale's mean representation.
    mean = x.mean(dim=1, keepdim=True)
    score = ((x - mean) ** 2).sum(dim=-1)
    return torch.argsort(score, dim=1, descending=True)[:, :keep]


def _take_tokens(x, indices):
    return torch.gather(x, 1, indices[..., None].expand(-1, -1, x.shape[-1]))


def _restore_tokens(part, cache, indices, size):

    # Start with the resized 36x36 approximation, then overwrite every position that this stage evaluated exactly.
    batch, _, _, channels = cache.shape
    full = _area_resize(cache.permute(0, 3, 1, 2), size)
    full = full.permute(0, 2, 3, 1).reshape(batch, size * size, channels)
    full = full.clone().to(part.dtype)
    full.scatter_(1, indices[..., None].expand(-1, -1, channels), part)
    return full


def _pruned_attention(
    attention,
    x,
    indices,
    stage,
    context_position_ids,
    maskgit_mask,
):
    import hart.modules.networks.basic_hart as basic_hart

    # Gather the selected tokens' true spatial coordinates so RoPE still describes their original grid positions.
    batch, length, channels = x.shape
    positions = basic_hart.get_position_ids(
        batch,
        attention.patch_nums[1:],
        x.device,
        si=stage - 1,
        m_maskgit=maskgit_mask,
    )
    positions = positions + context_position_ids[:, -1, None, None]
    positions = torch.gather(positions, 1, indices[..., None].expand(-1, -1, 2))
    bias = torch.cat((attention.q_bias, attention.zero_k_bias, attention.v_bias))
    qkv = F.linear(x, attention.qkv_proj.weight, bias=bias)
    qkv = qkv.view(batch, length, 3, attention.num_heads, attention.head_dim)
    query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
    cosine, sine = attention.rotary_emb(value, positions)
    query, key = basic_hart.apply_rotary_pos_emb(
        query, key, cosine, sine, unsqueeze_dim=1
    )

    # Only selected current-scale keys and values enter the cache; earlier scales remain available in full.
    key = attention.cached_k = torch.cat((attention.cached_k, key), dim=2)
    value = attention.cached_v = torch.cat((attention.cached_v, value), dim=2)
    output = F.scaled_dot_product_attention(query, key, value, scale=attention.scale)
    output = output.transpose(1, 2).reshape(batch, length, channels)
    return attention.proj(output)


def _fastvar_forward(
    self,
    x,
    cond_BD,
    attn_bias,
    si=-1,
    context_position_ids=None,
    context_mask=None,
    m_maskgit=None,
):
    size = self.attn.patch_nums[si] if si > 0 else None
    cached = getattr(self, "_fastvar_cache", None)
    if size in DROP_RATIOS and cached is not None:

        # Attention and feed-forward salience are evaluated separately because the attention update changes the ranking.
        keep = x.shape[1] - int(x.shape[1] * DROP_RATIOS[size])
        attention_cache, ffn_cache = cached
        indices = _select_tokens(x, keep)
        attention = _pruned_attention(
            self.attn,
            self.ln_wo_grad(_take_tokens(x, indices)),
            indices,
            si,
            context_position_ids,
            m_maskgit,
        )
        x = x + _restore_tokens(attention, attention_cache, indices, size)
        indices = _select_tokens(x, keep)
        ffn = self.ffn(self.ln_wo_grad(_take_tokens(x, indices)))
        return x + _restore_tokens(ffn, ffn_cache, indices, size)

    if size == CACHE_SIZE:

        # The complete 36x36 block outputs become the approximation used by both later fine-grid stages.
        attention = self.attn(
            self.ln_wo_grad(x),
            attn_bias=attn_bias,
            context_position_ids=context_position_ids,
            context_mask=context_mask,
            si=si,
            m_maskgit=m_maskgit,
        )
        x = x + attention
        ffn = self.ffn(self.ln_wo_grad(x))
        batch, _, channels = x.shape
        self._fastvar_cache = (
            attention.reshape(batch, size, size, channels),
            ffn.reshape(batch, size, size, channels),
        )
        return x + ffn

    if si == 0:
        self._fastvar_cache = None
    return self._fastvar_original_forward(
        x,
        cond_BD,
        attn_bias,
        si=si,
        context_position_ids=context_position_ids,
        context_mask=context_mask,
        m_maskgit=m_maskgit,
    )


def install_fastvar(model):
    """Install FastVAR on one HART model and return that model."""
    for block in model.blocks:
        if hasattr(block, "_fastvar_original_forward"):
            continue
        if not block.disable_aln or block.shared_aln or block.use_cross_attn:
            raise ValueError("FastVAR requires HART's text-conditioned blocks")

        # Bind a per-instance method so the optimization is opt-in and leaves the model class untouched.
        block._fastvar_original_forward = block.forward
        block.forward = _fastvar_forward.__get__(block)
    return model
