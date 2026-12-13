"""MLX inference for the released HART 0.7B 1024px text-to-image checkpoint."""

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from transformers import AutoTokenizer

from hart.modules.diffusion import create_diffusion
from hart.utils import llm_system_prompt


# FastVAR (Guo et al., 2025; HART settings of csguoh/FastVAR): cache each block's attention and FFN outputs at the
# 36×36 grid, then prune the given fraction of tokens at the 48×48 and 64×64 grids.
FASTVAR_CACHE = 36
FASTVAR_RATIOS = {48: 0.5, 64: 0.75}

# Weight-only quantization of the transformer blocks' linear layers (MLX affine quantization, one scale and offset per
# group of 64 input channels). The text encoder, diffusion head, output head and pixel decoder stay in float16.
QUANT_GROUP = 64
QUANT_LAYERS = ("attn.qkv_proj", "attn.proj", "ffn.gate_proj", "ffn.up_proj", "ffn.down_proj")


def linear(weights, name, x):
    scales = weights.get(name + ".scales")
    if scales is None:
        result = x @ weights[name + ".weight"].T
    else:
        packed = weights[name + ".weight"]
        result = mx.quantized_matmul(
            x,
            packed,
            scales,
            weights[name + ".offsets"],
            transpose=True,
            group_size=QUANT_GROUP,
            bits=packed.shape[-1] * 32 // x.shape[-1],
        )
    bias = weights.get(name + ".bias")
    return result if bias is None else result + bias


def rms(weights, name, x):
    return mx.fast.rms_norm(x, weights[name + ".weight"], 1e-6)


def load_bin(path, prefixes):
    """Load only the inference weights, keeping their PyTorch checkpoint names."""
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    result = {}
    for name, tensor in state.items():
        if name.startswith(prefixes):
            if tensor.ndim == 4:

                # Move the input channels to the last axis, where MLX expects them.
                tensor = tensor.permute(0, 2, 3, 1)
            result[name] = mx.array(tensor.half().contiguous().numpy())
    return result


def time_embedding(weights, prefix, steps):

    # Encode each step with 128 frequencies. HART uses this for both grid indices and denoising steps, with separate learned weights.
    frequency = mx.exp(-math.log(10000) * mx.arange(128) / 128)
    phase = steps[..., None] * frequency
    emb = mx.concatenate([mx.cos(phase), mx.sin(phase)], axis=-1).astype(mx.float16)
    return linear(weights, prefix + ".2", nn.silu(linear(weights, prefix + ".0", emb)))


def feed_forward(weights, prefix, x, *, activation=nn.silu):
    gate = activation(linear(weights, prefix + ".gate_proj", x))
    return linear(
        weights, prefix + ".down_proj", gate * linear(weights, prefix + ".up_proj", x)
    )


@mx.compile
def qwen_silu(x):

    # Qwen on MPS rounds SiLU once at the end. Rounding the sigmoid to float16 first changes the padded hidden states.
    return nn.silu(x.astype(mx.float32)).astype(x.dtype)


def heads(x, count):
    """Split the channel axis and put heads before tokens for MLX attention."""
    return x.reshape(*x.shape[:2], count, -1).transpose(0, 2, 1, 3)


def merge_heads(x):
    return x.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)


def rotate(x, angles):
    left, right = mx.split(x, 2, axis=-1)
    rotated = mx.concatenate([-right, left], axis=-1)
    return x * mx.cos(angles).astype(x.dtype) + rotated * mx.sin(angles).astype(x.dtype)


class TextEncoder:
    """Return Qwen2 final hidden states and HART positions for the 300 prompt slots."""

    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.config = json.loads((path / "config.json").read_text())
        self.weights = {}

        # The checkpoint also contains vision weights. HART uses only the Qwen text backbone under the model prefix.
        for shard in sorted(path.glob("*.safetensors")):
            for key, value in mx.load(str(shard)).items():
                if key.startswith("model."):
                    self.weights[key.removeprefix("model.")] = value.astype(mx.float16)
        mx.eval(self.weights)

    def __call__(self, prompts, use_system):
        ids = self.tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=300,
            return_tensors="np",
        ).input_ids
        mask = ids != self.tokenizer.pad_token_id

        # Count user tokens before prepending the system prompt so HART sees the original prompt positions.
        positions = mx.array(mask.cumsum(axis=1) - 1)
        offset = 0
        if use_system:
            system = self.tokenizer(
                llm_system_prompt, truncation=True, max_length=300
            ).input_ids
            offset = len(system)
            ids = np.concatenate([np.tile(system, (len(prompts), 1)), ids], axis=1)
            mask = np.pad(mask, ((0, 0), (offset, 0)), constant_values=True)
        w, cfg = self.weights, self.config
        x = w["embed_tokens.weight"][mx.array(ids)].astype(mx.float32)
        nheads = cfg["num_attention_heads"]
        kvheads = cfg["num_key_value_heads"]
        width = x.shape[-1] // nheads
        length = ids.shape[1]

        # Keep every query because HART reads padded output slots. Keys after the last real token are invisible to every query.
        if mask.all():
            key_length = length
            attention_mask = "causal"
        else:

            # An entirely empty batch still needs one key for the attention call. Its mask stays false.
            key_columns = np.flatnonzero(mask.any(axis=0))
            key_length = int(key_columns[-1]) + 1 if key_columns.size else 1

            # Compare original token positions so a padded query can still attend to all earlier real tokens.
            causal = np.tri(length, key_length, dtype=bool)
            attention_mask = mx.array(causal & mask[:, None, :key_length])[:, None]

        # Before a prompt's first real token there is nothing to attend to. MPS returns zero for these queries.
        query_has_key = None
        if not mask[:, 0].all():
            query_has_key = mx.array(np.logical_or.accumulate(mask, axis=1))[
                :, None, :, None
            ]

        # Compute rotary angles in float32. Rounding them early changes attention even at padded query positions.
        freq = cfg["rope_theta"] ** (-mx.arange(0, width, 2, dtype=mx.float32) / width)
        phase = mx.arange(length, dtype=mx.float32)[:, None] * freq
        angles = mx.concatenate([phase, phase], axis=-1)
        cos = mx.cos(angles)
        sin = mx.sin(angles)

        def project(name, hidden, count, rotary):

            # Fuse the bias into the projection so it rounds only once, as on MPS.
            projected = mx.addmm(w[name + ".bias"], hidden, w[name + ".weight"].T)
            result = heads(projected, count)

            # Rotate queries and keys in float32, then return to float16 for attention. Values need no rotation.
            if rotary:
                first, second = mx.split(result.astype(mx.float32), 2, axis=-1)
                rotated = mx.concatenate([-second, first], axis=-1)
                count_tokens = hidden.shape[1]
                result = (
                    result * cos[:count_tokens] + rotated * sin[:count_tokens]
                ).astype(mx.float16)
            return result

        for i in range(cfg["num_hidden_layers"]):
            p = f"layers.{i}."
            h = rms(w, p + "input_layernorm", x).astype(mx.float16)
            q = project(p + "self_attn.q_proj", h, nheads, True)

            # Skip the key and value projections for trailing pads in every layer.
            key_input = h[:, :key_length]
            k = project(p + "self_attn.k_proj", key_input, kvheads, True)
            v = project(p + "self_attn.v_proj", key_input, kvheads, False)
            h = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=width**-0.5, mask=attention_mask
            )
            if query_has_key is not None:
                h = mx.where(query_has_key, h, 0)
            x = x + linear(w, p + "self_attn.o_proj", merge_heads(h))
            x = x + feed_forward(
                w,
                p + "mlp",
                rms(w, p + "post_attention_layernorm", x).astype(mx.float16),
                activation=qwen_silu,
            )

        # Keep the system prompt’s influence on the hidden states, then discard its slots before passing the user prompt to HART.
        return rms(w, "norm", x)[:, offset:], positions


def conv(weights, prefix, x):
    kernel = weights[prefix + ".weight"]
    return (
        mx.conv2d(x, kernel, padding=kernel.shape[1] // 2) + weights[prefix + ".bias"]
    )


GROUP_STATS = mx.fast.metal_kernel(
    name="group_stats",
    input_names=["x"],
    output_names=["out"],
    source="""
        uint index = thread_position_in_grid.x;
        uint row = index / 32;
        uint group = index % 32;
        uint width = x_shape[1];
        uint channels = x_shape[2];
        uint per_group = channels / 32;
        uint start = row * width * channels + group * per_group;
        float total = 0.0f;
        float squares = 0.0f;
        for (uint w = 0; w < width; ++w) {
            uint offset = start + w * channels;
            for (uint c = 0; c < per_group; ++c) {
                float value = float(x[offset + c]);
                total += value;
                squares += value * value;
            }
        }
        out[2 * index] = total;
        out[2 * index + 1] = squares;
    """,
)
GROUP_APPLY = mx.fast.metal_kernel(
    name="group_apply",
    input_names=["x", "gain", "offset"],
    output_names=["out"],
    source="""
        uint index = thread_position_in_grid.x;
        uint channel = index % gain_shape[0];
        float value = float(x[index]) * gain[channel] + offset[channel];
        out[index] = T(value);
    """,
)
GROUP_APPLY_SILU = mx.fast.metal_kernel(
    name="group_apply_silu",
    input_names=["x", "gain", "offset"],
    output_names=["out"],
    source="""
        uint index = thread_position_in_grid.x;
        uint channel = index % gain_shape[0];
        float value = float(x[index]) * gain[channel] + offset[channel];
        out[index] = T(value / (1.0f + metal::exp(-value)));
    """,
)


def group_norm(weights, prefix, x, silu=False):
    batch, height, width, channels = x.shape
    groups = 32
    if channels % groups != 0:
        raise ValueError("group_norm needs a channel count divisible by 32")
    per_group = channels // groups
    values_per_group = height * width * per_group
    weight = weights[prefix + ".weight"].astype(mx.float32)
    bias = weights[prefix + ".bias"].astype(mx.float32)
    if silu:
        apply_kernel = GROUP_APPLY_SILU
    else:
        apply_kernel = GROUP_APPLY
    outputs = []
    for index in range(batch):
        if batch == 1:
            image = x.reshape(height, width, channels)
        else:
            image = x[index]
        row_sums = GROUP_STATS(
            inputs=[image],
            template=[("T", x.dtype)],
            grid=(height * groups, 1, 1),
            threadgroup=(groups, 1, 1),
            output_shapes=[(height, groups, 2)],
            output_dtypes=[mx.float32],
        )[0]
        group_sums = row_sums.sum(axis=0)
        mean = group_sums[:, 0] / values_per_group
        mean_of_squares = group_sums[:, 1] / values_per_group
        variance = mx.maximum(mean_of_squares - mx.square(mean), 0)
        inverse_std = mx.rsqrt(variance + 1e-6)
        gain = mx.repeat(inverse_std, per_group) * weight
        offset = bias - mx.repeat(mean, per_group) * gain
        normalized = apply_kernel(
            inputs=[image, gain, offset],
            template=[("T", x.dtype)],
            grid=(image.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[image.shape],
            output_dtypes=[x.dtype],
        )[0]
        mx.eval(normalized)
        outputs.append(normalized)
    if batch == 1:
        return outputs[0].reshape(1, height, width, channels)
    return mx.stack(outputs)


def decode(weights, latent):
    """Decode a channels-last 64×64 latent to 1024×1024 RGB pixels in [0, 1]."""

    def block(x, p):
        normed = group_norm(weights, p + ".norm1", x, silu=True)
        h = conv(weights, p + ".conv1", normed)
        normed = group_norm(weights, p + ".norm2", h, silu=True)
        h = conv(weights, p + ".conv2", normed)
        if p + ".nin_shortcut.weight" in weights:
            x = conv(weights, p + ".nin_shortcut", x)
        return x + h

    def attention(x, p):
        qkv = conv(weights, p + ".qkv", group_norm(weights, p + ".norm", x))
        q, k, v = mx.split(qkv.reshape(x.shape[0], 1, -1, qkv.shape[-1]), 3, axis=-1)
        h = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
        return x + conv(weights, p + ".proj_out", h.reshape(x.shape))

    prefix = "vae.decoder."
    x = conv(weights, prefix + "conv_in", conv(weights, "vae.post_quant_conv", latent))
    x = block(x, prefix + "mid.block_1")
    x = block(attention(x, prefix + "mid.attn_1"), prefix + "mid.block_2")

    # The decoder starts at level 4 on a 64×64 grid. Four upsampling steps bring level 0 to 1024×1024.
    for level in reversed(range(5)):
        p = prefix + f"up.{level}."
        for i in range(3):
            x = block(x, p + f"block.{i}")
            if p + f"attn.{i}.norm.weight" in weights:
                x = attention(x, p + f"attn.{i}")
        if level:
            x = conv(
                weights,
                p + "upsample.conv",
                mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2),
            )
    x = conv(
        weights,
        prefix + "conv_out",
        group_norm(weights, prefix + "norm_out", x, silu=True),
    )
    return (mx.clip(x, -1, 1) + 1) * 0.5


def resize_matrix(src, dst, mode):

    # Resize an identity matrix to recover PyTorch’s interpolation weights, including at uneven grid sizes.
    eye = torch.eye(src).reshape(src, 1, src, 1)
    weights = torch.nn.functional.interpolate(eye, (dst, 1), mode=mode)
    return mx.array(weights.reshape(src, dst).T.contiguous().numpy())


def resize(x, matrix):

    # Put height and width last so matrix multiplication can resize each channel along both spatial axes.
    channels_first = x.transpose(0, 3, 1, 2)
    return (matrix @ channels_first.astype(mx.float32) @ matrix.T).transpose(0, 2, 3, 1)


def stage_rotary_angles(stage, size, pos):
    """Match HART's 1-D text positions and 2-D image coordinates."""
    if stage == 0:
        phase = pos[..., None] * 10000 ** (-mx.arange(0, 64, 2) / 64)
        return mx.concatenate([phase, phase], axis=-1)

    # Place every grid on the same 64×64 coordinate system so positions align across resolutions.
    coord = mx.arange(size) * (64 / size)
    grid = mx.stack(mx.meshgrid(coord, coord, indexing="ij"), axis=-1).reshape(-1, 2)

    # Start the image coordinates at the last text position and compute a separate rotation for each spatial axis.
    phase = (grid + pos[:, -1, None, None])[..., None] * 10000 ** (
        -mx.arange(0, 64, 4) / 64
    )
    return mx.concatenate([phase, phase], axis=-1).reshape(pos.shape[0], -1, 64)


class Pipeline:
    """Predict discrete grids from coarse to fine, then add the diffusion residual."""

    def __init__(self, args):
        path = Path(args.model_path)
        cfg = json.loads((path / "config.json").read_text())
        self.scales = cfg["patch_nums"]
        if cfg["depth"] != 24 or self.scales[-1] != 64 or args.max_token_length != 300:
            raise ValueError(
                "MLX supports the 1024px HART checkpoint with 300 context tokens"
            )
        self.text = TextEncoder(Path(args.text_model_path))
        self.weights = load_bin(
            path / ("ema_model.bin" if args.use_ema else "pytorch_model.bin"),
            (
                "blocks.",
                "lvl_embed.",
                "word_embed.",
                "context_",
                "head",
                "decoder_norm.",
                "diffloss.",
            ),
        )

        # The sibling tokenizer checkpoint holds the visual codebook and pixel decoder used during generation.
        self.vae = load_bin(
            path.parent / "tokenizer/pytorch_model.bin",
            ("vae.decoder.", "vae.quantize.", "vae.post_quant_conv."),
        )
        diffusion_steps = getattr(args, "diffusion_steps", 0)
        self.diffusion_steps = diffusion_steps
        if diffusion_steps == 0:
            sampling_steps = str(cfg["num_sampling_steps"])
        else:
            sampling_steps = str(diffusion_steps)
        self.schedule = create_diffusion(sampling_steps, noise_schedule="cosine")

        # Cache the resize weights used to accumulate each grid and prepare the next one.
        self.up = [resize_matrix(n, 64, "bicubic") for n in self.scales[:-1]]
        self.down = [resize_matrix(64, n, "area") for n in self.scales[1:]]
        self.levels = time_embedding(
            self.weights, "lvl_embed.mlp", mx.arange(len(self.scales))
        )

        # Optional speed-ups, off by default: FastVAR token pruning and 8- or 4-bit transformer weights.
        self.fastvar = getattr(args, "fastvar", False)
        self.quant_bits = getattr(args, "quant_bits", 0)
        if self.quant_bits:
            for i in range(cfg["depth"]):
                for layer in QUANT_LAYERS:
                    name = f"blocks.{i}.{layer}"
                    packed, scales, offsets = mx.quantize(
                        self.weights[name + ".weight"], QUANT_GROUP, self.quant_bits
                    )
                    self.weights[name + ".weight"] = packed
                    self.weights[name + ".scales"] = scales
                    self.weights[name + ".offsets"] = offsets
        if self.fastvar:
            self.fastvar_resize = {
                size: resize_matrix(FASTVAR_CACHE, size, "area") for size in FASTVAR_RATIOS
            }
        self.cfg_cutoff = getattr(args, "cfg_cutoff", 0)
        self.cfg_mode = getattr(args, "cfg_mode", "drop")
        if self.cfg_cutoff != 0 and self.cfg_cutoff not in self.scales[1:]:
            raise ValueError(
                "cfg_cutoff must be 0 or a grid size after the first: "
                + str(self.scales[1:])
            )
        if self.cfg_mode != "drop" and self.cfg_mode != "delta":
            raise ValueError("cfg_mode must be drop or delta")
        self.delta_resize = {}
        if self.cfg_cutoff != 0 and self.cfg_mode == "delta":
            cutoff_stage = self.scales.index(self.cfg_cutoff)
            source = self.scales[cutoff_stage - 1]
            for size in self.scales:
                if size >= self.cfg_cutoff:
                    self.delta_resize[size] = resize_matrix(source, size, "bicubic")
        mx.eval(
            self.weights,
            self.vae,
            self.up,
            self.down,
            self.levels,
            self.delta_resize,
        )

    def diffuse(self, condition, guidance, replay=None, single=False):
        """Sample a 32-channel correction for each token in the final grid."""
        weights, schedule = self.weights, self.schedule
        prefix = "diffloss.net."
        cond = linear(weights, prefix + "cond_embed", condition)
        normal = mx.random.normal if replay is None else replay.diffusion_noise
        if single or guidance == 1:
            x = normal((*condition.shape[:-1], 32))
        else:

            # Give both halves of the guidance batch the same initial noise so their predictions reflect the conditioning.
            noise = normal((condition.shape[0] // 2, condition.shape[1], 32))
            x = mx.concatenate([noise, noise], axis=0)
        for step in reversed(range(schedule.num_timesteps)):
            if single or guidance == 1:
                inputs = x
            else:
                first, _ = mx.split(x, 2, axis=0)
                inputs = mx.concatenate([first, first], axis=0)
            h = linear(
                weights,
                prefix + "input_proj",
                mx.clip(inputs, -1e3, 1e3).astype(mx.float16),
            )

            # The eight sampling steps map back to the training timesteps that the denoiser learned to recognize.
            modulation = nn.silu(
                cond
                + time_embedding(
                    weights,
                    prefix + "time_embed.mlp",
                    mx.array(schedule.timestep_map[step]),
                )
            )
            for i in range(6):
                layer_prefix = prefix + f"res_blocks.{i}."
                shift, scale, gate = mx.split(
                    linear(weights, layer_prefix + "adaLN_modulation.1", modulation),
                    3,
                    axis=-1,
                )
                norm = mx.fast.layer_norm(
                    h,
                    weights[layer_prefix + "in_ln.weight"],
                    weights[layer_prefix + "in_ln.bias"],
                    1e-6,
                )
                inner = linear(
                    weights, layer_prefix + "mlp.0", norm * (1 + scale) + shift
                )
                h = h + gate * linear(weights, layer_prefix + "mlp.2", nn.silu(inner))
            layer_prefix = prefix + "final_layer."
            shift, scale = mx.split(
                linear(weights, layer_prefix + "adaLN_modulation.1", modulation),
                2,
                axis=-1,
            )
            out = linear(
                weights,
                layer_prefix + "linear",
                mx.fast.layer_norm(h, None, None, 1e-6) * (1 + scale) + shift,
            )

            # Each grid position predicts 32 noise values and 32 values that control uncertainty in the next update.
            predicted_noise, variance = mx.split(out.astype(mx.float32), 2, axis=-1)
            if not single and guidance != 1:
                conditional, unconditional = mx.split(predicted_noise, 2, axis=0)
                guided = conditional * (1 + guidance) - guidance * unconditional
                predicted_noise = mx.concatenate([guided, guided], axis=0)

            # Recover the clean residual estimate from the current noisy sample and the predicted noise.
            clean = mx.clip(
                schedule.sqrt_recip_alphas_cumprod[step].item() * x
                - schedule.sqrt_recipm1_alphas_cumprod[step].item() * predicted_noise,
                -1,
                1,
            )
            x = (
                schedule.posterior_mean_coef1[step].item() * clean
                + schedule.posterior_mean_coef2[step].item() * x
            )

            # Add noise according to the learned variance at intermediate steps. Step zero yields the final residual.
            if step:
                variance_fraction = (variance + 1) / 2
                log_variance = (
                    variance_fraction * math.log(schedule.betas[step])
                    + (1 - variance_fraction)
                    * schedule.posterior_log_variance_clipped[step].item()
                )
                if single:
                    both_branches_shape = (2 * x.shape[0], x.shape[1], x.shape[2])
                    noise_for_both_branches = normal(both_branches_shape)
                    step_noise = noise_for_both_branches[: x.shape[0]]
                else:
                    step_noise = normal(x.shape)
                x = x + mx.exp(0.5 * log_variance) * step_noise

        # Keep the conditioned half and convert its residual to the visual codebook’s scale, as in DiffLoss.sample.
        residual = x * 0.6
        if replay is not None:
            replay.observe_diffusion(condition, guidance, residual)
        if single:
            return residual
        conditional_residual, _ = mx.split(residual, 2, axis=0)
        return conditional_residual

    def generate(self, prompts, args):

        # Finish the latent before decoding so the transformer’s attention cache can be freed before allocating full-size images.
        latent = self._generate_latent(prompts, args)
        mx.eval(latent)
        pixels = decode(self.vae, latent.astype(mx.float16))

        # Finish the queued GPU work before returning so callers timing generation include the decoder.
        mx.eval(pixels)
        return pixels

    def _attention(self, i, x, angles, kv_cache, stage):
        p = f"blocks.{i}."
        weights = self.weights
        h = rms(weights, p + "ln_wo_grad", x)
        q, k, v = mx.split(linear(weights, p + "attn.qkv_proj", h), 3, axis=-1)
        q = rotate(heads(q + weights[p + "attn.q_bias"], 24), angles[:, None])
        k = rotate(heads(k, 24), angles[:, None])
        v = heads(v + weights[p + "attn.v_bias"], 24)

        # Keep earlier grids’ keys and values so the current grid can attend to them without recomputing them.
        if stage:
            prev_k, prev_v = kv_cache[i]
            k = mx.concatenate([prev_k, k], axis=2)
            v = mx.concatenate([prev_v, v], axis=2)
        kv_cache[i] = k, v

        # HART uses a quarter of the usual attention scale per 64-channel head (sqrt(64) = 8).
        h = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.25 / 8)
        return linear(weights, p + "attn.proj", merge_heads(h))

    def _feed_forward(self, i, x):
        p = f"blocks.{i}."
        return feed_forward(self.weights, p + "ffn", rms(self.weights, p + "ln_wo_grad", x))

    def _block(self, i, x, angles, kv_cache, stage):
        attended = self._attention(i, x, angles, kv_cache, stage)
        x = x + attended
        transformed = self._feed_forward(i, x)
        return x + transformed, attended, transformed

    def _fastvar_block(self, i, x, angles, kv_cache, cached, size, ratio):
        """Run one block on the tokens that deviate most from the grid mean, as in FastVAR.

        Pruned tokens take their attention and FFN outputs from the 36×36 cache, area-resized to this grid. Only the
        kept tokens' keys and values join the cache, and the FFN re-selects its tokens after the attention update.
        """
        keep = x.shape[1] - int(x.shape[1] * ratio)

        def select(t):

            # Score in float32. A float16 mean over thousands of tokens overflows, which would make every score infinite.
            t = t.astype(mx.float32)
            score = mx.sum(mx.square(t - t.mean(axis=1, keepdims=True)), axis=-1)
            return mx.argsort(-score, axis=1)[:, :keep, None]

        def restore(part, cache, chosen):
            full = resize(cache, self.fastvar_resize[size]).astype(part.dtype)
            full = full.reshape(x.shape[0], -1, full.shape[-1])
            return mx.put_along_axis(full, chosen, part, axis=1)

        chosen = select(x)
        attended = self._attention(
            i,
            mx.take_along_axis(x, chosen, axis=1),
            mx.take_along_axis(angles, chosen, axis=1),
            kv_cache,
            stage=True,
        )
        x = x + restore(attended, cached[0], chosen)
        chosen = select(x)
        transformed = self._feed_forward(i, mx.take_along_axis(x, chosen, axis=1))
        return x + restore(transformed, cached[1], chosen)

    def _generate_latent(self, prompts, args, replay=None):
        if replay is not None:
            if self.cfg_cutoff != 0 or self.diffusion_steps != 0:
                raise ValueError(
                    "Teacher-forced replay needs cfg_cutoff 0 and diffusion_steps 0."
                )
        mx.random.seed(args.seed)
        if replay is None:
            context, text_positions = self.text(prompts, args.use_llm_system_prompt)
        else:
            context, text_positions = replay.context()
        weights, decoder_weights = self.weights, self.vae
        batch = len(prompts)

        # Put the real prompts first and empty contexts second so one forward pass produces both guidance predictions.
        text_positions = mx.concatenate(
            [text_positions, mx.zeros_like(text_positions)], axis=0
        )
        context = mx.concatenate([context, mx.zeros_like(context)], axis=0)
        cond = linear(
            weights,
            "context_embed",
            rms(weights, "context_norm", context).astype(mx.float16),
        )
        scale, shift = mx.split(
            linear(
                weights, "head_nm.ada_lin.1", nn.silu(cond.max(axis=1, keepdims=True))
            ),
            2,
            axis=-1,
        )
        codebook = decoder_weights["vae.quantize.embedding.weight"]

        # Accumulate every stage on this full-resolution latent. Only the grid passed through the transformer changes size.
        latent = mx.zeros((batch, 64, 64, 32))
        kv_cache = {}
        x = cond
        last_stage = len(self.scales) - 1
        fastvar_cache = None
        delta = None
        for stage, size in enumerate(self.scales):
            x = x + self.levels[stage]
            if self.cfg_cutoff != 0 and size == self.cfg_cutoff:
                x = x[:batch]
                text_positions = text_positions[:batch]
                scale = scale[:batch]
                shift = shift[:batch]
                for block_index in kv_cache:
                    keys, values = kv_cache[block_index]
                    kv_cache[block_index] = (keys[:batch], values[:batch])
                if fastvar_cache is not None:
                    conditional_cache = []
                    for pair in fastvar_cache:
                        first_output, second_output = pair
                        conditional_cache.append(
                            (first_output[:batch], second_output[:batch])
                        )
                    fastvar_cache = conditional_cache
            single = self.cfg_cutoff != 0 and size >= self.cfg_cutoff
            angles = stage_rotary_angles(stage, size, text_positions)
            pruned = self.fastvar and size in FASTVAR_RATIOS
            outputs = []
            for i in range(24):
                if pruned:
                    x = self._fastvar_block(
                        i, x, angles, kv_cache, fastvar_cache[i], size, FASTVAR_RATIOS[size]
                    )
                    continue
                x, attended, transformed = self._block(i, x, angles, kv_cache, stage)
                if self.fastvar and size == FASTVAR_CACHE:
                    outputs.append(
                        tuple(
                            out.reshape(out.shape[0], size, size, out.shape[-1])
                            for out in (attended, transformed)
                        )
                    )
            if outputs:
                fastvar_cache = outputs

            # The PyTorch final-grid step reuses the preceding grid’s guidance strength. Clamp the ratio to match it.
            ratio = min(stage, last_stage - 1) / last_stage
            guidance = args.cfg * ratio

            # Use the last text slot for the first visual code. Later stages predict one code at every grid position.
            h = x[:, -1:] if stage == 0 else x
            logits = linear(
                weights,
                "head",
                rms(weights, "head_nm.ln_wo_grad", h) * (1 + scale) + shift,
            )
            if single:
                logits = logits.astype(mx.float32)
                if delta is not None:
                    resized_delta = resize(delta, self.delta_resize[size])
                    resized_delta = resized_delta.reshape(batch, -1, delta.shape[-1])
                    logits = logits + guidance * resized_delta
            else:
                pos_logits, neg_logits = mx.split(logits.astype(mx.float32), 2, axis=0)
                logits = (1 + guidance) * pos_logits - guidance * neg_logits
                next_is_cutoff = (
                    stage < last_stage and self.scales[stage + 1] == self.cfg_cutoff
                )
                if self.cfg_mode == "delta" and next_is_cutoff:
                    delta = (pos_logits - neg_logits).reshape(batch, size, size, -1)
            top_k = 600 if stage < 7 else 300
            if replay is not None:
                ids = replay.sampled_ids(stage, logits, top_k)
            threshold = mx.min(mx.topk(logits, top_k), axis=-1, keepdims=True)
            logits = mx.where(logits >= threshold, logits, -float("inf"))
            if replay is None:
                ids = mx.random.categorical(logits)
            discrete = codebook[ids]
            embedding = discrete
            if args.more_smooth:
                temp = max(0.27 * (1 - ratio * 0.95), 0.005)
                noise = mx.random.gumbel(logits.shape) if replay is None else replay.gumbel(stage, temp)
                noisy = logits * (1 + ratio) + noise
                embedding = (
                    mx.softmax(noisy / temp, axis=-1).astype(codebook.dtype) @ codebook
                )
            if stage == last_stage:

                # Condition diffusion on the sampled code even when smoothing blends several codes for reconstruction.
                word = linear(weights, "word_embed", discrete)
                if not single:
                    word = mx.concatenate([word, word], axis=0)
                condition = rms(weights, "decoder_norm", x + word)
                latent = latent + (
                    embedding + self.diffuse(condition, guidance, replay, single)
                ).reshape(batch, 64, 64, 32)
                break
            upsampled = resize(
                embedding.reshape(batch, size, size, 32), self.up[stage]
            ).astype(mx.float16)

            # Choose the closest of the four trained scale positions to select the residual convolution for this grid.
            ticks = np.linspace(1 / 12, 1 - 1 / 12, 4)
            index = int(np.argmin(abs(ticks - ratio)))
            latent = latent + 0.5 * (
                upsampled
                + conv(
                    decoder_weights,
                    f"vae.quantize.quant_resi.qresi_ls.{index}",
                    upsampled,
                )
            )

            # Feed the next stage a resized view of the accumulated latent, including the contributions from all earlier grids.
            next_grid = resize(latent, self.down[stage])
            if replay is not None:
                latent, next_grid = replay.transition(stage, latent, next_grid)
            next_grid = next_grid.reshape(batch, -1, 32)
            word = linear(weights, "word_embed", next_grid.astype(mx.float16))
            if single:
                x = word
            else:
                x = mx.concatenate([word, word], axis=0)
            mx.eval(x, latent, list(kv_cache.values()))
        return latent
