"""Replay the same draws and scale transitions in the native MLX pipeline."""

import mlx.core as mx
import numpy as np

from hart.mlx_inference import Pipeline, decode


def nchw(array):
    return np.array(array.transpose(0, 3, 1, 2))


def channels_last(array):
    return mx.array(array.transpose(0, 2, 3, 1))


class MLXReplay:
    def __init__(self, reference, strict):
        self.ref = reference
        self.strict = strict
        self.data = {}
        self.draw = 0

    def context(self):
        return mx.array(self.ref["ctx_states"]), mx.array(self.ref["ctx_pos"]).astype(
            mx.int32
        )

    def sampled_ids(self, stage, logits, top_k):
        self.data[f"logits_{stage}"] = np.array(logits)
        self.data[f"topk_{stage}"] = top_k
        ids = self.ref[f"idx_{stage}"]
        if ids.shape != logits.shape[:-1]:
            raise ValueError(f"Token grid at stage {stage} has the wrong shape")
        return mx.array(ids).astype(mx.int32)

    def gumbel(self, stage, temperature):
        self.data[f"tau_{stage}"] = temperature
        noise = self.ref[f"gumbel_{stage}"]
        if noise.shape != self.data[f"logits_{stage}"].shape:
            raise ValueError(f"Gumbel noise at stage {stage} has the wrong shape")
        return mx.array(noise)

    def transition(self, stage, latent, next_grid):
        self.data[f"fhat_{stage}"] = nchw(latent)
        self.data[f"next_{stage}"] = nchw(next_grid)
        if self.strict:

            # Measure our result above, then start the following scale from its recorded inputs.
            latent = channels_last(self.ref[f"fhat_{stage}"]).astype(latent.dtype)
            next_grid = channels_last(self.ref[f"next_{stage}"]).astype(next_grid.dtype)
        return latent, next_grid

    def diffusion_noise(self, shape):
        noise = self.ref[f"diff_noise_{self.draw}"]
        if noise.shape != (shape[0] * shape[1], shape[2]):
            raise ValueError(f"Diffusion draw {self.draw} has the wrong shape")
        self.draw += 1
        return mx.array(noise.reshape(shape))

    def observe_diffusion(self, condition, guidance, residual):

        # PyTorch draws noise even at step zero, where its coefficient is zero. MLX skips that draw.
        if self.draw != 8 or self.ref["diff_noise_8"].shape != (
            residual.shape[0] * residual.shape[1],
            residual.shape[2],
        ):
            raise ValueError(
                "Expected eight effective diffusion draws and one unused step-zero draw"
            )
        self.data["diff_cfg"] = guidance
        self.data["diff_z"] = np.array(condition.reshape(-1, condition.shape[-1]))
        self.data["diff_out"] = np.array(residual.reshape(-1, residual.shape[-1]))


class MLXRunner:
    def __init__(self, args):
        self.args = args
        mx.set_cache_limit(int(args.mlx_cache_limit_gb * 1_000_000_000))
        mx.clear_cache()
        mx.reset_peak_memory()
        self.pipeline = Pipeline(args)

    def run(self, prompt, seed, reference, strict):
        replay = MLXReplay(reference, strict)
        text = self.pipeline.text
        ids = text.tokenizer(
            [prompt],
            padding="max_length",
            truncation=True,
            max_length=300,
            return_tensors="np",
        ).input_ids
        states, positions = text([prompt], True)
        replay.data.update(
            ctx_tokens=ids,
            ctx_states=np.array(states),
            ctx_pos=np.array(positions),
            ctx_mask=ids != text.tokenizer.pad_token_id,
        )
        self.args.seed = seed
        latent = self.pipeline._generate_latent([prompt], self.args, replay=replay)
        replay.data["fhat_final"] = nchw(latent)
        replay.data["image"] = nchw(
            decode(self.pipeline.vae, latent.astype(mx.float16))
        )
        recorded = channels_last(reference["fhat_final"]).astype(mx.float16)
        replay.data["decoder_image"] = nchw(decode(self.pipeline.vae, recorded))
        return replay.data
