"""Record or replay Nicolas Pigadas' HART trace format on PyTorch CPU or MPS."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import hart.modules.models.transformer.hart_transformer_t2i as transformer
import hart.utils.tools as device_tools
from eval.teacher_forcing_cpu import cpu_replay
from hart.utils import encode_prompts, llm_system_prompt, load_text_model


def cpu_array(tensor):
    # Upstream modifies logits and latents in place immediately after the hooks return.
    return tensor.detach().cpu().numpy().copy()


class TorchRunner:
    def __init__(self, args):
        self.device = args.backend

        # HART constructs the VAE and its sampling generator on the device returned by get_device().
        with self.replay_device():
            self.model = AutoModel.from_pretrained(args.model_path)
        self.model.load_state_dict(
            torch.load(
                args.model_path / "ema_model.bin", map_location="cpu", weights_only=True
            )
        )
        self.model.to(self.device).eval()
        if args.fastvar:
            from hart.fastvar import install_fastvar

            install_fastvar(self.model)
        self.text = load_text_model(args.text_model_path, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(args.text_model_path)

    @contextmanager
    def replay_device(self, *, inference=False):
        with ExitStack() as stack:
            if self.device == "cpu":
                stack.enter_context(cpu_replay())
            else:
                stack.enter_context(patch.object(device_tools, "__device", self.device))
                if inference:
                    stack.enter_context(
                        torch.autocast(self.device, dtype=torch.float16)
                    )
            yield

    def run(self, prompt, seed, reference=None, strict=False):
        data = {}
        stage = 0
        quant = self.model.vae_quant_proxy[0]
        vae = self.model.vae_proxy[0]
        diffusion = self.model.diffloss
        sample = transformer.sample_with_top_k_top_p_
        advance = quant.get_next_autoregressive_input
        diffuse = diffusion.sample
        decode = vae.fhat_to_img

        def capture(name, tensor, force=False):
            if tensor.device.type != self.device:
                raise ValueError(
                    f"{name} ran on {tensor.device}, expected {self.device}"
                )
            data[name] = cpu_array(tensor)
            if reference is not None and force:
                value = reference[name]
                if value.shape != tuple(tensor.shape):
                    raise ValueError(
                        f"{name}: expected {tuple(tensor.shape)}, got {value.shape}"
                    )

                # HART updates the latent in place. A CPU tensor must own a copy of the reference array.
                return torch.tensor(value, device=tensor.device, dtype=tensor.dtype)
            return tensor

        def sample_ids(logits, **kwargs):

            # Snapshot unfiltered logits first. The upstream sampler masks them in place for Gumbel smoothing.
            capture(f"logits_{stage}", logits)
            data[f"topk_{stage}"] = kwargs["top_k"]
            ids = sample(logits, **kwargs)
            return capture(f"idx_{stage}", ids[..., 0], force=True).unsqueeze(-1)

        def gumbel(logits, tau, hard, dim, rng):
            nonlocal stage
            data[f"tau_{stage}"] = tau
            if hard:
                raise ValueError("The reference protocol uses soft Gumbel sampling")
            noise = -torch.empty_like(logits).exponential_(generator=rng).log()
            noise = capture(f"gumbel_{stage}", noise, force=True)
            stage += 1
            return ((logits + noise) / tau).softmax(dim)

        def next_scale(si, *args, **kwargs):
            latent, next_grid = advance(si, *args, **kwargs)
            return capture(f"fhat_{si}", latent, strict), capture(
                f"next_{si}", next_grid, strict
            )

        def denoise(z, temperature, cfg):
            capture("diff_z", z)
            data["diff_cfg"] = cfg
            draw = 0

            def with_noise(original):
                def draw_noise(*args, **kwargs):
                    nonlocal draw
                    noise = capture(
                        f"diff_noise_{draw}", original(*args, **kwargs), force=True
                    )
                    draw += 1
                    return noise

                return draw_noise

            # Scope the random hooks to diffusion so unrelated sampling cannot consume a reference draw.
            with (
                patch.object(torch, "randn", with_noise(torch.randn)),
                patch.object(torch, "randn_like", with_noise(torch.randn_like)),
            ):
                residual = diffuse(z, temperature=temperature, cfg=cfg)
            if draw != 9:
                raise ValueError(f"Expected 9 diffusion draws, got {draw}")
            return capture("diff_out", residual)

        def decode_latent(latent):
            capture("fhat_final", latent)
            return decode(latent)

        torch.manual_seed(seed)
        np.random.seed(seed)
        with self.replay_device(inference=True), torch.inference_mode():
            ids, mask, pos, states = encode_prompts(
                [prompt], self.text, self.tokenizer, 300, llm_system_prompt, True
            )
            capture("ctx_tokens", ids)
            mask = capture("ctx_mask", mask, force=True)
            pos = capture("ctx_pos", pos, force=True)
            states = capture("ctx_states", states, force=True)
            with ExitStack() as hooks:
                for obj, name, replacement in (
                    (transformer, "sample_with_top_k_top_p_", sample_ids),
                    (transformer, "gumbel_softmax_with_rng", gumbel),
                    (quant, "get_next_autoregressive_input", next_scale),
                    (diffusion, "sample", denoise),
                    (vae, "fhat_to_img", decode_latent),
                ):
                    hooks.enter_context(patch.object(obj, name, replacement))
                image = self.model.autoregressive_infer_cfg(
                    B=1,
                    label_B=states,
                    cfg=4.5,
                    g_seed=seed,
                    more_smooth=True,
                    context_position_ids=pos,
                    context_mask=mask,
                )
            capture("image", image)
            if stage != 14:
                raise ValueError(f"Expected 14 sampling calls, got {stage}")
            if reference is not None:
                image_latent_dtype = torch.from_numpy(data["fhat_final"]).dtype
                latent = torch.as_tensor(
                    reference["fhat_final"],
                    device=self.device,
                    dtype=image_latent_dtype,
                )
                capture("decoder_image", (decode(latent) + 1) * 0.5)
        return data
