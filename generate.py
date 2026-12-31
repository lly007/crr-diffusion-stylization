"""Generate one treatment or sweep a complete suite with the frozen protocol."""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from diffusers import DDIMScheduler, StableDiffusionPipeline
from PIL import Image

from crr import native_edge_weight, predict
from prepare import invert, load_image
from protocol import EXPECTED_LORA_SHA, FOLLOWUP, SUITES


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def install_injection(unet):
    """Route the source row through conv2 and selected decoder Q/K projections."""
    state = {"conv": False, "attention": False, "restore": False}

    def copy_source(module, inputs, output):
        if state["conv"]:
            output[1:] = output[:1].clone()
        return output

    unet.up_blocks[1].resnets[1].conv2.register_forward_hook(copy_source)

    def wrap(attn):
        original = attn.forward

        def injected(x, encoder_hidden_states=None, attention_mask=None, **kwargs):
            if not state["attention"] and state["restore"]:
                return original(
                    x,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                    **kwargs,
                )
            if attention_mask is not None:
                raise ValueError("The global protocol expects unmasked attention")
            context = x if encoder_hidden_states is None else encoder_hidden_states
            q, k, v = attn.to_q(x), attn.to_k(context), attn.to_v(context)
            if state["attention"]:
                q[1:] = q[:1].clone()
                k[1:] = k[:1].clone()
            q, k, v = map(attn.head_to_batch_dim, (q, k, v))
            scores = torch.bmm(q, k.transpose(1, 2)) * attn.scale
            values = torch.bmm(scores.softmax(-1), v)
            return attn.to_out[0](attn.batch_to_head_dim(values))

        attn.forward = injected

    for i in (1, 2, 3):
        for block in unet.up_blocks[i].attentions[int(i == 1) :]:
            layers = block.transformer_blocks[0]
            wrap(layers.attn1)
            wrap(layers.attn2)
    return state


class Runner:
    @torch.no_grad()
    def __init__(self, model, adapter, prompts):
        self.pipe = StableDiffusionPipeline.from_pretrained(
            str(model),
            local_files_only=True,
            torch_dtype=torch.float16,
            safety_checker=None,
            feature_extractor=None,
        ).to("cuda")
        self.scheduler = DDIMScheduler.from_pretrained(
            str(model), subfolder="scheduler", local_files_only=True
        )
        self.scheduler.set_timesteps(100, device="cuda")
        self.unet = self.pipe.unet
        self.style = copy.deepcopy(self.unet)
        self.style.load_attn_procs(
            torch.load(adapter, map_location="cpu", weights_only=True)
        )
        base, style, negative = prompts

        def embed(prompt):
            tokens = self.pipe.tokenizer(
                prompt, padding="max_length", max_length=77, return_tensors="pt"
            )
            return self.pipe.text_encoder(tokens.input_ids.cuda())[0].half()

        blank, neg = embed(""), embed(negative)
        self.embeddings = [torch.cat([blank, neg, embed(p)]) for p in (base, style)]
        self.controls = [install_injection(net) for net in (self.unet, self.style)]

    @torch.no_grad()
    def configure(self, arm, image_path, cache):
        self.arm = arm
        self.cache = cache
        self.image = T.ToTensor()(
            Image.open(image_path).convert("RGB").resize((512, 512), Image.BICUBIC)
        )[None].cuda()
        self.eps = self.latent(self.scheduler.timesteps[0])
        self.ws = native_edge_weight(
            image_path, *self.eps.shape[-2:], "cuda", self.unet.dtype
        )
        self.edge_mask = self.ws < 0.5
        self.step_audit = {}

    def latent(self, t):
        return (
            torch.load(
                self.cache / f"noisy_latents_{int(t)}.pt",
                map_location="cpu",
                weights_only=True,
            )
            .cuda()
            .half()
        )

    def denoise_step(self, x, t, i):
        triplet = torch.cat([self.latent(t), x, x])
        predictions = []
        for net, state, context, params in zip(
            (self.unet, self.style), self.controls, self.embeddings, ({}, self.arm)
        ):
            state.update(
                conv=i < params.get("lora_conv", 80),
                attention=i < params.get("lora_attn", 50),
                restore=params.get("late_lora", False),
            )
            predictions.append(net(triplet, t, encoder_hidden_states=context).sample)
        noise, audit = predict(*predictions, self.ws, self.arm, int(t), self.image, step=i)
        for k, v in audit.items():
            self.step_audit.setdefault(k, []).append(v)
        return self.scheduler.step(noise, t, x, eta=0.0).prev_sample

    def decode_latent(self, x):
        return (self.pipe.vae.decode(x / 0.18215).sample / 2 + 0.5).clamp(0, 1)

    @torch.no_grad()
    def run_and_save(self, out_dir, meta):
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        x = self.eps
        for i, t in enumerate(self.scheduler.timesteps):
            x = self.denoise_step(x, t, i)
        img = self.decode_latent(x)
        assert bool(img.isfinite().all()), "Non-finite decoded image"
        png = T.ToPILImage()(img[0])
        out_png = out_dir / "output.png"
        png.save(out_png)
        sec = time.monotonic() - t0

        sa = self.step_audit
        (out_dir / "steps.json").write_text(json.dumps(sa, allow_nan=False), encoding="utf-8")
        s_arr = np.array(sa["s_t"], dtype=np.float64)
        raw_arr = np.array(sa["raw_cfg_rms"], dtype=np.float64)
        app_arr = np.array(sa["app_cfg_rms"], dtype=np.float64)
        eb_arr = np.array(sa["edge_share_before"], dtype=np.float64)
        ea_arr = np.array(sa["edge_share_after"], dtype=np.float64)

        audit = dict(meta)
        audit.update(
            {
                "seconds": round(sec, 3),
                "output_wh": list(png.size),
                "output_sha256": sha256(out_png),
                "s_t_mean": float(s_arr.mean()),
                "s_t_median": float(np.median(s_arr)),
                "s_t_max": float(s_arr.max()),
                "cap_hit_frac": float(np.mean(sa["cap_hit"])),
                "step_rms_rel_err_mean": float(np.mean(sa["step_rms_rel_err"])),
                "step_rms_rel_err_max": float(np.max(sa["step_rms_rel_err"])),
                "step1_ratio": float(app_arr[0] / (raw_arr[0] + 1e-12)),
                "cum_raw_l2": float(np.sqrt(np.sum(raw_arr**2))),
                "cum_app_l2": float(np.sqrt(np.sum(app_arr**2))),
                "clamp_elem_frac_mean": float(np.mean(sa["clamp_frac"])),
                "clamp_elem_frac_max": float(np.max(sa["clamp_frac"])),
                "raw_preclamp_max_abs": float(np.max(sa["preclamp_max_abs"])),
                "edge_pixel_frac": float(self.edge_mask.float().mean().item()),
                "edge_share_before_mean": float(eb_arr.mean()),
                "edge_share_after_mean": float(ea_arr.mean()),
                "delta_edge_share_mean": float((ea_arr - eb_arr).mean()),
                "flat_share_before_mean": float(1.0 - eb_arr.mean()),
                "flat_share_after_mean": float(1.0 - ea_arr.mean()),
            }
        )
        (out_dir / "audit.json").write_text(
            json.dumps(audit, indent=2), encoding="utf-8"
        )
        return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument(
        "--suite", choices=[s[0] for s in SUITES], default="formal_cartoon_50"
    )
    p.add_argument(
        "--id", help="Three-digit sample ID. Omit to run every image in this suite."
    )
    p.add_argument("--arm", default="crr_lam04_g10", help="Treatment name, all (original), or followup")
    args = p.parse_args()
    suite, ids, arms, ckpt, *prompts = next(s for s in SUITES if s[0] == args.suite)
    if args.id and args.id not in ids:
        p.error("ID outside this split")
    extra = FOLLOWUP.get(suite, [])
    if args.arm == "followup":
        arms = extra
    elif args.arm != "all":
        arms = [a for a in arms + extra if a["name"] == args.arm]
    if not arms:
        p.error("Invalid arm for this suite")
    adapter = args.assets / "lora_models" / ckpt
    if sha256(adapter) != EXPECTED_LORA_SHA[ckpt]:
        raise ValueError(f"Unexpected adapter checksum for {ckpt}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(42)
    model = args.model or args.assets / "sd15"
    runner = None
    for sid in [args.id] if args.id else ids:
        torch.cuda.empty_cache()
        image = load_image(args.assets, sid)
        cache = args.assets / "inversion_forward_more" / f"{sid}_forward" / sid
        if not cache.exists():
            cache = args.out / "cache" / sid
            if not (cache / "complete").exists():
                invert(model, image, cache)
        if runner is None:
            runner = Runner(model, adapter, prompts)
        for arm in arms:
            target = args.out / suite / sid / arm["name"]
            if (
                (target / "audit.json").exists()
                and (target / "output.png").exists()
                and sha256(target / "output.png")
                == json.loads((target / "audit.json").read_text())["output_sha256"]
            ):
                continue
            torch.manual_seed(42)
            runner.configure(arm, image, cache)
            result = runner.run_and_save(
                target,
                {
                    "suite": suite,
                    "sample_id": sid,
                    "arm": arm["name"],
                    "lora": ckpt,
                    "arm_cfg": arm,
                },
            )
            print(target, result["output_sha256"], flush=True)


if __name__ == "__main__":
    main()
