"""Verify decoded COCO inputs and reconstruct the required DDIM trajectory."""

import hashlib

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from PIL import Image
from torchvision import transforms as T

from protocol import CONTENT


def load_image(assets, sid):
    row = CONTENT[sid]
    path = assets / "data" / "content_testmore" / f"{sid}.png"
    if not path.exists():
        path = assets / "val2017" / row["val2017_file"]
    rgb = Image.open(path).convert("RGB")
    if hashlib.sha256(rgb.tobytes()).hexdigest() != row["rgb_sha256"]:
        raise ValueError(f"COCO RGB mismatch for {sid}")
    return path


@torch.no_grad()
def invert(model, image, cache):
    """Run 999 forward DDIM updates. Store only the 100 states used by the sampler."""
    cache.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        str(model),
        torch_dtype=torch.float32,
        local_files_only=True,
        safety_checker=None,
        feature_extractor=None,
    ).to("cuda")
    scheduler = DDIMScheduler.from_pretrained(
        str(model), subfolder="scheduler", local_files_only=True
    )
    scheduler.set_timesteps(100)
    needed = set(scheduler.timesteps.tolist())
    scheduler.set_timesteps(999)
    tokens = pipe.tokenizer(
        "", padding="max_length", max_length=77, return_tensors="pt"
    )
    empty = pipe.text_encoder(tokens.input_ids.cuda())[0]
    rgb = T.Resize(512)(Image.open(image).convert("RGB"))
    x = (
        pipe.vae.encode(2 * T.ToTensor()(rgb)[None].cuda() - 1).latent_dist.mean
        * 0.18215
    )
    prev = scheduler.final_alpha_cumprod
    for t in scheduler.timesteps.flip(0):
        alpha = scheduler.alphas_cumprod[t]
        eps = pipe.unet(x, t, encoder_hidden_states=empty).sample
        x0 = (x - (1 - prev).sqrt() * eps) / prev.sqrt()
        x = alpha.sqrt() * x0 + (1 - alpha).sqrt() * eps
        if int(t) in needed:
            torch.save(x.cpu(), cache / f"noisy_latents_{int(t)}.pt")
        prev = alpha
    (cache / "complete").touch()
