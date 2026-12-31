"""Prompt -> clean product-style reference image (SDXL-Turbo, fp16, fits a T4 easily)."""

from __future__ import annotations

STYLE = ("{prompt}, single object, centered, entire object in frame, three-quarter view, "
         "plain white background, soft studio lighting, high detail product photo")
NEGATIVE = "multiple objects, cropped, cut off, text, watermark, busy background, shadow on wall"


def text_to_image(prompt: str, out_path: str, log, model: str = "stabilityai/sdxl-turbo",
                  seed: int | None = None) -> str:
    import torch
    from diffusers import AutoPipelineForText2Image

    log(f"text->image with {model}: {prompt!r}")
    pipe = AutoPipelineForText2Image.from_pretrained(model, torch_dtype=torch.float16, variant="fp16")
    pipe.to("cuda")
    gen = torch.Generator("cuda").manual_seed(seed) if seed is not None else None
    turbo = "turbo" in model.lower()
    image = pipe(
        prompt=STYLE.format(prompt=prompt),
        negative_prompt=None if turbo else NEGATIVE,
        num_inference_steps=4 if turbo else 30,
        guidance_scale=0.0 if turbo else 6.5,
        width=512 if turbo else 1024,
        height=512 if turbo else 1024,
        generator=gen,
    ).images[0]
    image.save(out_path)
    del pipe
    log(f"reference image: {out_path}")
    return out_path
