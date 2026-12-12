import numpy as np
from PIL import Image
import os
from diffusers import FluxPipeline
import torch

SOURCE_PATH = 'source'
OUT_DIR = "material_latents"
IMG_DIR = "reference_images"
IMAGE_SIZE = 512
FLUX_PATH = "black-forest-labs/FLUX.1-dev"

def set_target_roughness_and_modulate_color(
    color_img: Image.Image,
    roughness_img: Image.Image,
    target_roughness: float,
    strength: float = 0.25,
) -> Image.Image:
    """
    1. Skaluje mapę roughness tak, aby jej średnia wyniosła `target_roughness` (0.0 - 1.0).
    2. Modyfikuje obraz `color_img` na podstawie nowej mapy roughness.

    Zwraca: (modified_color_img, adjusted_roughness_img)
    """
    if not (0.0 <= target_roughness <= 1.0):
        raise ValueError("target_roughness musi być w zakresie od 0.0 do 1.0.")

    rgb = np.asarray(color_img.convert("RGB"), dtype=np.float32) / 255.0
    r = (
        np.asarray(
            roughness_img.resize(color_img.size, Image.Resampling.BILINEAR).convert("L"),
            dtype=np.float32,
        )
        / 255.0
    )

    current_mean = float(np.mean(r))
    if current_mean > 1e-6:
        r_adjusted = np.clip(r * (target_roughness / current_mean), 0.0, 1.0)
    else:
        r_adjusted = np.full_like(r, target_roughness)

    # Względem nowej mapy roughness: wyższe r -> lekko ciemniej/matowo, niższe r -> lekko jaśniej/gładko
    r_3d = r_adjusted[..., None]
    delta = (0.5 - r_3d) * 2.0  # dodatnie dla r < 0.5 (gładko), ujemne dla r > 0.5 (chropowato)
    factor = np.clip(1.0 + strength * delta, 0.2, 1.8)

    out_rgb = np.clip(rgb * factor, 0.0, 1.0)

    out_color_img = Image.fromarray((out_rgb * 255.0).round().astype(np.uint8), mode="RGB")
    #out_roughness_img = Image.fromarray(
    #    (r_adjusted * 255.0).round().astype(np.uint8), mode="L"
    #)
    return out_color_img

def pack_flux_latents(
    latents: torch.Tensor,
    batch_size: int,
    num_channels_latents: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """
    Odpowiednik FluxPipeline._pack_latents:
    (B, C, H, W) -> (B, (H // 2) * (W // 2), C * 4)
    """
    b = int(batch_size)
    c = int(num_channels_latents)
    h = int(height)
    w = int(width)

    latents = latents.view(b, c, h // 2, 2, w // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    return latents.reshape(b, (h // 2) * (w // 2), c * 4)

device = 'cuda'
resolution = 40
pipeline = FluxPipeline.from_pretrained(
    FLUX_PATH, dtype=torch.bfloat16, low_cpu_mem_usage=True
).to(device)
vae = pipeline.vae


for subdir in os.scandir(SOURCE_PATH):
    folder_name = subdir.name
    print(folder_name)
    color_img = None
    rough_img = None
    for file in os.scandir(subdir):
        print(file.name)
        if 'Color' in file.name:
            color_img = Image.open(file, 'r')
        elif 'Roughness' in file.name:
            rough_img = Image.open(file, 'r')
    if color_img is not None and rough_img is not None:
        for i in range(resolution):
            print(f'{i}/{resolution}')
            rough = i / resolution
            generated = set_target_roughness_and_modulate_color(color_img, rough_img, rough)
            generated.save(f'{IMG_DIR}/{folder_name}_{i}_per_{resolution}.png')

            image_tensor = pipeline.image_processor.preprocess(generated).to(
                device=device, dtype=torch.torch.bfloat16
            )

            # 3. Właściwa kompresja VAE do Latent Space
            with torch.no_grad():
                dist = vae.encode(image_tensor)
                latents = dist.latent_dist.sample()

                # Normalizacja specyficzna dla architektury FLUX
                latents = (latents - vae.config.shift_factor) * vae.config.scaling_factor

                # Pakowanie tensorów do docelowego formatu
                latents = pipeline._pack_latents(
                    latents,
                    1,
                    pipeline.transformer.config.in_channels // 4,
                    2 * (IMAGE_SIZE // (pipeline.vae_scale_factor * 2)),
                    2 * (IMAGE_SIZE // (pipeline.vae_scale_factor * 2)),
                )

            # 4. Zapis gotowego wektora
            out_path = os.path.join(OUT_DIR, f"{j}_{i}/{resolution}.pt")
            torch.save(latents.cpu(), out_path)