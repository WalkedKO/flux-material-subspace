import torch
import os
from diffusers import FluxPipeline

FLUX_PATH = "black-forest-labs/FLUX.1-dev"
OUT_DIR = "material_latents"
IMAGE_SIZE = 512
NUM_SAMPLES_PER_MATERIAL = 3

os.makedirs(OUT_DIR, exist_ok=True)
device = "cpu"

pipeline = FluxPipeline.from_pretrained(
    FLUX_PATH, dtype=torch.bfloat16, low_cpu_mem_usage=True
)
pipeline.enable_model_cpu_offload()

vae = pipeline.vae

# how many different roughness values + 1
resolution = 3

for i in range(0, resolution + 1):
    roughness = i / resolution
    # Wymuszamy płaską powierzchnię wypełniającą cały kadr
    prompt = f"a flat wall surface, which material roughness value is {roughness} by PBR"

    for j in range(NUM_SAMPLES_PER_MATERIAL):
        print(f"Generating for roughness {roughness}: {j + 1}/{NUM_SAMPLES_PER_MATERIAL})")

        image = pipeline(
            prompt,
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            num_inference_steps=20,
            guidance_scale=3.5
        ).images[0]

        # save PNG
        image.save(os.path.join(OUT_DIR, f"{j}_{i}/{resolution}.png"))

        # 2. to tensor
        image_tensor = pipeline.image_processor.preprocess(image).to(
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

print("All saved in:", OUT_DIR)