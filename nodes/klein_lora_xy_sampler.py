import os
import torch
from PIL import Image

import comfy.sd
import comfy.utils
import comfy.sample
import comfy.samplers
import folder_paths
import latent_preview


class KleinLoRAXYSampler:
    """
    Responsibility: LoRA iteration loop only.

    Mirrors the SamplerCustomAdvanced wiring — accepts the same noise / sampler /
    sigmas / latent inputs — but loops over every combination of
    (LoRA checkpoint) × (prompt line) before sampling.

    Grid layout: rows (Y) = LoRA checkpoints, columns (X) = prompts.

    Wire exactly like SamplerCustomAdvanced:
      RandomNoise       ──→ noise
      KSamplerSelect    ──→ sampler
      FluxScheduler     ──→ sigmas
      EmptyLatentImage  ──→ latent
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "noise": ("NOISE",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "latent": ("LATENT",),
                "lora_names": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "my-train\nmy-person/step-1000",
                    "tooltip": (
                        "One LoRA checkpoint per line — blank lines are ignored. "
                        "Each entry becomes a row (Y axis) in the grid. "
                        "Type the name without extension: 'my-train' resolves to "
                        "my-train.safetensors in ComfyUI's loras folder. "
                        "Use forward slashes for subfolders: 'my-person/step-1000' "
                        "resolves to my-person/step-1000.safetensors."
                    ),
                }),
                "prompts": ("STRING", {
                    "default": (
                        "a photo of a sks person smiling\n"
                        "a close-up portrait of a sks person\n"
                        "a sks person in a park, golden hour"
                    ),
                    "multiline": True,
                    "tooltip": (
                        "One prompt per line — blank lines are ignored. "
                        "Each prompt becomes a column (X axis) in the output grid. "
                        "Use your trigger word here to test how well the LoRA has learned it."
                    ),
                }),
                "cfg": ("FLOAT", {
                    "default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                    "tooltip": "CFG scale passed to the guider. 5.0 is a solid default for Flux Klein.",
                }),
                "lora_strength_model": ("FLOAT", {
                    "default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01,
                    "tooltip": "How strongly the LoRA modifies the diffusion model weights. Applied uniformly to every checkpoint.",
                }),
                "lora_strength_clip": ("FLOAT", {
                    "default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01,
                    "tooltip": "How strongly the LoRA modifies the CLIP/text encoder weights. Applied uniformly to every checkpoint.",
                }),
                "sample_base_model": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "When enabled, prepends a 'Base Model' row to the grid where every prompt "
                        "is sampled with no LoRA applied. Useful for comparing LoRA outputs against "
                        "the unmodified model to judge how much each checkpoint has changed generation."
                    ),
                }),
                "save_individual_images": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "When enabled, saves each generated image individually to ComfyUI's output folder "
                        "with full workflow metadata. Files are organised as "
                        "output/{filename_prefix}/{lora_name}_00001_.png."
                    ),
                }),
                "filename_prefix": ("STRING", {
                    "default": "klein_xy",
                    "multiline": False,
                    "tooltip": "Output subfolder and filename prefix used when 'Save individual images' is enabled.",
                }),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "INT")
    RETURN_NAMES = ("images", "x_labels", "y_labels", "columns")
    FUNCTION = "run"
    CATEGORY = "lora-helpers/klein"

    def run(
        self,
        model, clip, vae,
        noise, sampler, sigmas, latent,
        lora_names, prompts, cfg,
        lora_strength_model, lora_strength_clip,
        sample_base_model,
        save_individual_images, filename_prefix,
        prompt=None, extra_pnginfo=None,
    ):
        prompt_list = [p.strip() for p in prompts.strip().splitlines() if p.strip()]
        if not prompt_list:
            raise ValueError("KleinLoRAXYSampler: no prompts provided.")

        lora_entries = _resolve_lora_paths(lora_names)  # [(display_name, full_path), ...]

        n_rows = (1 if sample_base_model else 0) + len(lora_entries)
        n_total = n_rows * len(prompt_list)
        pbar = comfy.utils.ProgressBar(n_total)
        all_images = []
        done = 0

        if save_individual_images:
            # Lazy import to avoid circular import at module load time.
            from nodes import SaveImage
            saver = SaveImage()

        def after_image(img_tensor, lora_display, lora_idx, lora_total, p_idx):
            nonlocal done
            done += 1

            print(
                f"[Klein XY] LoRA {lora_idx}/{lora_total} ({lora_display})"
                f" | Prompt {p_idx}/{len(prompt_list)}"
                f" | {done}/{n_total} done"
            )

            # Convert to PIL and send as live preview so the UI shows each
            # image as it finishes rather than waiting for the full grid.
            img_np = (img_tensor.cpu().numpy() * 255).clip(0, 255).astype("uint8")
            pil_img = Image.fromarray(img_np)
            pbar.update_absolute(done, n_total, ("JPEG", pil_img, 512))

            if save_individual_images:
                saver.save_images(
                    img_tensor.unsqueeze(0),
                    filename_prefix=f"{filename_prefix}/{lora_display}",
                    prompt=prompt,
                    extra_pnginfo=extra_pnginfo,
                )

        # Images stored row-major: each row = one LoRA, each column = one prompt.

        if sample_base_model:
            for p_idx, p in enumerate(prompt_list, 1):
                img = self._run_sampler(model, clip, vae, p, cfg, noise, sampler, sigmas, latent)
                all_images.append(img)
                after_image(img, "Base_Model", 0, len(lora_entries), p_idx)

        for lora_idx, (display, lora_path) in enumerate(lora_entries, 1):
            lora_weights = comfy.utils.load_torch_file(lora_path, safe_load=True)
            m, c = comfy.sd.load_lora_for_models(
                model, clip, lora_weights, lora_strength_model, lora_strength_clip
            )
            del lora_weights
            try:
                for p_idx, p in enumerate(prompt_list, 1):
                    img = self._run_sampler(m, c, vae, p, cfg, noise, sampler, sigmas, latent)
                    all_images.append(img)
                    after_image(img, display, lora_idx, len(lora_entries), p_idx)
            finally:
                del m, c

        row_names = (["Base Model"] if sample_base_model else []) + [d for d, _ in lora_entries]
        x_labels = "\n".join(prompt_list)  # columns = prompts
        y_labels = "\n".join(row_names)    # rows = LoRAs

        return (torch.stack(all_images, dim=0), x_labels, y_labels, len(prompt_list))

    def _run_sampler(self, model, clip, vae, prompt, cfg, noise, sampler, sigmas, latent):
        """Encode prompt, build guider, sample, decode. Identical to SamplerCustomAdvanced."""
        positive = _encode(clip, prompt)
        negative = _encode(clip, "")  # Flux doesn't use negative; empty string is correct

        guider = comfy.samplers.CFGGuider(model)
        guider.set_conds(positive, negative)
        guider.set_cfg(cfg)

        latent_samples = latent["samples"].clone()
        latent_samples = comfy.sample.fix_empty_latent_channels(
            guider.model_patcher, latent_samples,
            latent.get("downscale_ratio_spacial", None),
        )
        noise_mask = latent.get("noise_mask", None)
        callback = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1)

        samples = guider.sample(
            noise.generate_noise({"samples": latent_samples}),
            latent_samples, sampler, sigmas,
            denoise_mask=noise_mask, callback=callback,
            disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
            seed=noise.seed,
        )
        samples = samples.to(comfy.model_management.intermediate_device())

        decoded = vae.decode(samples)  # [B, H, W, C]
        return decoded[0]              # [H, W, C]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_lora_paths(lora_names_str):
    """
    Parse newline-delimited LoRA names and resolve each to a full filesystem path
    via ComfyUI's folder_paths (respects all registered loras roots, Docker mounts,
    and extra_model_paths.yaml).

    Accepts names with or without .safetensors extension.
    Accepts subfolder notation: "my-person/step-1000".
    Returns list of (display_name, full_path) tuples.
    """
    names = [n.strip() for n in lora_names_str.strip().splitlines() if n.strip()]
    if not names:
        raise ValueError("KleinLoRAXYSampler: no LoRA names provided.")

    results = []
    for name in names:
        lookup = name if name.lower().endswith(".safetensors") else name + ".safetensors"
        full_path = folder_paths.get_full_path("loras", lookup)
        if full_path is None:
            raise FileNotFoundError(
                f"KleinLoRAXYSampler: '{lookup}' not found in any registered loras folder."
            )
        display = os.path.splitext(os.path.basename(name))[0]
        results.append((display, full_path))

    return results


def _encode(clip, text):
    tokens = clip.tokenize(text)
    return clip.encode_from_tokens_scheduled(tokens)


# ---------------------------------------------------------------------------
# Mappings
# ---------------------------------------------------------------------------

KLEIN_LORA_XY_CLASS_MAPPINGS = {
    "KleinLoRAXYSampler": KleinLoRAXYSampler,
}

KLEIN_LORA_XY_NAME_MAPPINGS = {
    "KleinLoRAXYSampler": "Klein LoRA Checkpoint XY Plot",
}
