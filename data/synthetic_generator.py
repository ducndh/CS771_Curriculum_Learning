"""
Synthetic data generation using FLUX.1 / Stable Diffusion 3
Optimized for multi-GPU generation
"""
import os
import json
from pathlib import Path
from typing import List, Dict, Optional
import random
from tqdm import tqdm

import torch
import torch.multiprocessing as mp
from PIL import Image
from diffusers import FluxPipeline, StableDiffusion3Pipeline, DiffusionPipeline
from diffusers.utils import pt_to_pil


# Import synset mapping
try:
    from data.imagenet_synsets import load_synset_to_name, get_class_name
    IMAGENET_SYNSET_TO_NAME = load_synset_to_name()
except ImportError:
    # Fallback for backwards compatibility
    IMAGENET_SYNSET_TO_NAME = {}


class SyntheticDataGenerator:
    """Generate synthetic images using diffusion models"""

    def __init__(
        self,
        model_id: str = "black-forest-labs/FLUX.1-dev",
        device: str = "cuda",
        dtype: str = "float16",
        num_inference_steps: int = 28,
        guidance_scale: float = 3.5
    ):
        """
        Args:
            model_id: HuggingFace model ID
                Options:
                - "black-forest-labs/FLUX.1-dev" (best quality, slower)
                - "stabilityai/stable-diffusion-3-medium-diffusers" (good balance)
                - "stabilityai/stable-diffusion-xl-base-1.0" (faster)
            device: 'cuda' or 'cpu'
            dtype: 'float16' or 'float32'
            num_inference_steps: Number of denoising steps
            guidance_scale: CFG scale
        """
        self.model_id = model_id
        self.device = device
        self.dtype = torch.float16 if dtype == "float16" else torch.float32
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale

        print(f"Loading model: {model_id}")
        self.pipe = self._load_pipeline()

    def _load_pipeline(self) -> DiffusionPipeline:
        """Load the appropriate diffusion pipeline"""
        if "FLUX" in self.model_id or "flux" in self.model_id:
            pipe = FluxPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype
            )
        elif "stable-diffusion-3" in self.model_id:
            pipe = StableDiffusion3Pipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype
            )
        else:
            # Generic pipeline for SDXL, SD1.5, etc.
            pipe = DiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype
            )

        pipe = pipe.to(self.device)

        # Enable optimizations
        if hasattr(pipe, 'enable_model_cpu_offload'):
            # Don't use this if you have enough VRAM
            pass  # pipe.enable_model_cpu_offload()

        if hasattr(pipe, 'enable_attention_slicing'):
            pipe.enable_attention_slicing()

        return pipe

    def generate_prompts(
        self,
        class_name: str,
        num_prompts: int = 10,
        diversify: bool = True
    ) -> List[str]:
        """
        Generate diversified prompts for a class

        Args:
            class_name: Human-readable class name (e.g., "German shepherd dog")
            num_prompts: Number of diversified prompts to generate
            diversify: Whether to add backgrounds and styles

        Returns:
            List of prompts
        """
        backgrounds = [
            "in natural habitat",
            "in studio lighting with white background",
            "outdoors in sunlight",
            "indoors with soft lighting",
            "with neutral gray background",
            "in realistic environment",
            "professional photography",
            "candid shot",
            "in the wild",
            "isolated on white background"
        ]

        styles = [
            "photorealistic",
            "high quality photograph",
            "detailed image",
            "sharp focus, 4K",
            "professional photo",
            "DSLR photograph",
            "realistic photograph",
            "high resolution image",
            "masterpiece photograph",
            "ultra detailed photo"
        ]

        angles = [
            "",
            "side view",
            "front view",
            "three quarter view",
            "full body shot",
            "close-up",
            "wide angle",
            "portrait orientation"
        ]

        prompts = []
        for i in range(num_prompts):
            if diversify:
                bg = random.choice(backgrounds)
                style = random.choice(styles)
                angle = random.choice(angles)

                # Construct prompt
                parts = [
                    f"a {class_name}",
                    angle,
                    bg,
                    style
                ]
                prompt = ", ".join([p for p in parts if p])
            else:
                prompt = f"a photo of a {class_name}"

            prompts.append(prompt)

        return prompts

    def generate_images(
        self,
        prompts: List[str],
        height: int = 224,
        width: int = 224,
        batch_size: int = 1
    ) -> List[Image.Image]:
        """
        Generate images from prompts

        Args:
            prompts: List of text prompts
            height: Image height
            width: Image width
            batch_size: Number of images to generate at once

        Returns:
            List of PIL Images
        """
        # Negative prompt to avoid artistic/stylized outputs
        negative_prompt = (
            "artistic, painting, drawing, sketch, illustration, cartoon, anime, "
            "art nouveau, art deco, stylized, abstract, low quality, blurry, "
            "watermark, text, signature, frame, border, collage, multiple images"
        )

        images = []

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            batch_negative = [negative_prompt] * len(batch_prompts)

            with torch.no_grad():
                output = self.pipe(
                    prompt=batch_prompts,
                    negative_prompt=batch_negative,
                    height=height,
                    width=width,
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.guidance_scale
                )

            images.extend(output.images)

        return images


def generate_for_class(
    gpu_id: int,
    class_synset: str,
    class_name: str,
    num_images: int,
    output_dir: Path,
    model_id: str,
    num_inference_steps: int,
    guidance_scale: float,
    height: int,
    width: int,
    num_prompts: int
):
    """
    Generate synthetic images for a single class (GPU worker function)

    Args:
        gpu_id: GPU device ID
        class_synset: ImageNet synset ID (e.g., "n02106662")
        class_name: Human-readable class name
        num_images: Number of images to generate
        output_dir: Output directory
        model_id: Diffusion model ID
        num_inference_steps: Denoising steps
        guidance_scale: CFG scale
        height: Image height
        width: Image width
        num_prompts: Number of diversified prompts
    """
    # Set device
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    # Create generator
    generator = SyntheticDataGenerator(
        model_id=model_id,
        device=device,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale
    )

    # Create output directory
    class_dir = output_dir / class_synset
    class_dir.mkdir(parents=True, exist_ok=True)

    # Generate prompts
    prompts = generator.generate_prompts(class_name, num_prompts=num_prompts, diversify=True)

    # Calculate how many times to repeat prompts
    images_per_prompt = num_images // len(prompts)
    remainder = num_images % len(prompts)

    # Generate images
    generated = 0
    pbar = tqdm(total=num_images, desc=f"GPU {gpu_id} - {class_name}", position=gpu_id)

    for prompt_idx, prompt in enumerate(prompts):
        # Determine how many images for this prompt
        count = images_per_prompt + (1 if prompt_idx < remainder else 0)

        for batch_start in range(0, count, 4):  # Batch size of 4
            batch_size = min(4, count - batch_start)
            batch_prompts = [prompt] * batch_size

            # Generate
            images = generator.generate_images(
                batch_prompts,
                height=height,
                width=width,
                batch_size=batch_size
            )

            # Save images
            for img in images:
                img_path = class_dir / f"{class_synset}_{generated:05d}.JPEG"
                img.save(img_path, quality=95)
                generated += 1
                pbar.update(1)

    pbar.close()
    print(f"GPU {gpu_id}: Completed {class_name} ({generated} images)")


def generate_synthetic_dataset(
    class_list: Dict[str, List[str]],
    synset_to_name: Dict[str, str],
    output_dir: str,
    images_per_class: int = 1300,
    model_id: str = "black-forest-labs/FLUX.1-dev",
    num_gpus: int = 8,
    num_inference_steps: int = 28,
    guidance_scale: float = 3.5,
    height: int = 224,
    width: int = 224,
    num_prompts: int = 10
):
    """
    Generate full synthetic dataset using multiple GPUs

    Args:
        class_list: Dictionary with 'head', 'medium', 'tail' class lists
        synset_to_name: Mapping from synset IDs to readable names
        output_dir: Output directory for synthetic images
        images_per_class: Number of images to generate per class
        model_id: Diffusion model to use
        num_gpus: Number of GPUs to use for parallel generation
        num_inference_steps: Denoising steps
        guidance_scale: CFG scale
        height: Image height
        width: Image width
        num_prompts: Number of diversified prompts per class
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get all classes
    all_classes = class_list["head"] + class_list["medium"] + class_list["tail"]
    total_classes = len(all_classes)

    print(f"Generating synthetic dataset:")
    print(f"  Classes: {total_classes}")
    print(f"  Images per class: {images_per_class}")
    print(f"  Total images: {total_classes * images_per_class}")
    print(f"  Model: {model_id}")
    print(f"  GPUs: {num_gpus}")
    print(f"  Output: {output_dir}")

    # Distribute classes across GPUs
    classes_per_gpu = total_classes // num_gpus
    remainder = total_classes % num_gpus

    # Create tasks for each GPU
    tasks = []
    class_idx = 0

    for gpu_id in range(num_gpus):
        # Assign classes to this GPU
        num_classes_this_gpu = classes_per_gpu + (1 if gpu_id < remainder else 0)
        gpu_classes = all_classes[class_idx:class_idx + num_classes_this_gpu]
        class_idx += num_classes_this_gpu

        for class_synset in gpu_classes:
            class_name = synset_to_name.get(class_synset, class_synset)
            tasks.append((
                gpu_id,
                class_synset,
                class_name,
                images_per_class,
                output_dir,
                model_id,
                num_inference_steps,
                guidance_scale,
                height,
                width,
                num_prompts
            ))

    # Run generation in parallel
    mp.set_start_method('spawn', force=True)

    with mp.Pool(processes=num_gpus) as pool:
        pool.starmap(generate_for_class, tasks)

    print(f"\n✓ Synthetic dataset generation complete!")
    print(f"  Output directory: {output_dir}")
    print(f"  Total images: {total_classes * images_per_class}")


if __name__ == "__main__":
    # Example usage
    from class_selection import load_class_list

    # Load class list
    class_list = load_class_list("./config/imagenet100_classes.json")

    # Load synset to name mapping
    # You should download this from ImageNet or use a pre-made file
    synset_to_name = IMAGENET_SYNSET_TO_NAME

    # Generate dataset
    generate_synthetic_dataset(
        class_list=class_list,
        synset_to_name=synset_to_name,
        output_dir="./experiments/synthetic_data/train",
        images_per_class=1300,  # 130K total for 100 classes
        model_id="black-forest-labs/FLUX.1-dev",  # or "stabilityai/stable-diffusion-3-medium-diffusers"
        num_gpus=8,
        num_inference_steps=28,
        guidance_scale=3.5,
        height=512,
        width=512,
        num_prompts=10
    )
