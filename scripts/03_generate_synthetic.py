"""
Generate diverse synthetic data with 5 visual styles
Following original paper: low guidance (2.0), diverse visual styles

Goal: 100K images = 5 styles × 100 classes × 200 images/class/style

Usage:
    # Generate all styles for all classes on 8 GPUs
    python scripts/generate_diverse_synthetic.py --num_gpus 8

    # Generate specific style (for distributed generation)
    python scripts/generate_diverse_synthetic.py --style photo --num_gpus 8

    # Generate specific style and class range
    python scripts/generate_diverse_synthetic.py --style photo --start_class 0 --end_class 25 --num_gpus 8
"""
import argparse
import json
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.multiprocessing as mp
from PIL import Image
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler

# Import our diverse prompt config
from config.diverse_prompts import (
    STYLE_PROMPTS,
    GENERATION_CONFIG,
    IMAGES_PER_CLASS_PER_STYLE,
    OUTPUT_BASE,
    get_prompt
)


def load_classes():
    """Load 100 selected classes"""
    classes_file = Path('config/selected_100_classes.json')
    synset_names_file = Path('config/imagenet_synsets.json')

    if not classes_file.exists():
        raise FileNotFoundError(f"Classes file not found: {classes_file}")
    if not synset_names_file.exists():
        raise FileNotFoundError(f"Synset names file not found: {synset_names_file}")

    # Load selected synsets
    with open(classes_file) as f:
        data = json.load(f)
    synsets_list = data['synsets']

    # Load synset to name mapping
    with open(synset_names_file) as f:
        synset_to_name = json.load(f)

    # Build classes list
    classes = []
    for synset in synsets_list:
        class_name = synset_to_name.get(synset, synset)
        classes.append({
            'synset': synset,
            'class_name': class_name,
            'description': class_name
        })

    return classes


def worker_generate_class_style(gpu_id, class_data, style, args, queue):
    """
    Worker function for each GPU - generates images for one class in one style

    Args:
        gpu_id: GPU device ID
        class_data: Dict with synset, class_name, description
        style: Visual style (photo, drawing, painting, sketch, digital)
        args: Script arguments
        queue: Queue for status updates
    """
    synset = class_data['synset']
    class_name = class_data['class_name']

    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    # Output directory for this class/style
    output_dir = Path(OUTPUT_BASE) / style / synset
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if already completed
    existing_images = list(output_dir.glob('*.JPEG'))
    if len(existing_images) >= IMAGES_PER_CLASS_PER_STYLE:
        queue.put(f"GPU {gpu_id}: {style}/{synset} - already has {len(existing_images)} images, skipping")
        return

    start_idx = len(existing_images)
    num_to_generate = IMAGES_PER_CLASS_PER_STYLE - start_idx

    # Load pipeline
    pipe = DiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        use_safetensors=True,
        variant="fp16"
    )

    # Use DPM++ scheduler with Karras sigmas
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=GENERATION_CONFIG['use_karras_sigmas'],
        algorithm_type="dpmsolver++"
    )

    pipe = pipe.to(device)

    # Enable optimizations
    pipe.enable_attention_slicing()
    if hasattr(pipe, 'enable_vae_slicing'):
        pipe.enable_vae_slicing()

    queue.put(f"GPU {gpu_id}: Starting {style}/{synset} ({class_name}) - {num_to_generate} images")

    # Get prompt for this style and class
    prompt = get_prompt(style, class_name)

    # Negative prompt (minimal, to allow diverse styles)
    negative_prompt = "blurry, low quality"

    # Generate images one at a time (safer for 11GB GPUs)
    for i in range(num_to_generate):
        with torch.no_grad():
            try:
                result = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    height=GENERATION_CONFIG['resolution'],
                    width=GENERATION_CONFIG['resolution'],
                    num_inference_steps=GENERATION_CONFIG['num_inference_steps'],
                    guidance_scale=GENERATION_CONFIG['guidance_scale'],  # 2.0 for diversity
                )

                # Save image
                img_idx = start_idx + i
                img_path = output_dir / f"img_{img_idx:05d}.JPEG"
                result.images[0].save(img_path, quality=95)

            except RuntimeError as e:
                if "out of memory" in str(e):
                    queue.put(f"GPU {gpu_id}: OOM generating {style}/{synset}! Skipping remaining")
                    torch.cuda.empty_cache()
                    return
                else:
                    raise

        # Clear GPU cache periodically
        if (i + 1) % 50 == 0:
            torch.cuda.empty_cache()
            queue.put(f"GPU {gpu_id}: {style}/{synset} - {i+1}/{num_to_generate}")

    queue.put(f"GPU {gpu_id}: ✅ Completed {style}/{synset} ({class_name}) - {num_to_generate} images")


def main():
    parser = argparse.ArgumentParser(description="Generate diverse synthetic data with 5 visual styles")
    parser.add_argument("--style", type=str, default=None, choices=list(STYLE_PROMPTS.keys()) + ['all'],
                       help="Visual style to generate (default: all)")
    parser.add_argument("--num_gpus", type=int, default=8,
                       help="Number of GPUs to use")
    parser.add_argument("--start_class", type=int, default=0,
                       help="Start class index (for distributed generation)")
    parser.add_argument("--end_class", type=int, default=None,
                       help="End class index (for distributed generation)")

    args = parser.parse_args()

    print("="*80)
    print("🎨 Diverse Synthetic Data Generation")
    print("="*80)

    # Load classes
    print("Loading classes...")
    all_classes = load_classes()

    # Handle class range
    if args.end_class is None:
        args.end_class = len(all_classes)

    classes_to_generate = all_classes[args.start_class:args.end_class]

    # Determine styles to generate
    if args.style is None or args.style == 'all':
        styles_to_generate = list(STYLE_PROMPTS.keys())
    else:
        styles_to_generate = [args.style]

    print(f"Total classes: {len(all_classes)}")
    print(f"Generating classes {args.start_class} to {args.end_class-1}: {len(classes_to_generate)} classes")
    print(f"Styles: {', '.join(styles_to_generate)}")
    print(f"Images per class per style: {IMAGES_PER_CLASS_PER_STYLE}")
    total_images = len(classes_to_generate) * len(styles_to_generate) * IMAGES_PER_CLASS_PER_STYLE
    print(f"Total images to generate: {total_images:,}")
    print(f"GPUs: {args.num_gpus}")
    print(f"Settings: {GENERATION_CONFIG['resolution']}×{GENERATION_CONFIG['resolution']}, "
          f"{GENERATION_CONFIG['num_inference_steps']} steps, "
          f"guidance={GENERATION_CONFIG['guidance_scale']}")
    print(f"Output: {OUTPUT_BASE}/{{style}}/{{class_id}}/")
    print("="*80)

    # Check GPUs
    if not torch.cuda.is_available():
        print("❌ ERROR: No GPU available!")
        return

    num_available = torch.cuda.device_count()
    if num_available < args.num_gpus:
        print(f"⚠️  WARNING: Only {num_available} GPUs available, using {num_available}")
        args.num_gpus = num_available

    print(f"\n✅ Using {args.num_gpus} GPUs:")
    for i in range(args.num_gpus):
        print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")

    # Create base output directory
    Path(OUTPUT_BASE).mkdir(parents=True, exist_ok=True)

    # Prepare task queue (all class-style combinations)
    task_queue = []
    for style in styles_to_generate:
        for class_data in classes_to_generate:
            task_queue.append({
                'style': style,
                'class_data': class_data
            })

    print(f"\n🎨 Starting generation for {len(task_queue)} tasks...")
    print(f"   ({len(classes_to_generate)} classes × {len(styles_to_generate)} styles)\n")

    # Time estimate (12 sec/image with guidance 2.0 on RTX 2080 Ti)
    time_per_image = 12.0  # seconds (lower guidance = slightly faster)
    images_per_task = IMAGES_PER_CLASS_PER_STYLE
    time_per_task = (images_per_task * time_per_image) / 60  # minutes
    estimated_time = (len(task_queue) / args.num_gpus) * time_per_task
    print(f"⏱️  Estimated time: ~{estimated_time:.1f} minutes (~{estimated_time/60:.1f} hours)\n")

    start_time = time.time()

    # Use multiprocessing with queue for status updates
    mp.set_start_method('spawn', force=True)
    manager = mp.Manager()
    status_queue = manager.Queue()

    # Process tasks in batches (num_gpus at a time)
    completed = 0
    total = len(task_queue)

    for batch_start in range(0, len(task_queue), args.num_gpus):
        batch = task_queue[batch_start:batch_start + args.num_gpus]
        processes = []

        for gpu_id, task in enumerate(batch):
            p = mp.Process(
                target=worker_generate_class_style,
                args=(gpu_id, task['class_data'], task['style'], args, status_queue)
            )
            p.start()
            processes.append(p)

        # Monitor progress
        while any(p.is_alive() for p in processes):
            while not status_queue.empty():
                msg = status_queue.get()
                print(f"  {msg}")
            time.sleep(1)

        # Wait for all to complete
        for p in processes:
            p.join()

        # Print any remaining messages
        while not status_queue.empty():
            msg = status_queue.get()
            print(f"  {msg}")

        completed += len(batch)
        print(f"\n📊 Progress: {completed}/{total} tasks completed ({completed*100//total}%)\n")

    total_time = time.time() - start_time

    # Count generated images per style
    print("\n" + "="*80)
    print("✅ Generation Complete!")
    print("="*80)

    total_generated = 0
    for style in styles_to_generate:
        style_dir = Path(OUTPUT_BASE) / style
        if style_dir.exists():
            count = sum(len(list(class_dir.glob('*.JPEG')))
                       for class_dir in style_dir.iterdir() if class_dir.is_dir())
            print(f"  {style:8s}: {count:,} images")
            total_generated += count

    print(f"\n  Total images: {total_generated:,}")
    print(f"  Total time: {total_time/60:.1f} minutes ({total_time/3600:.1f} hours)")
    if total_generated > 0:
        print(f"  Average time per image: {total_time/total_generated:.2f} seconds")
    print(f"  Output directory: {OUTPUT_BASE}")
    print("="*80)


if __name__ == "__main__":
    main()
