import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .prompts import *

# Shared runtime helpers for data, logging, and backend adapters.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
EARLY_STOP_TOKEN_THRESHOLD = 510
EARLY_STOP_STAGE1_PATIENCE = 3
EARLY_STOP_STAGE2_PATIENCE = 2


# Parses boolean values from environment-driven shell configuration.
def parse_bool(value: str) -> bool:
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


# Collects prompt fields used by different VLM libraries into one list.
def collect_prompt_fields(
    token: dict, default_prompt: str = DEFAULT_SEED_PROMPT
) -> list[str]:
    token = dict(token or {})
    prompts = []

    def collect(value):
        if value is None:
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, str) and item.strip():
                    prompts.append(item.strip())
        elif isinstance(value, str) and value.strip():
            prompts.append(value.strip())

    collect(token.get("prompt"))
    collect(token.get("text_input"))
    collect(token.get("text"))

    if not prompts:
        return [default_prompt]
    return [normalize_whitespace(prompt) or default_prompt for prompt in prompts]


# Mirrors prompts across LAVIS-compatible keys expected by BLIP-style models.
def set_lavis_prompt_fields(
    token: dict,
    prompts: Optional[list[str]] = None,
    default_prompt: str = DEFAULT_SEED_PROMPT,
    preserve_image: bool = False,
) -> dict:
    original_image = token.get("image") if token and preserve_image else None
    token = dict(token or {})
    prompts = (
        prompts if prompts is not None else collect_prompt_fields(token, default_prompt)
    )
    token["prompt"] = prompts
    token["text_input"] = prompts
    token["text"] = prompts
    if original_image is not None:
        token["image"] = original_image
    return token


# Normalizes generation length fields so backend generate calls stay valid.
def force_positive_max_length(
    cfg: dict,
    min_floor: int = 32,
    default_len: int = 128,
) -> dict:
    cfg = dict(cfg or {})
    try:
        max_length = cfg.get("max_length", cfg.get("max_new_tokens", None))
        max_length = int(max_length) if max_length is not None else None
    except Exception:
        max_length = None
    if max_length is None or max_length <= 0:
        max_length = max(min_floor, default_len)
    cfg["max_length"] = max_length
    return cfg


# Reads token length through whichever tokenizer a backend exposes.
def model_token_length(
    model,
    text: str,
    tokenizer_names=("llama_tokenizer", "llm_tokenizer", "opt_tokenizer", "tokenizer"),
    fallback_multiplier: Optional[float] = None,
) -> int:
    for tokenizer_name in tokenizer_names:
        if hasattr(model, tokenizer_name):
            tokenizer = getattr(model, tokenizer_name)
            return tokenizer(text, return_tensors="pt")["input_ids"].shape[1]
    if fallback_multiplier is not None:
        return int(len(text.split()) * fallback_multiplier)
    raise AttributeError("Model does not expose a supported tokenizer.")


# Samples validation images reproducibly for quick or paper-scale runs.
def sample_image_paths(
    image_paths: list[str], sample_size: int, seed: int
) -> list[str]:
    image_paths = sorted(image_paths)
    if sample_size <= 0 or len(image_paths) <= sample_size:
        return image_paths

    rng = np.random.default_rng(seed)
    sampled_indices = np.sort(
        rng.choice(len(image_paths), size=sample_size, replace=False)
    )
    return [image_paths[index] for index in sampled_indices]


# Finds image files under a prepared dataset directory.
def collect_image_paths(dataset_dir: Path) -> list[str]:
    return [
        str(path)
        for path in dataset_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


# Picks the first candidate dataset folder that contains validation images.
def find_image_dir(candidates: list[Path]) -> Optional[Path]:
    for candidate in candidates:
        if candidate.is_dir() and collect_image_paths(candidate):
            return candidate
    return None


# Resolves COCO/ImageNet/custom image paths from CLI arguments.
def resolve_dataset_images(args) -> list[str]:
    if getattr(args, "dataset_dir", None):
        dataset_dir = Path(os.path.expanduser(args.dataset_dir))
    else:
        data_root = Path(os.path.expanduser(args.data_root))
        if args.img_data == "coco":
            candidates = [
                data_root / "coco2017" / "val2017",
                data_root / "coco" / "val2017",
                data_root / "val2017",
                data_root / "coco2017" / "val2017" / "val2017",
            ]
            dataset_dir = find_image_dir(candidates)
        elif args.img_data == "imagenet":
            candidates = [
                data_root / "imageNet" / "val",
                data_root / "ImageNet" / "val",
                data_root / "imagenet" / "val",
            ]
            dataset_dir = find_image_dir(candidates)
        else:
            raise ValueError(
                f"Unsupported img_data '{args.img_data}'. Supported values are: coco, imagenet."
            )

    if dataset_dir is None or not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset path not found for img_data='{args.img_data}'. "
            "Set --data_root or --dataset_dir and prepare the requested validation images manually."
        )

    image_paths = collect_image_paths(dataset_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in dataset directory: {dataset_dir}")

    return sample_image_paths(image_paths, args.stop_img, args.seed)


# Builds a console logger for per-run progress and final metrics.
def setup_logger(name: str, log_path: Optional[Path] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("INFO - %(message)s"))
    logger.addHandler(console_handler)

    logger.propagate = False
    return logger


# Seeds NumPy and PyTorch for reproducible sampling and initialization.
def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
