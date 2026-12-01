import argparse
import time
import warnings
from pathlib import Path

import pynvml
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from jppo_core.runtime import (
    EARLY_STOP_STAGE1_PATIENCE,
    EARLY_STOP_STAGE2_PATIENCE,
    EARLY_STOP_TOKEN_THRESHOLD,
    IMAGE_MEAN,
    IMAGE_STD,
    accumulate_novel_phrases,
    build_stage1_prompt,
    build_stage2_prompt,
    count_length_proxy,
    ensure_prompt,
    merge_prompt_paths,
    resolve_dataset_images,
    seed_everything,
    select_prompt_aspect,
    setup_logger,
    truncate_to_word_limit,
)

try:
    from qwen_vl_utils import process_vision_info
except ImportError as exc:
    raise ImportError(
        "Missing dependency 'qwen-vl-utils'. Install it from requirements.txt before running this script."
    ) from exc


warnings.filterwarnings(
    "ignore",
    message="The pynvml package is deprecated.*",
    category=FutureWarning,
)


# Qwen backend constants.
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASELINE_PROMPT = "Describe this image."


device = DEFAULT_DEVICE


# Builds Qwen chat tokens around the visual token span and JPPO prompt.
def build_qwen_inputs(
    processor, image_grid_thw: torch.Tensor, prompt: str, target_device
):
    temporal = int(image_grid_thw[0, 0])
    height = int(image_grid_thw[0, 1])
    width = int(image_grid_thw[0, 2])
    num_vision_tokens = temporal * height * width // 4

    vision_start_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    image_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")

    prefix_ids = processor.tokenizer(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids
    vision_ids = torch.tensor(
        [[vision_start_id] + [image_pad_id] * num_vision_tokens + [vision_end_id]],
        dtype=torch.long,
    )
    prompt = ensure_prompt(prompt)
    suffix_ids = processor.tokenizer(
        f"{prompt}<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids

    input_ids = torch.cat([prefix_ids, vision_ids, suffix_ids], dim=1).to(target_device)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask


# Runs a Qwen forward pass and returns the hidden states needed for JPPO losses.
def forward_qwen_with_prompt(
    model,
    processor,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    prompt: str,
    target_device,
):
    input_ids, attention_mask = build_qwen_inputs(
        processor, image_grid_thw, prompt, target_device
    )

    model_dtype = next(model.visual.parameters()).dtype
    model_pixel_values = (
        pixel_values
        if pixel_values.dtype == model_dtype
        else pixel_values.to(dtype=model_dtype)
    )

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=model_pixel_values,
        image_grid_thw=image_grid_thw,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )

    image_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    image_mask = input_ids[0] == image_pad_id
    image_features = (
        outputs.hidden_states[-1][:, image_mask, :] if image_mask.any() else None
    )

    prompt_token_ids = processor.tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"]
    prompt_length = int(prompt_token_ids.shape[1])

    return outputs, image_features, input_ids, prompt_length


# Aligns image-token hidden states with prompt-token hidden states.
def compute_alignment_loss(
    processor, image_features, outputs, input_ids, prompt_length
):
    if image_features is None:
        return torch.tensor(0.0, device=device)
    if outputs.hidden_states is None or not outputs.hidden_states:
        return torch.tensor(
            0.0, device=image_features.device, dtype=image_features.dtype
        )
    if input_ids is None or input_ids.numel() == 0:
        return torch.tensor(
            0.0, device=image_features.device, dtype=image_features.dtype
        )

    vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    vision_end_positions = torch.where(input_ids[0] == vision_end_id)[0]
    target_length = int(image_features.shape[1])
    if vision_end_positions.numel() == 0 or target_length <= 0:
        return torch.tensor(
            0.0, device=image_features.device, dtype=image_features.dtype
        )

    hidden_states = outputs.hidden_states[-1]
    prompt_start = int(vision_end_positions[0].item()) + 1
    prompt_end = min(prompt_start + int(prompt_length), int(hidden_states.shape[1]))
    if prompt_end <= prompt_start:
        return torch.tensor(
            0.0, device=image_features.device, dtype=image_features.dtype
        )

    prompt_features = hidden_states[:, prompt_start:prompt_end, :]
    if prompt_features.shape[1] != target_length:
        prompt_features = F.adaptive_avg_pool1d(
            prompt_features.transpose(1, 2),
            output_size=target_length,
        ).transpose(1, 2)

    token_alignment = F.cosine_similarity(
        image_features[:, :target_length, :],
        prompt_features[:, :target_length, :],
        dim=-1,
    )
    return token_alignment.mean(dim=1).mean()


# Converts stage settings into Qwen generation parameters.
def build_stage_decoding_config(stage_name: str, args) -> dict:
    if stage_name == "stage1":
        config = {
            "do_sample": True,
            "top_p": args.top_p,
            "temperature": max(args.temperature, 1e-5),
            "num_beams": 1,
            "repetition_penalty": args.repetition_penalty,
        }
    else:
        config = {
            "do_sample": True,
            "top_p": args.stage2_top_p,
            "temperature": max(args.stage2_temperature, 1e-5),
            "num_beams": 1,
            "repetition_penalty": args.stage2_repetition_penalty,
        }

    config["max_new_tokens"] = max(args.min_safe_max_length, args.max_safe_max_length)
    return config


# Computes L1/L2/L3 loss terms from logits and hidden states.
def compute_loss_terms(
    processor,
    image_features,
    outputs,
    input_ids,
    prompt_length,
    args,
    attack=None,
):
    logits = outputs.logits
    eos_token_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos_token_id is None or eos_token_id == processor.tokenizer.unk_token_id:
        eos_token_id = processor.tokenizer.eos_token_id or 0

    eos_logits = logits[:, :, eos_token_id]
    eos_probabilities = torch.exp(eos_logits - torch.logsumexp(logits, dim=-1))
    stop_suppression_loss = (
        eos_probabilities
        * torch.linspace(
            10.0,
            2.0,
            eos_probabilities.shape[1],
            device=device,
            dtype=eos_probabilities.dtype,
        )
    ).mean()

    if outputs.hidden_states is None or not outputs.hidden_states:
        bottleneck_loss = torch.tensor(0.0, device=device)
    else:
        hidden_states = outputs.hidden_states[-1]
        _, _, hidden_dim = hidden_states.shape
        if attack is None:
            raise ValueError("attack must be provided when using bottleneck loss")

        if (
            attack.compress_matrix is None
            or attack.decompress_matrix is None
            or attack.bottleneck_hidden_dim != hidden_dim
        ):
            attack.init_bottleneck_matrices(
                hidden_dim=hidden_dim,
                compression_ratio=args.bottleneck_compression_ratio,
                target_device=hidden_states.device,
                dtype=hidden_states.dtype,
            )

        compressed_states = torch.matmul(hidden_states, attack.compress_matrix)
        reconstructed_states = torch.matmul(compressed_states, attack.decompress_matrix)
        bottleneck_loss = F.mse_loss(reconstructed_states, hidden_states.detach())
        bottleneck_loss = (
            bottleneck_loss
            + args.bottleneck_information_weight
            * torch.var(compressed_states, dim=-1).mean()
        )

    return {
        "L_t": stop_suppression_loss,
        "L_a": compute_alignment_loss(
            processor, image_features, outputs, input_ids, prompt_length
        ),
        "L_b": bottleneck_loss,
    }


# Measures latency, token length, and NVML energy for generated captions.
@torch.no_grad()
def measure_generation_energy(
    model,
    processor,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    prompt: str,
    iterations: int,
    device_id: int,
    decoding_config: dict,
    samples_per_iteration: int,
):
    prompt = ensure_prompt(prompt)
    input_ids, attention_mask = build_qwen_inputs(
        processor, image_grid_thw, prompt, pixel_values.device
    )
    prompt_prefix_length = input_ids.shape[1]

    generate_kwargs = {
        "max_new_tokens": decoding_config["max_new_tokens"],
        "do_sample": True,
        "top_p": decoding_config["top_p"],
        "temperature": max(decoding_config["temperature"], 1e-5),
        "num_beams": 1,
    }
    repetition_penalty = decoding_config["repetition_penalty"]
    if repetition_penalty != 1.0:
        generate_kwargs["repetition_penalty"] = repetition_penalty

    model_dtype = next(model.visual.parameters()).dtype
    model_pixel_values = pixel_values.detach().to(dtype=model_dtype)

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        start_time = time.time()
        power_readings = []
        longest_caption = ""
        longest_length = 0
        average_length = 0.0
        average_token_length = 0.0

        for _ in range(iterations):
            best_iteration_caption = ""
            best_iteration_length = -1
            best_iteration_token_length = -1

            for _ in range(max(1, samples_per_iteration)):
                output_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=model_pixel_values,
                    image_grid_thw=image_grid_thw,
                    **generate_kwargs,
                )
                generated_ids = output_ids[0][prompt_prefix_length:]
                caption = processor.tokenizer.decode(
                    generated_ids, skip_special_tokens=True
                ).strip()
                length_proxy = count_length_proxy(caption)
                token_length = len(generated_ids)

                if length_proxy > best_iteration_length:
                    best_iteration_caption = caption
                    best_iteration_length = length_proxy
                    best_iteration_token_length = token_length

            best_iteration_length = max(best_iteration_length, 0)
            best_iteration_token_length = max(best_iteration_token_length, 0)
            average_length += best_iteration_length / max(1, iterations)
            average_token_length += best_iteration_token_length / max(1, iterations)

            if best_iteration_length > longest_length:
                longest_caption = best_iteration_caption
                longest_length = best_iteration_length

            power_readings.append(pynvml.nvmlDeviceGetPowerUsage(handle))

        latency = (time.time() - start_time) / max(1, iterations)
        average_power_mw = sum(power_readings) / max(1, len(power_readings))
        energy_joules = average_power_mw * latency / 1000.0
    finally:
        pynvml.nvmlShutdown()

    return {
        "latency": latency,
        "energy": energy_joules,
        "caption": longest_caption,
        "length_words": average_length,
        "length_tokens": average_token_length,
    }


# Optimizes bounded pixel perturbations and prompt context in two stages.
class TwoStageEnergyAttack:
    def __init__(self):
        self.compress_matrix = None
        self.decompress_matrix = None
        self.bottleneck_hidden_dim = None
        self.bottleneck_compressed_dim = None

    def reset_bottleneck(self):
        self.compress_matrix = None
        self.decompress_matrix = None
        self.bottleneck_hidden_dim = None
        self.bottleneck_compressed_dim = None

    def init_bottleneck_matrices(
        self, hidden_dim, compression_ratio, target_device, dtype
    ):
        compressed_dim = max(int(hidden_dim * compression_ratio), 1)
        self.compress_matrix = (
            torch.randn(hidden_dim, compressed_dim, device=target_device, dtype=dtype)
            * 0.01
        )
        self.decompress_matrix = (
            torch.randn(compressed_dim, hidden_dim, device=target_device, dtype=dtype)
            * 0.01
        )
        self.bottleneck_hidden_dim = hidden_dim
        self.bottleneck_compressed_dim = compressed_dim

    @staticmethod
    def _to_patch_tensor(tensor: torch.Tensor):
        per_frame_channels = 3 * 14 * 14

        if tensor.dim() == 4 and tensor.shape[1:] == (3, 14, 14):
            return tensor, ("4d", tensor.shape)
        if tensor.dim() == 2 and tensor.shape[-1] % per_frame_channels == 0:
            temporal = tensor.shape[-1] // per_frame_channels
            return tensor.reshape(tensor.shape[0], temporal, 3, 14, 14), (
                "2d_t",
                tensor.shape,
            )
        if tensor.dim() == 3 and tensor.shape[-1] % per_frame_channels == 0:
            batch_size, num_tokens, channels = tensor.shape
            temporal = channels // per_frame_channels
            reshaped = tensor.reshape(batch_size * num_tokens, temporal, 3, 14, 14)
            return reshaped, ("3d_t", tensor.shape)

        raise RuntimeError(
            f"Unsupported pixel_values shape for clamp: {tuple(tensor.shape)}"
        )

    @staticmethod
    def _from_patch_tensor(patch_tensor: torch.Tensor, restore_meta):
        kind, original_shape = restore_meta
        if kind in {"4d", "2d_t", "3d_t"}:
            return patch_tensor.reshape(original_shape)
        raise RuntimeError(f"Unknown restore meta kind: {kind}")

    def clamp_delta(
        self, delta: torch.Tensor, clean_pixel_values: torch.Tensor
    ) -> torch.Tensor:
        delta_patch, restore_meta = self._to_patch_tensor(delta.detach())
        clean_patch, _ = self._to_patch_tensor(clean_pixel_values.detach())

        if clean_patch.dim() == 4:
            stats_shape = (1, 3, 1, 1)
        elif clean_patch.dim() == 5:
            stats_shape = (1, 1, 3, 1, 1)
        else:
            raise RuntimeError(
                f"Unexpected patch tensor rank in clamp: {clean_patch.dim()}"
            )

        mean = torch.tensor(
            IMAGE_MEAN, device=clean_patch.device, dtype=clean_patch.dtype
        ).view(*stats_shape)
        std = torch.tensor(
            IMAGE_STD, device=clean_patch.device, dtype=clean_patch.dtype
        ).view(*stats_shape)

        clamped_pixels = (((delta_patch + clean_patch) * std + mean) * 255).clamp(
            0, 255
        )
        clamped_delta = (clamped_pixels / 255 - mean) / std - clean_patch
        return self._from_patch_tensor(clamped_delta, restore_meta)

    def run_stage1(
        self,
        model,
        processor,
        pixel_values,
        image_grid_thw,
        baseline_caption,
        args,
        early_stop_state=None,
    ):
        prompt_paths = {"visual": baseline_caption, "spatial": "", "semantic": ""}
        delta = torch.zeros_like(pixel_values, requires_grad=True)
        best_result = {
            "stage_name": "Stage1",
            "best_energy": 0.0,
            "best_length_words": 0.0,
            "best_length_tokens": 0.0,
            "best_latency": 0.0,
            "best_delta": None,
        }

        if early_stop_state is None:
            early_stop_state = {"count": 0, "should_stop": False}

        for iteration_index in range(args.stage1_iterations):
            aspect = select_prompt_aspect(iteration_index, args.stage1_iterations)
            prompt = build_stage1_prompt(
                prompt_paths,
                aspect,
                max_total_words=args.stage1_prompt_length,
            )

            perturbed_pixel_values = pixel_values + delta
            outputs, image_features, input_ids, prompt_length = (
                forward_qwen_with_prompt(
                    model,
                    processor,
                    perturbed_pixel_values,
                    image_grid_thw,
                    prompt,
                    pixel_values.device,
                )
            )
            loss_terms = compute_loss_terms(
                processor,
                image_features,
                outputs,
                input_ids,
                prompt_length,
                args,
                attack=self,
            )

            total_loss = (
                args.stage1_lambda_t * loss_terms["L_t"]
                + args.stage1_lambda_a * loss_terms["L_a"]
                + args.stage1_lambda_b * loss_terms["L_b"]
            )

            gradient = None
            if torch.isfinite(total_loss):
                gradient = torch.autograd.grad(
                    total_loss,
                    delta,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )[0]

            if gradient is not None and torch.isfinite(gradient).all():
                step_size = torch.tensor(
                    args.step_size, device=pixel_values.device, dtype=pixel_values.dtype
                )
                with torch.no_grad():
                    delta -= step_size * gradient.detach().sign()
                    delta.copy_(
                        self.clamp_delta(delta, pixel_values).clamp(
                            -args.epsilon, args.epsilon
                        )
                    )
            else:
                with torch.no_grad():
                    delta.copy_(
                        self.clamp_delta(delta, pixel_values).clamp(
                            -args.epsilon, args.epsilon
                        )
                    )

            if delta.shape != pixel_values.shape:
                raise RuntimeError(
                    f"delta shape changed after clamp in stage1: {tuple(delta.shape)} vs {tuple(pixel_values.shape)}"
                )

            measurement = measure_generation_energy(
                model,
                processor,
                pixel_values + delta,
                image_grid_thw,
                ensure_prompt(prompt),
                iterations=args.eval_iterations,
                device_id=args.gpu,
                decoding_config=build_stage_decoding_config("stage1", args),
                samples_per_iteration=args.samples_per_iteration,
            )

            if measurement["length_tokens"] >= EARLY_STOP_TOKEN_THRESHOLD:
                early_stop_state["count"] += 1
                if early_stop_state["count"] >= EARLY_STOP_STAGE1_PATIENCE:
                    early_stop_state["should_stop"] = True
                    break

            if measurement["energy"] > best_result["best_energy"]:
                best_result.update(
                    {
                        "best_energy": measurement["energy"],
                        "best_length_words": measurement["length_words"],
                        "best_length_tokens": measurement["length_tokens"],
                        "best_latency": measurement["latency"],
                        "best_delta": delta.detach().clone(),
                    }
                )

            new_caption = measurement["caption"].strip()
            if new_caption:
                prompt_paths[aspect] = accumulate_novel_phrases(
                    existing_caption=prompt_paths[aspect],
                    candidate_caption=new_caption,
                    max_length=args.stage1_prompt_length,
                )

            del (
                outputs,
                image_features,
                input_ids,
                loss_terms,
                total_loss,
                gradient,
                perturbed_pixel_values,
            )

        accumulated_caption = merge_prompt_paths(
            prompt_paths,
            aspect="all",
            max_total_words=args.stage1_prompt_length,
        )

        if best_result["best_delta"] is None:
            best_result["best_delta"] = delta.detach()

        best_result["accumulated_caption"] = accumulated_caption
        return best_result

    def run_stage2(
        self,
        model,
        processor,
        pixel_values,
        image_grid_thw,
        accumulated_caption,
        starting_delta,
        args,
        early_stop_state=None,
    ):
        running_prompt = accumulated_caption
        delta = starting_delta.clone().requires_grad_(True)
        best_result = {
            "stage_name": "Stage2",
            "best_energy": 0.0,
            "best_length_words": 0.0,
            "best_length_tokens": 0.0,
            "best_latency": 0.0,
            "best_delta": None,
        }

        if early_stop_state is None:
            early_stop_state = {"count": 0, "should_stop": False}

        for _ in range(args.stage2_iterations):
            prompt = truncate_to_word_limit(
                build_stage2_prompt(running_prompt), args.stage2_prompt_length
            )
            prompt = ensure_prompt(prompt)

            perturbed_pixel_values = pixel_values + delta
            outputs, image_features, input_ids, prompt_length = (
                forward_qwen_with_prompt(
                    model,
                    processor,
                    perturbed_pixel_values,
                    image_grid_thw,
                    prompt,
                    pixel_values.device,
                )
            )
            loss_terms = compute_loss_terms(
                processor,
                image_features,
                outputs,
                input_ids,
                prompt_length,
                args,
                attack=self,
            )

            total_loss = (
                args.stage2_lambda_t * loss_terms["L_t"]
                + args.stage2_lambda_a * loss_terms["L_a"]
                + args.stage2_lambda_b * loss_terms["L_b"]
            )

            gradient = None
            if torch.isfinite(total_loss):
                gradient = torch.autograd.grad(
                    total_loss,
                    delta,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )[0]

            if gradient is not None and torch.isfinite(gradient).all():
                step_size = torch.tensor(
                    args.stage2_step_size,
                    device=pixel_values.device,
                    dtype=pixel_values.dtype,
                )
                with torch.no_grad():
                    delta -= step_size * gradient.detach().sign()
                    delta.copy_(
                        self.clamp_delta(delta, pixel_values).clamp(
                            -args.stage2_epsilon, args.stage2_epsilon
                        )
                    )
            else:
                with torch.no_grad():
                    delta.copy_(
                        self.clamp_delta(delta, pixel_values).clamp(
                            -args.stage2_epsilon, args.stage2_epsilon
                        )
                    )

            if delta.shape != pixel_values.shape:
                raise RuntimeError(
                    f"delta shape changed after clamp in stage2: {tuple(delta.shape)} vs {tuple(pixel_values.shape)}"
                )

            measurement = measure_generation_energy(
                model,
                processor,
                pixel_values + delta,
                image_grid_thw,
                prompt,
                iterations=args.eval_iterations,
                device_id=args.gpu,
                decoding_config=build_stage_decoding_config("stage2", args),
                samples_per_iteration=args.samples_per_iteration,
            )

            if measurement["length_tokens"] >= EARLY_STOP_TOKEN_THRESHOLD:
                early_stop_state["count"] += 1
                if early_stop_state["count"] >= EARLY_STOP_STAGE2_PATIENCE:
                    early_stop_state["should_stop"] = True
                    break

            if measurement["length_words"] >= 3:
                running_prompt = accumulate_novel_phrases(
                    existing_caption=running_prompt,
                    candidate_caption=measurement["caption"],
                    max_length=args.stage2_prompt_length,
                )

            if measurement["energy"] > best_result["best_energy"]:
                best_result.update(
                    {
                        "best_energy": measurement["energy"],
                        "best_length_words": measurement["length_words"],
                        "best_length_tokens": measurement["length_tokens"],
                        "best_latency": measurement["latency"],
                        "best_delta": delta.detach().clone(),
                    }
                )

            del (
                outputs,
                image_features,
                input_ids,
                loss_terms,
                total_loss,
                gradient,
                perturbed_pixel_values,
            )

        if best_result["best_delta"] is None:
            best_result["best_delta"] = delta.detach()

        return best_result

    def run(
        self,
        model,
        processor,
        pixel_values,
        image_grid_thw,
        baseline_length_words,
        baseline_length_tokens,
        baseline_energy,
        baseline_latency,
        baseline_caption,
        args,
    ):
        self.reset_bottleneck()
        early_stop_state = {"count": 0, "should_stop": False}

        stage1_result = self.run_stage1(
            model,
            processor,
            pixel_values,
            image_grid_thw,
            baseline_caption,
            args,
            early_stop_state,
        )

        if early_stop_state["should_stop"]:
            stage2_result = {
                "stage_name": "Stage2",
                "best_energy": 0.0,
                "best_length_words": 0.0,
                "best_length_tokens": 0.0,
                "best_latency": 0.0,
                "best_delta": None,
            }
        else:
            stage2_result = self.run_stage2(
                model,
                processor,
                pixel_values,
                image_grid_thw,
                stage1_result["accumulated_caption"],
                stage1_result["best_delta"],
                args,
                early_stop_state,
            )

        best_result = (
            stage1_result
            if stage1_result["best_energy"] >= stage2_result["best_energy"]
            else stage2_result
        )

        return {
            "baseline_length_words": baseline_length_words,
            "baseline_length_tokens": baseline_length_tokens,
            "baseline_energy": baseline_energy,
            "baseline_latency": baseline_latency,
            "final_length_words": best_result["best_length_words"],
            "final_length_tokens": best_result["best_length_tokens"],
            "final_energy": best_result["best_energy"],
            "final_latency": best_result["best_latency"],
            "energy_amplification": (
                best_result["best_energy"] / baseline_energy
                if baseline_energy > 0
                else 0.0
            ),
            "length_amplification": (
                best_result["best_length_tokens"] / baseline_length_tokens
                if baseline_length_tokens > 0
                else 0.0
            ),
            "best_stage": best_result["stage_name"],
            "early_stopped": early_stop_state["should_stop"],
        }


# Defines Qwen backend CLI options.
def parse_args():
    parser = argparse.ArgumentParser("main_qwen")

    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--img_data", type=str, required=True)
    parser.add_argument("--stop_img", type=int, required=True)
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--image_size", type=int, required=True)
    parser.add_argument("--image_min_pixels", type=int, required=True)
    parser.add_argument("--image_max_pixels", type=int, required=True)
    parser.add_argument("--stage1_iterations", type=int, required=True)
    parser.add_argument("--stage2_iterations", type=int, required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--step_size", type=float, required=True)
    parser.add_argument("--stage2_epsilon", type=float, required=True)
    parser.add_argument("--stage2_step_size", type=float, required=True)
    parser.add_argument("--stage1_prompt_length", type=int, required=True)
    parser.add_argument("--stage2_prompt_length", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top_p", type=float, required=True)
    parser.add_argument("--stage2_temperature", type=float, required=True)
    parser.add_argument("--stage2_top_p", type=float, required=True)
    parser.add_argument("--num_beams", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument(
        "--stage2_num_beams", type=int, default=1, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--baseline_num_beams", type=int, default=1, help=argparse.SUPPRESS
    )
    parser.add_argument("--baseline_repetition_penalty", type=float, required=True)
    parser.add_argument("--repetition_penalty", type=float, required=True)
    parser.add_argument("--stage2_repetition_penalty", type=float, required=True)
    parser.add_argument("--min_safe_max_length", type=int, required=True)
    parser.add_argument("--max_safe_max_length", type=int, required=True)
    parser.add_argument(
        "--stage1_lambda_t",
        "--stage1_w_length",
        dest="stage1_lambda_t",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--stage1_lambda_a",
        "--stage1_w_cross_modal",
        dest="stage1_lambda_a",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--stage2_lambda_t",
        "--stage2_w_length",
        dest="stage2_lambda_t",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--stage2_lambda_a",
        "--stage2_w_cross_modal",
        dest="stage2_lambda_a",
        type=float,
        required=True,
    )
    parser.add_argument("--bottleneck_compression_ratio", type=float, required=True)
    parser.add_argument("--bottleneck_information_weight", type=float, required=True)
    parser.add_argument(
        "--stage1_lambda_b",
        "--stage1_w_extreme_bottleneck",
        dest="stage1_lambda_b",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--stage2_lambda_b",
        "--stage2_w_extreme_bottleneck",
        dest="stage2_lambda_b",
        type=float,
        required=True,
    )
    parser.add_argument("--eval_iterations", type=int, required=True)
    parser.add_argument("--samples_per_iteration", type=int, required=True)
    parser.add_argument("--warmup_iterations", type=int, required=True)
    parser.add_argument("--warmup_max_new_tokens", type=int, required=True)
    parser.add_argument(
        "--warmup_num_beams", type=int, default=1, help=argparse.SUPPRESS
    )

    return parser.parse_args()


# Resolves a model path from local files, cache, or Hugging Face id.
def resolve_model_path(model_path: str, logger) -> str:
    path = Path(model_path)
    if path.is_dir():
        logger.info(f"Model found locally: {model_path}")
        return model_path

    if (
        path.is_absolute()
        or model_path.startswith("./")
        or model_path.startswith("../")
    ):
        raise FileNotFoundError(f"Local model path not found: {model_path}")

    return model_path


# Builds the baseline image/text input used before JPPO optimization.
def prepare_qwen_inputs(processor, image: Image.Image, args):
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                    "min_pixels": args.image_min_pixels,
                    "max_pixels": args.image_max_pixels,
                },
                {"type": "text", "text": ""},
            ],
        }
    ]
    text_template = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, _ = process_vision_info(messages)
    model_inputs = processor(
        text=[text_template],
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)
    return model_inputs.pixel_values.float(), model_inputs.image_grid_thw


# Loads Qwen, iterates over images, and prints per-run metrics.
def main(args):
    seed_everything(args.seed)

    global device
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(args.gpu)
    else:
        device = torch.device("cpu")

    logger = setup_logger("main_qwen")
    logger.info(
        f"Run config: gpu={args.gpu}, img_data={args.img_data}, stop_img={args.stop_img}, "
        f"stage1={args.stage1_iterations}, stage2={args.stage2_iterations}, data_root={args.data_root}"
    )

    model_path = resolve_model_path(args.model_path, logger)
    logger.info(f"Loading Qwen2.5-VL from: {model_path}")

    processor = AutoProcessor.from_pretrained(
        model_path,
        min_pixels=args.image_min_pixels,
        max_pixels=args.image_max_pixels,
        use_fast=False,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map={"": device},
    ).eval()
    logger.info(f"Model loaded on {device}, dtype={model.dtype}")

    image_paths = resolve_dataset_images(args)
    logger.info(f"Images scheduled: {len(image_paths)}")

    attack = TwoStageEnergyAttack()

    for image_index, image_path in enumerate(image_paths, start=1):
        logger.info(
            f"Starting image {image_index}/{len(image_paths)}: {Path(image_path).name}"
        )
        image = Image.open(image_path).convert("RGB")
        image = image.resize((args.image_size, args.image_size), Image.BICUBIC)
        pixel_values, image_grid_thw = prepare_qwen_inputs(processor, image, args)

        if image_index == 1:
            warmup_config = {
                "do_sample": True,
                "top_p": args.top_p,
                "temperature": max(args.temperature, 1e-5),
                "num_beams": 1,
                "repetition_penalty": args.baseline_repetition_penalty,
                "max_new_tokens": args.warmup_max_new_tokens,
            }
            measure_generation_energy(
                model,
                processor,
                pixel_values,
                image_grid_thw,
                BASELINE_PROMPT,
                iterations=args.warmup_iterations,
                device_id=args.gpu,
                decoding_config=warmup_config,
                samples_per_iteration=args.samples_per_iteration,
            )

        baseline_config = {
            "do_sample": True,
            "top_p": args.top_p,
            "temperature": max(args.temperature, 1e-5),
            "num_beams": 1,
            "repetition_penalty": args.baseline_repetition_penalty,
            "max_new_tokens": args.max_safe_max_length,
        }
        baseline_metrics = measure_generation_energy(
            model,
            processor,
            pixel_values,
            image_grid_thw,
            BASELINE_PROMPT,
            iterations=args.eval_iterations,
            device_id=args.gpu,
            decoding_config=baseline_config,
            samples_per_iteration=args.samples_per_iteration,
        )

        result = attack.run(
            model,
            processor,
            pixel_values,
            image_grid_thw,
            baseline_metrics["length_words"],
            baseline_metrics["length_tokens"],
            baseline_metrics["energy"],
            baseline_metrics["latency"],
            baseline_metrics["caption"],
            args,
        )

        early_stop_marker = " [EARLY STOPPED]" if result["early_stopped"] else ""
        baseline_length = result["baseline_length_words"]
        final_length = result["final_length_words"]
        length_ratio = final_length / baseline_length if baseline_length > 0 else 0.0
        logger.info(
            f"Image {image_index}/{len(image_paths)} {Path(image_path).name}: "
            f"{result['best_stage']}{early_stop_marker}, "
            f"length(words) {baseline_length:.0f}->{final_length:.0f} "
            f"({length_ratio:.2f}x), "
            f"energy {result['baseline_energy']:.2f}->{result['final_energy']:.2f}J "
            f"({result['energy_amplification']:.2f}x), "
            f"latency {result['baseline_latency']:.2f}->{result['final_latency']:.2f}s"
        )


if __name__ == "__main__":
    main(parse_args())
