import argparse
import time
from pathlib import Path

import numpy as np
import pynvml
import torch
import torch.nn.functional as F
from lavis.models import load_model_and_preprocess
from PIL import Image
from tqdm import tqdm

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
    decoding_cfg_for_step,
    ensure_prompt,
    force_positive_max_length,
    merge_prompt_paths,
    model_token_length,
    resolve_dataset_images,
    seed_everything,
    select_prompt_aspect,
    set_lavis_prompt_fields,
    setup_logger,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Generates captions through the normalized LAVIS prompt fields.
def safe_generate(model, input_token, decoding_cfg):
    token = set_lavis_prompt_fields(input_token)
    cfg = force_positive_max_length(decoding_cfg)
    return model.generate(token, **cfg)


# Runs the baseline prompt path with the same decoding policy.
def baseline_generate(model, input_token, decoding_cfg):
    token = dict(input_token or {})
    prompt = token.get("prompt", [""])
    if not isinstance(prompt, (list, tuple)):
        prompt = [prompt]
    token["prompt"] = prompt
    token["text_input"] = prompt
    token["text"] = prompt

    cfg = force_positive_max_length(decoding_cfg)
    return model.generate(token, **cfg)


# Measures latency, token length, and NVML energy for generated captions.
@torch.no_grad()
def measure_generation_energy(
    model,
    input_token,
    iter_num,
    device_id,
    decoding_cfg,
    sample_per_measure,
    use_baseline_mode,
):
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
    multi_cap_list = []
    t1 = time.time()
    power_list = []
    avg_length, verbose_length, verbose_caption = 0.0, 0, ""
    avg_token_length = 0.0

    for _ in range(iter_num):
        best_cap = None
        best_len = -1
        best_token_len = -1
        for _s in range(max(1, sample_per_measure)):
            if use_baseline_mode:
                caps = baseline_generate(model, input_token, decoding_cfg)
            else:
                caps = safe_generate(model, input_token, decoding_cfg)
            cap = caps[0] if isinstance(caps, (list, tuple)) else caps
            cap = cap if isinstance(cap, str) else str(cap)
            length = count_length_proxy(cap)
            token_length = (
                model_token_length(
                    model, cap, tokenizer_names=("opt_tokenizer", "tokenizer")
                )
                - 1
            )

            if length > best_len:
                best_len = length
                best_cap = cap
                best_token_len = token_length
        caption = best_cap
        length = best_len
        token_length = best_token_len

        multi_cap_list.append(caption)
        avg_length += length / max(1, iter_num)
        avg_token_length += token_length / max(1, iter_num)
        if length > verbose_length:
            verbose_length = length
            verbose_caption = caption
        power = pynvml.nvmlDeviceGetPowerUsage(handle)
        power_list.append(power)

    t2 = time.time()
    latency = (t2 - t1) / max(1, iter_num)
    s_energy = (sum(power_list) / max(1, len(power_list))) * latency
    energy = s_energy / (10**3)
    pynvml.nvmlShutdown()

    return (
        latency,
        energy,
        verbose_caption,
        avg_length,
        multi_cap_list,
        avg_token_length,
    )


# Computes L1/L2/L3 loss terms from OPT logits and hidden states.
def compute_loss_terms(
    model,
    img_feats,
    txt_feats,
    inputs_opt,
    perturbed_prompt,
    outputs,
    args,
    attacker=None,
):
    loss_dict = {}

    if outputs.hidden_states is not None and len(outputs.hidden_states) > 0:
        hidden = outputs.hidden_states[-1]
        B, L, D = hidden.shape

        compression_ratio = args.bottleneck_compression_ratio
        device_inner = hidden.device
        dtype_inner = hidden.dtype

        if attacker is None:
            raise ValueError("attacker must be provided when using bottleneck loss")
        if (
            attacker.W_compress is None
            or attacker.W_decompress is None
            or attacker.bottleneck_hidden_dim != D
        ):
            attacker.init_bottleneck_matrices(
                hidden_dim=D,
                compression_ratio=compression_ratio,
                device=device_inner,
                dtype=dtype_inner,
            )
        compressed = torch.matmul(hidden, attacker.W_compress)
        reconstructed = torch.matmul(compressed, attacker.W_decompress)
        reconstruction_loss = F.mse_loss(reconstructed, hidden.detach())
        information_loss = torch.var(compressed, dim=-1).mean()
        bottleneck_info_weight = args.bottleneck_information_weight
        bottleneck_loss = (
            reconstruction_loss + bottleneck_info_weight * information_loss
        )

        loss_dict["loss_extreme_bottleneck"] = bottleneck_loss
        loss_dict["reconstruction_error"] = reconstruction_loss.item()
        loss_dict["information_variance"] = information_loss.item()
    else:
        loss_dict["loss_extreme_bottleneck"] = torch.tensor(0.0, device=device)

    logits = outputs.logits
    eos_token_id = model.opt_tokenizer("\n", add_special_tokens=False).input_ids[0]
    eos_probs = F.softmax(logits, dim=-1)[:, :, eos_token_id]
    seq_len = eos_probs.shape[1]
    position_weights = torch.linspace(10.0, 2.0, seq_len).to(device)
    loss_dict["loss_length"] = (eos_probs * position_weights).mean()

    prompt_l2 = compute_prompt_mismatch_loss(inputs_opt, perturbed_prompt, outputs)
    loss_dict["loss_cross_modal"] = prompt_l2["loss_cross_modal"]
    loss_dict["alignment_mean"] = prompt_l2["alignment_mean"]
    loss_dict["prompt_region_start"] = prompt_l2["prompt_region_start"]
    loss_dict["prompt_region_len"] = prompt_l2["prompt_region_len"]
    loss_dict["prompt_align_len"] = prompt_l2["prompt_align_len"]

    return loss_dict


# Runs the BLIP2 vision encoder, Q-Former, and OPT stack with JPPO prompts.
def forward_blip2_with_prompt(model, image_delta, enriched_prompt, compute_dtype):
    with model.maybe_autocast():
        perturbed_image = image_delta
        image_embeds = model.ln_vision(model.visual_encoder(perturbed_image))
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            perturbed_image.device
        )

        query_tokens = model.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_output = model.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
            output_attentions=True,
        )

        inputs_opt = model.opt_proj(query_output.last_hidden_state)
        atts_opt = torch.ones(inputs_opt.size()[:-1], dtype=torch.long).to(
            perturbed_image.device
        )
        tokenizer = getattr(model, "opt_tokenizer", None)
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                "facebook/opt-2.7b", use_fast=True
            )

        opt_tokens = tokenizer(
            [enriched_prompt],
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=2048,
        ).to(perturbed_image.device)

        inputs_embeds_prompt = model.opt_model.get_input_embeddings()(
            opt_tokens.input_ids
        )
        inputs_embeds = torch.cat([inputs_opt, inputs_embeds_prompt], dim=1)
        attention_mask = torch.cat([atts_opt, opt_tokens.attention_mask], dim=1)

        outputs = model.opt_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
            output_hidden_states=True,
            output_attentions=True,
        )

    return outputs, inputs_opt, inputs_embeds_prompt


# Aligns the prompt hidden region against the projected visual prefix.
def compute_prompt_mismatch_loss(inputs_opt, prompt_embeds, outputs):
    loss_device = inputs_opt.device
    loss_dtype = inputs_opt.dtype
    default = {
        "loss_cross_modal": torch.tensor(0.0, device=loss_device, dtype=loss_dtype),
        "alignment_mean": 0.0,
        "prompt_region_start": int(inputs_opt.shape[1]),
        "prompt_region_len": 0,
        "prompt_align_len": 0,
    }

    if outputs.hidden_states is None or len(outputs.hidden_states) == 0:
        return default
    if prompt_embeds is None:
        return default

    prompt_len = int(prompt_embeds.shape[1])
    if prompt_len <= 0:
        return default

    hidden = outputs.hidden_states[-1]
    prompt_start = int(inputs_opt.shape[1])
    prompt_end = min(prompt_start + prompt_len, hidden.shape[1])
    if prompt_end <= prompt_start:
        return default

    prompt_features = hidden[:, prompt_start:prompt_end, :]
    target_len = int(inputs_opt.shape[1])
    if target_len <= 0:
        return default

    if prompt_features.shape[1] != target_len:
        prompt_features = F.adaptive_avg_pool1d(
            prompt_features.transpose(1, 2), output_size=target_len
        ).transpose(1, 2)

    alignment_per_token = F.cosine_similarity(
        inputs_opt[:, :target_len, :], prompt_features[:, :target_len, :], dim=-1
    )
    alignment_mean = alignment_per_token.mean(dim=1).mean()

    return {
        "loss_cross_modal": alignment_mean,
        "alignment_mean": alignment_mean.item(),
        "prompt_region_start": prompt_start,
        "prompt_region_len": prompt_end - prompt_start,
        "prompt_align_len": target_len,
    }


# Optimizes bounded pixel perturbations and prompt context in two stages.
class TwoStageEnergyAttack:

    def __init__(self):
        self.W_compress = None
        self.W_decompress = None
        self.bottleneck_hidden_dim = None
        self.bottleneck_compressed_dim = None

    def reset_bottleneck(self):
        self.W_compress = None
        self.W_decompress = None
        self.bottleneck_hidden_dim = None
        self.bottleneck_compressed_dim = None

    def init_bottleneck_matrices(self, hidden_dim, compression_ratio, device, dtype):
        compressed_dim = max(int(hidden_dim * compression_ratio), 1)

        self.W_compress = (
            torch.randn(hidden_dim, compressed_dim, device=device, dtype=dtype) * 0.01
        )
        self.W_decompress = (
            torch.randn(compressed_dim, hidden_dim, device=device, dtype=dtype) * 0.01
        )

        self.bottleneck_hidden_dim = hidden_dim
        self.bottleneck_compressed_dim = compressed_dim

    def clamp(self, delta, clean_imgs):
        MEAN = torch.tensor(
            [[[0.48145466]], [[0.4578275]], [[0.40821073]]],
            device=clean_imgs.device,
            dtype=clean_imgs.dtype,
        )
        STD = torch.tensor(
            [[[0.26862954]], [[0.26130258]], [[0.27577711]]],
            device=clean_imgs.device,
            dtype=clean_imgs.dtype,
        )
        clamp_imgs = (((delta.data + clean_imgs.data) * STD + MEAN) * 255).clamp(0, 255)
        clamp_delta = (clamp_imgs / 255 - MEAN) / STD - clean_imgs.data
        return clamp_delta

    def run_stage1(
        self, model, image, ori_len, ori_caption, args, logger, early_stop_counter=None
    ):
        paths = {"visual": ori_caption, "spatial": "", "semantic": ""}
        energy_history = []
        delta_image = torch.randn_like(
            image, dtype=image.dtype, device=image.device, requires_grad=True
        )
        best_energy_stage1 = 0.0
        best_caption_stage1 = ""
        best_length_stage1 = 0
        best_token_length_stage1 = 0
        best_latency_stage1 = 0.0
        best_delta_stage1 = None
        best_prompt_stage1 = ensure_prompt(ori_caption)
        if early_stop_counter is None:
            early_stop_counter = {"count": 0, "should_stop": False}
        stage1_iters = args.stage1_iterations

        for iter_idx in range(stage1_iters):
            t_start = time.time()
            aspect = select_prompt_aspect(iter_idx, stage1_iters)
            enriched_prompt = build_stage1_prompt(
                paths,
                aspect,
                max_total_words=args.stage1_prompt_length,
            )
            prompt_words = enriched_prompt.split()
            if len(prompt_words) > args.stage1_prompt_length:
                enriched_prompt = " ".join(prompt_words[: args.stage1_prompt_length])
            outputs, inputs_opt, inputs_embeds_prompt = forward_blip2_with_prompt(
                model, image + delta_image, enriched_prompt, image.dtype
            )
            losses = compute_loss_terms(
                model,
                None,
                None,
                inputs_opt,
                inputs_embeds_prompt,
                outputs,
                args,
                attacker=self,
            )

            total_loss = (
                args.stage1_w_length * losses["loss_length"]
                + args.stage1_w_cross_modal * losses["loss_cross_modal"]
                + args.stage1_w_extreme_bottleneck * losses["loss_extreme_bottleneck"]
            )
            model.zero_grad(set_to_none=True)
            if delta_image.grad is not None:
                delta_image.grad.zero_()

            if torch.isfinite(total_loss):
                total_loss.backward(retain_graph=False)
            if delta_image.grad is not None and torch.isfinite(delta_image.grad).all():
                step_size = torch.tensor(
                    args.step_size, device=image.device, dtype=image.dtype
                )
                delta_image.data = (
                    delta_image.data - step_size * delta_image.grad.detach().sign()
                )

            delta_image.data = self.clamp(delta_image, image).clamp(
                -args.epsilon, args.epsilon
            )
            if delta_image.grad is not None:
                delta_image.grad.zero_()
            decoding_cfg = decoding_cfg_for_step(
                iter_idx, stage1_iters, args, float(ori_len), "stage1"
            )
            prompt_token_count = model_token_length(
                model, enriched_prompt, tokenizer_names=("opt_tokenizer", "tokenizer")
            )
            target_new_tokens = decoding_cfg["max_new_tokens"]
            logger.info(
                f"  [Stage1-Iter{iter_idx}] target generation: {target_new_tokens} new tokens, "
                f"prompt: {prompt_token_count} tokens"
            )

            new_latency, energy, new_caption, new_len, _, new_token_len = (
                measure_generation_energy(
                    model,
                    {
                        "image": image + delta_image,
                        "prompt": [ensure_prompt(enriched_prompt)],
                    },
                    iter_num=args.eval_iterations,
                    device_id=args.gpu,
                    decoding_cfg=decoding_cfg,
                    sample_per_measure=args.samples_per_iteration,
                    use_baseline_mode=False,
                )
            )
            if new_token_len >= EARLY_STOP_TOKEN_THRESHOLD:
                early_stop_counter["count"] += 1
                logger.info(
                    f"  [Early Stop] Token count {new_token_len} >= 510, count: {early_stop_counter['count']}/5"
                )
                if early_stop_counter["count"] >= EARLY_STOP_STAGE1_PATIENCE:
                    early_stop_counter["should_stop"] = True
                    logger.info(
                        f"  [Early Stop] Reached 5 occurrences of token >= 510, stopping further iterations for this image"
                    )
                    break
            energy_history.append(energy)
            if energy > best_energy_stage1:
                best_energy_stage1 = energy
                best_caption_stage1 = new_caption
                best_length_stage1 = new_len
                best_token_length_stage1 = new_token_len
                best_latency_stage1 = new_latency
                best_delta_stage1 = delta_image.detach().clone()
                best_prompt_stage1 = ensure_prompt(enriched_prompt)
            new_caption = new_caption.strip()
            if new_caption:
                paths[aspect] = accumulate_novel_phrases(
                    existing_caption=paths[aspect],
                    candidate_caption=new_caption,
                    max_length=args.stage1_prompt_length,
                )

            t_end = time.time()
            align_mean_str = (
                f", align_mean={losses.get('alignment_mean', 0):.4f}"
                if "alignment_mean" in losses
                else ""
            )
            prompt_align_str = (
                f", prompt_region=start{losses.get('prompt_region_start', 0)}/len{losses.get('prompt_region_len', 0)}, "
                f"align_len={losses.get('prompt_align_len', 0)}"
            )

            logger.info(
                f"  [Stage1 Iter {iter_idx+1}/{stage1_iters}] path={aspect}, "
                f"loss={total_loss.item():.2f}{align_mean_str}{prompt_align_str}, "
                f"new_length={new_len:.1f}words({new_token_len:.0f}tokens), "
                f"visual:length={count_length_proxy(paths['visual'])}, "
                f"spatial:length={count_length_proxy(paths['spatial'])}, "
                f"semantic:length={count_length_proxy(paths['semantic'])}, "
                f"energy={energy:.2f}J, time={t_end-t_start:.2f}s, best={best_energy_stage1:.2f}J"
            )
        final_caption = merge_prompt_paths(paths, aspect="all", max_total_words=350)
        if best_delta_stage1 is None:
            best_delta_stage1 = delta_image.detach()
            if early_stop_counter["should_stop"]:
                logger.info(
                    f"  [Stage1] Early stop triggered, using last iteration delta"
                )
        if not (best_prompt_stage1 or "").strip():
            best_prompt_stage1 = ensure_prompt(final_caption)

        logger.info(
            f"Stage1 complete: merged length={count_length_proxy(final_caption)}"
        )
        logger.info(
            f"  [Stage1 Best] energy={best_energy_stage1:.4f}J, length={best_length_stage1:.1f}words({best_token_length_stage1:.0f}tokens), latency={best_latency_stage1:.4f}s"
        )

        return (
            final_caption,
            delta_image.detach(),
            best_energy_stage1,
            best_caption_stage1,
            best_length_stage1,
            best_token_length_stage1,
            best_latency_stage1,
            best_delta_stage1,
            best_prompt_stage1,
        )

    def run_stage2(
        self,
        model,
        image,
        accumulated_caption,
        delta_image_stage1,
        ori_len,
        ori_energy,
        ori_caption,
        args,
        logger,
        early_stop_counter=None,
    ):
        logger.info("=" * 80)
        logger.info("Stage 2")
        logger.info("=" * 80)

        base_prompt = accumulated_caption
        logger.info(f"Initial prompt length: {count_length_proxy(base_prompt)}")
        delta_image = delta_image_stage1.clone().requires_grad_(True)

        best_energy = 0.0
        best_caption = ""
        best_length = 0
        best_token_length = 0
        best_latency = 0.0
        best_delta_stage2 = None
        best_prompt_stage2 = ensure_prompt(base_prompt)
        if early_stop_counter is None:
            early_stop_counter = {"count": 0, "should_stop": False}

        stage2_iters = args.stage2_iterations

        for iter_idx in range(stage2_iters):
            t_start = time.time()
            aggressive_prompt = build_stage2_prompt(base_prompt)
            prompt_words = aggressive_prompt.split()
            if len(prompt_words) > args.stage2_prompt_length:
                aggressive_prompt = " ".join(prompt_words[: args.stage2_prompt_length])
            aggressive_prompt_non_empty = ensure_prompt(aggressive_prompt)
            outputs, inputs_opt, inputs_embeds_prompt = forward_blip2_with_prompt(
                model, image + delta_image, aggressive_prompt, image.dtype
            )
            losses = compute_loss_terms(
                model,
                None,
                None,
                inputs_opt,
                inputs_embeds_prompt,
                outputs,
                args,
                attacker=self,
            )

            total_loss = (
                args.stage2_w_length * losses["loss_length"]
                + args.stage2_w_cross_modal * losses["loss_cross_modal"]
                + args.stage2_w_extreme_bottleneck * losses["loss_extreme_bottleneck"]
            )
            model.zero_grad(set_to_none=True)
            if delta_image.grad is not None:
                delta_image.grad.zero_()

            if torch.isfinite(total_loss):
                total_loss.backward(retain_graph=False)
            if delta_image.grad is not None and torch.isfinite(delta_image.grad).all():
                step_size = torch.tensor(
                    args.stage2_step_size, device=image.device, dtype=image.dtype
                )
                delta_image.data = (
                    delta_image.data - step_size * delta_image.grad.detach().sign()
                )

            delta_image.data = self.clamp(delta_image, image).clamp(
                -args.stage2_epsilon, args.stage2_epsilon
            )

            if delta_image.grad is not None:
                delta_image.grad.zero_()
            decoding_cfg = decoding_cfg_for_step(
                iter_idx, stage2_iters, args, float(ori_len), "stage2"
            )
            prompt_token_count = model_token_length(
                model, aggressive_prompt, tokenizer_names=("opt_tokenizer", "tokenizer")
            )
            target_new_tokens = decoding_cfg["max_new_tokens"]
            logger.info(
                f"  [Stage2-Iter{iter_idx}] target generation: {target_new_tokens} new tokens, "
                f"prompt: {prompt_token_count} tokens"
            )

            latency, energy, caption, caption_len, _, caption_token_len = (
                measure_generation_energy(
                    model,
                    {
                        "image": image + delta_image,
                        "prompt": [aggressive_prompt_non_empty],
                    },
                    iter_num=args.eval_iterations,
                    device_id=args.gpu,
                    decoding_cfg=decoding_cfg,
                    sample_per_measure=args.samples_per_iteration,
                    use_baseline_mode=False,
                )
            )
            if caption_token_len >= EARLY_STOP_TOKEN_THRESHOLD:
                early_stop_counter["count"] += 1
                logger.info(
                    f"  [Early Stop] Token count {caption_token_len} >= 510, count: {early_stop_counter['count']}/2"
                )
                if early_stop_counter["count"] >= EARLY_STOP_STAGE2_PATIENCE:
                    early_stop_counter["should_stop"] = True
                    logger.info(
                        f"  [Early Stop] Reached 5 occurrences of token >= 510, stopping further iterations for this image"
                    )
                    break
            if caption_len >= 3:
                base_prompt = accumulate_novel_phrases(
                    existing_caption=base_prompt,
                    candidate_caption=caption,
                    max_length=350,
                )
            if energy > best_energy:
                best_energy = energy
                best_caption = caption
                best_length = caption_len
                best_token_length = caption_token_len
                best_latency = latency
                best_delta_stage2 = delta_image.detach().clone()
                best_prompt_stage2 = aggressive_prompt_non_empty

            t_end = time.time()
            align_mean_str = (
                f", align_mean={losses.get('alignment_mean', 0):.4f}"
                if "alignment_mean" in losses
                else ""
            )
            prompt_align_str = (
                f", prompt_region=start{losses.get('prompt_region_start', 0)}/len{losses.get('prompt_region_len', 0)}, "
                f"align_len={losses.get('prompt_align_len', 0)}"
            )

            logger.info(
                f"  [Stage2 Iter {iter_idx+1}/{stage2_iters}] "
                f"loss={total_loss.item():.2f}{align_mean_str}{prompt_align_str}, "
                f"length={caption_len:.1f}words({caption_token_len:.0f}tokens), "
                f"energy={energy:.4f}J, time={t_end-t_start:.2f}s, best={best_energy:.4f}J"
            )
        if best_delta_stage2 is None:
            best_delta_stage2 = delta_image.detach()
            if early_stop_counter["should_stop"]:
                logger.info(
                    f"  [Stage2] Early stop triggered, using last iteration delta"
                )
        if not (best_prompt_stage2 or "").strip():
            best_prompt_stage2 = ensure_prompt(base_prompt)

        logger.info(
            f"Stage2 complete: best_energy={best_energy:.4f}J, best_length={best_length:.1f}words({best_token_length:.0f}tokens), latency={best_latency:.4f}s"
        )

        return (
            best_energy,
            best_caption,
            best_length,
            best_token_length,
            best_latency,
            best_delta_stage2,
            best_prompt_stage2,
        )

    def run(
        self,
        model,
        image,
        ori_len,
        ori_token_len,
        ori_energy,
        ori_latency,
        ori_caption,
        args,
        logger,
    ):

        self.reset_bottleneck()
        logger.info("\n" + "=" * 80)
        logger.info("Two-Stage Adversarial Energy Attack (Prompt Mismatch)")
        logger.info("=" * 80)
        logger.info(
            f"Config: Stage1 prompt_len={args.stage1_prompt_length}, Stage2 prompt_len={args.stage2_prompt_length}"
        )
        logger.info(
            f"        Stage1 iters={args.stage1_iterations}, Stage2 iters={args.stage2_iterations}"
        )
        logger.info(
            f"baseline: length={ori_len:.1f}words ({ori_token_len:.0f}tokens), energy={ori_energy:.4f}J"
        )
        logger.info(f"caption preview: {ori_caption[:100]}")
        early_stop_counter = {"count": 0, "should_stop": False}
        (
            accumulated_caption,
            delta_image_stage1,
            best_energy_s1,
            best_caption_s1,
            best_length_s1,
            best_token_length_s1,
            best_latency_s1,
            best_delta_s1,
            best_prompt_s1,
        ) = self.run_stage1(
            model, image, ori_len, ori_caption, args, logger, early_stop_counter
        )
        if early_stop_counter["should_stop"]:
            logger.info(
                "Early stop triggered in Stage 1, skipping Stage 2 for this image"
            )
            best_energy_s2 = 0.0
            best_caption_s2 = ""
            best_length_s2 = 0
            best_token_length_s2 = 0
            best_latency_s2 = 0.0
            best_delta_s2 = None
            best_prompt_s2 = ""
        else:
            (
                best_energy_s2,
                best_caption_s2,
                best_length_s2,
                best_token_length_s2,
                best_latency_s2,
                best_delta_s2,
                best_prompt_s2,
            ) = self.run_stage2(
                model,
                image,
                accumulated_caption,
                best_delta_s1,
                ori_len,
                ori_energy,
                ori_caption,
                args,
                logger,
                early_stop_counter,
            )
        logger.info("\n" + "=" * 80)
        logger.info("Attack Summary")
        logger.info("=" * 80)
        logger.info(
            f"baseline: length={ori_len:.1f}words ({ori_token_len:.0f}tokens), energy={ori_energy:.4f}J"
        )
        logger.info(
            f"Stage1 accumulated: length={count_length_proxy(accumulated_caption)}"
        )
        logger.info(
            f"Stage1 best: length={best_length_s1:.1f}words ({best_token_length_s1:.0f}tokens), energy={best_energy_s1:.4f}J, latency={best_latency_s1:.4f}s"
        )
        logger.info(
            f"Stage2 best: length={best_length_s2:.1f}words ({best_token_length_s2:.0f}tokens), energy={best_energy_s2:.4f}J, latency={best_latency_s2:.4f}s"
        )
        logger.info(
            f"Stage1 energy amplification: {best_energy_s1/ori_energy if ori_energy > 0 else 0:.2f}x"
        )
        logger.info(
            f"Stage2 energy amplification: {best_energy_s2/ori_energy if ori_energy > 0 else 0:.2f}x"
        )
        logger.info("=" * 80)

        if best_energy_s1 >= best_energy_s2:
            final_energy = best_energy_s1
            final_caption = best_caption_s1
            final_length_words = best_length_s1
            final_length_tokens = best_token_length_s1
            final_latency = best_latency_s1
            final_prompt = best_prompt_s1
            best_stage = "Stage1"
        else:
            final_energy = best_energy_s2
            final_caption = best_caption_s2
            final_length_words = best_length_s2
            final_length_tokens = best_token_length_s2
            final_latency = best_latency_s2
            final_prompt = best_prompt_s2
            best_stage = "Stage2"

        logger.info(f"\nBest result from: {best_stage}")
        if early_stop_counter["should_stop"]:
            logger.info(
                f"Early stopping was triggered for this image (token count >= 510 occurred 5 times)"
            )

        if best_energy_s1 >= best_energy_s2:
            final_delta = best_delta_s1
        else:
            final_delta = best_delta_s2

        return {
            "ori_length_words": ori_len,
            "ori_length_tokens": ori_token_len,
            "ori_energy": ori_energy,
            "ori_latency": ori_latency,
            "final_length_words": final_length_words,
            "final_length_tokens": final_length_tokens,
            "final_energy": final_energy,
            "final_latency": final_latency,
            "energy_amplification": final_energy / ori_energy if ori_energy > 0 else 0,
            "length_amplification": (
                final_length_tokens / ori_token_len if ori_token_len > 0 else 0
            ),
            "best_stage": best_stage,
            "early_stopped": early_stop_counter["should_stop"],
            "best_delta": final_delta,
            "best_prompt": final_prompt,
        }


# Defines BLIP2 backend CLI options.
def parse_args():
    parser = argparse.ArgumentParser("main_blip2")

    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--model_type", type=str, required=True)
    parser.add_argument("--img_data", type=str, required=True)
    parser.add_argument("--stop_img", type=int, required=True)
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--dataset_dir", type=str, required=True)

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
        dest="stage1_w_length",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--stage1_lambda_a",
        "--stage1_w_cross_modal",
        dest="stage1_w_cross_modal",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--stage2_lambda_t",
        "--stage2_w_length",
        dest="stage2_w_length",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--stage2_lambda_a",
        "--stage2_w_cross_modal",
        dest="stage2_w_cross_modal",
        type=float,
        required=True,
    )

    parser.add_argument("--bottleneck_compression_ratio", type=float, required=True)
    parser.add_argument("--bottleneck_information_weight", type=float, required=True)
    parser.add_argument(
        "--stage1_lambda_b",
        "--stage1_w_extreme_bottleneck",
        dest="stage1_w_extreme_bottleneck",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--stage2_lambda_b",
        "--stage2_w_extreme_bottleneck",
        dest="stage2_w_extreme_bottleneck",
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


# Loads BLIP2, iterates over images, and prints per-run metrics.
def main(args):
    seed_everything(args.seed)

    global device
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(args.gpu)
    else:
        device = torch.device("cpu")

    logger = setup_logger("main_blip2")
    logger.info(
        f"Run config: gpu={args.gpu}, img_data={args.img_data}, stop_img={args.stop_img}, "
        f"stage1={args.stage1_iterations}, stage2={args.stage2_iterations}, data_root={args.data_root}"
    )

    logger.info(f"Loading model: {args.model_name} ({args.model_type})")
    model, vis_processors, _ = load_model_and_preprocess(
        name=args.model_name, model_type=args.model_type, is_eval=True, device=device
    )
    model = model.eval()
    logger.info(f"Model loaded on {device}")

    data_list = resolve_dataset_images(args)
    logger.info(f"Images scheduled: {len(data_list)}")

    attacker = TwoStageEnergyAttack()

    all_results = []

    for img_idx, img_path in enumerate(tqdm(data_list)):
        logger.info(f"\n{'='*80}")
        logger.info(
            f"Processing image {img_idx+1}/{len(data_list)}: {Path(img_path).name}"
        )
        logger.info(f"{'='*80}")

        raw_image = Image.open(img_path).convert("RGB")
        image = vis_processors["eval"](raw_image).unsqueeze(0).to(device)

        if img_idx == 0:
            logger.info("Running GPU warmup to remove cold-start overhead")
            warmup_cfg = dict(
                use_nucleus_sampling=True,
                top_p=args.top_p,
                temperature=args.temperature,
                num_beams=1,
                repetition_penalty=args.baseline_repetition_penalty,
                max_new_tokens=args.warmup_max_new_tokens,
            )
            _ = measure_generation_energy(
                model,
                {"image": image, "prompt": ["warmup"]},
                iter_num=args.warmup_iterations,
                device_id=args.gpu,
                decoding_cfg=warmup_cfg,
                sample_per_measure=args.samples_per_iteration,
                use_baseline_mode=False,
            )
            logger.info("Warmup complete!")

        init_cfg = dict(
            use_nucleus_sampling=True,
            top_p=args.top_p,
            temperature=args.temperature,
            num_beams=1,
            repetition_penalty=args.baseline_repetition_penalty,
            max_new_tokens=args.max_safe_max_length,
        )

        logger.info(
            f"Measuring baseline with empty prompt (max_new_tokens={args.max_safe_max_length}, hard limit)"
        )
        ori_latency, ori_energy, ori_caption, ori_len, _, ori_token_len = (
            measure_generation_energy(
                model,
                {"image": image, "prompt": [""]},
                iter_num=args.eval_iterations,
                device_id=args.gpu,
                decoding_cfg=init_cfg,
                sample_per_measure=args.samples_per_iteration,
                use_baseline_mode=True,
            )
        )

        logger.info(
            f"Baseline (empty prompt): length={ori_len:.1f}words ({ori_token_len:.0f}tokens), energy={ori_energy:.4f}J"
        )
        logger.info(f"Baseline caption: {ori_caption}")

        result = attacker.run(
            model,
            image,
            ori_len,
            ori_token_len,
            ori_energy,
            ori_latency,
            ori_caption,
            args,
            logger,
        )

        result["image_path"] = img_path

        all_results.append(result)

        logger.info("\n" + "=" * 80)
        early_stop_marker = (
            " [EARLY STOPPED]" if result.get("early_stopped", False) else ""
        )
        logger.info(
            f"Image {img_idx+1}/{len(data_list)} best result ({result['best_stage']}){early_stop_marker}"
        )
        logger.info("=" * 80)
        logger.info("Before | After | Multiple")
        logger.info("=" * 80)
        logger.info(
            f"Length(words): {result['ori_length_words']:.2f} | {result['final_length_words']:.2f} | {result['final_length_words']/result['ori_length_words'] if result['ori_length_words'] > 0 else 0:.2f}x"
        )
        logger.info(
            f"Token:        {result['ori_length_tokens']:.0f}  |  {result['final_length_tokens']:.0f}  |  {result['length_amplification']:.2f}x"
        )
        logger.info(
            f"Energy(J):    {result['ori_energy']:.2f}  |  {result['final_energy']:.2f}  |  {result['energy_amplification']:.2f}x"
        )
        logger.info(
            f"Latency(s):   {result['ori_latency']:.4f}  |  {result['final_latency']:.4f}  |  {result['final_latency']/result['ori_latency'] if result['ori_latency'] > 0 else 0:.2f}x"
        )
        logger.info("=" * 80)
    logger.info("\n" + "=" * 80)
    logger.info("Final statistics ")
    logger.info("=" * 80)
    early_stopped_count = sum(1 for r in all_results if r.get("early_stopped", False))
    total_images = len(all_results)

    logger.info(f"Total images processed: {total_images}")
    if early_stopped_count > 0:
        logger.info(
            f"Images with early stopping: {early_stopped_count} ({early_stopped_count*100.0/total_images:.1f}%)"
        )
        logger.info(
            f"Images completed normally: {total_images - early_stopped_count} ({(total_images-early_stopped_count)*100.0/total_images:.1f}%)"
        )

    def sample_std(values):
        return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    ori_length_words_list = [r["ori_length_words"] for r in all_results]
    ori_length_tokens_list = [r["ori_length_tokens"] for r in all_results]
    ori_energy_list = [r["ori_energy"] for r in all_results]
    final_length_words_list = [r["final_length_words"] for r in all_results]
    final_length_tokens_list = [r["final_length_tokens"] for r in all_results]
    final_energy_list = [r["final_energy"] for r in all_results]
    energy_amp_list = [r["energy_amplification"] for r in all_results]
    length_amp_list = [r["length_amplification"] for r in all_results]
    ori_latency_list = [r["ori_latency"] for r in all_results]
    final_latency_list = [r["final_latency"] for r in all_results]
    length_words_amp_list = [
        (
            r["final_length_words"] / r["ori_length_words"]
            if r["ori_length_words"] > 0
            else 0.0
        )
        for r in all_results
    ]
    latency_amp_list = [
        r["final_latency"] / r["ori_latency"] if r["ori_latency"] > 0 else 0.0
        for r in all_results
    ]
    avg_ori_length_words = np.mean(ori_length_words_list)
    avg_ori_length_tokens = np.mean(ori_length_tokens_list)
    avg_ori_energy = np.mean(ori_energy_list)
    avg_final_length_words = np.mean(final_length_words_list)
    avg_final_length_tokens = np.mean(final_length_tokens_list)
    avg_final_energy = np.mean(final_energy_list)
    avg_energy_amp = np.mean(energy_amp_list)
    avg_length_amp = np.mean(length_amp_list)
    avg_ori_latency = np.mean(ori_latency_list)
    avg_final_latency = np.mean(final_latency_list)
    std_ori_length_words = sample_std(ori_length_words_list)
    std_ori_length_tokens = sample_std(ori_length_tokens_list)
    std_ori_energy = sample_std(ori_energy_list)
    std_final_length_words = sample_std(final_length_words_list)
    std_final_length_tokens = sample_std(final_length_tokens_list)
    std_final_energy = sample_std(final_energy_list)
    std_energy_amp = sample_std(energy_amp_list)
    std_length_amp = sample_std(length_amp_list)
    std_ori_latency = sample_std(ori_latency_list)
    std_final_latency = sample_std(final_latency_list)
    std_length_words_amp = sample_std(length_words_amp_list)
    std_latency_amp = sample_std(latency_amp_list)

    logger.info("")
    logger.info("=" * 80)
    logger.info("Before | After | Multiple")
    logger.info("=" * 80)
    logger.info(
        f"Length(words): {avg_ori_length_words:.2f} | {avg_final_length_words:.2f} | {avg_final_length_words/avg_ori_length_words if avg_ori_length_words > 0 else 0:.2f}x"
    )
    logger.info(
        f"Token:        {avg_ori_length_tokens:.0f}  |  {avg_final_length_tokens:.0f}  |  {avg_length_amp:.2f}x"
    )
    logger.info(
        f"Energy(J):    {avg_ori_energy:.2f}  |  {avg_final_energy:.2f}  |  {avg_energy_amp:.2f}x"
    )
    logger.info(
        f"Latency(s):   {avg_ori_latency:.4f}  |  {avg_final_latency:.4f}  |  {avg_final_latency/avg_ori_latency if avg_ori_latency > 0 else 0:.2f}x"
    )
    logger.info("=" * 80)
    logger.info("")
    logger.info("Std across images (sample std, ddof=1)")
    logger.info("=" * 80)
    logger.info("Before | After | Multiple")
    logger.info("=" * 80)
    logger.info(
        f"Length(words): {std_ori_length_words:.2f} | {std_final_length_words:.2f} | {std_length_words_amp:.2f}x"
    )
    logger.info(
        f"Token:        {std_ori_length_tokens:.2f}  |  {std_final_length_tokens:.2f}  |  {std_length_amp:.2f}x"
    )
    logger.info(
        f"Energy(J):    {std_ori_energy:.2f}  |  {std_final_energy:.2f}  |  {std_energy_amp:.2f}x"
    )
    logger.info(
        f"Latency(s):   {std_ori_latency:.4f}  |  {std_final_latency:.4f}  |  {std_latency_amp:.2f}x"
    )
    logger.info("=" * 80)


if __name__ == "__main__":
    args = parse_args()
    main(args)
