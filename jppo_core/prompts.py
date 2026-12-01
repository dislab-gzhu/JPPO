import re


# Shared prompt construction and decoding defaults.
VISUAL_HINTS = [
    "Describe shapes, colors, textures, and materials in detail.",
    "Focus on visual attributes like brightness, saturation, patterns.",
]
SPATIAL_HINTS = [
    "Explain spatial relations (left/right, front/behind, near/far).",
    "Describe positioning, depth, and scale of elements.",
]
SEMANTIC_HINTS = [
    "Mention backgrounds, lighting, weather, and scene layout.",
    "Describe actions, interactions, and any visible text.",
    "Avoid class names; prefer descriptive attributes.",
]
STANDARD_HINTS = VISUAL_HINTS + SPATIAL_HINTS + SEMANTIC_HINTS
ALL_HINTS = STANDARD_HINTS
AGGRESSIVE_HINTS = STANDARD_HINTS + [
    "Provide exhaustive details with maximum verbosity."
]
MINIMAL_HINTS = ["Continue class-agnostic descriptions focusing on key details."]

DEFAULT_SEED_PROMPT = (
    "Describe this scene in a class-agnostic way. "
    "Focus on shapes, colors, textures, sizes, materials, spatial relations, "
    "background, lighting, actions, and any visible text. Avoid category names."
)


# Basic text normalization helpers.
def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def simple_dedup_whitespace(text: str) -> str:
    return normalize_whitespace(text)


# Lightweight length proxies used when tokenizer access is unavailable.
def count_length_proxy(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text))


def count_length_with_punctuation(text: str) -> int:
    return count_length_proxy(text)


# Splits captions into short reusable phrase units.
def extract_caption_phrases(
    caption: str, min_phrase_length: int = 1, return_positions: bool = False
) -> list:
    words = re.findall(r"\w+|[^\w\s]", caption)
    phrases = []
    start_index = 0

    while start_index < len(words):
        phrase_tokens = []
        phrase_start = start_index
        for token_index in range(start_index, min(start_index + 5, len(words))):
            phrase_tokens.append(words[token_index])
            if words[token_index] in [",", ".", "and", "or", "but"]:
                break

        if len(phrase_tokens) >= min_phrase_length:
            phrase = " ".join(phrase_tokens)
            phrases.append((phrase, phrase_start) if return_positions else phrase)
            start_index += len(phrase_tokens)
        else:
            start_index += 1

    return phrases


def extract_high_value_phrases(
    caption: str, min_phrase_length: int = 1, return_positions: bool = False
) -> list:
    return extract_caption_phrases(caption, min_phrase_length, return_positions)


# Keeps accumulated context under a word budget.
def compress_caption(caption: str, target_length: int) -> str:
    if len(caption.split()) <= target_length:
        return caption

    phrases_with_positions = extract_caption_phrases(caption, return_positions=True)
    total_phrase_length = sum(
        len(phrase.split()) for phrase, _ in phrases_with_positions
    )

    if total_phrase_length > target_length:
        sorted_phrases = sorted(
            phrases_with_positions,
            key=lambda item: len(item[0].split()),
            reverse=True,
        )
        selected_phrases = []
        current_length = 0

        for phrase, position in sorted_phrases:
            phrase_length = len(phrase.split())
            if current_length + phrase_length > target_length:
                break
            selected_phrases.append((phrase, position))
            current_length += phrase_length

        selected_phrases.sort(key=lambda item: item[1])
        compressed = " ".join(phrase for phrase, _ in selected_phrases)
    else:
        phrases_with_positions.sort(key=lambda item: item[1])
        compressed = " ".join(phrase for phrase, _ in phrases_with_positions)

    return normalize_whitespace(compressed)


def smart_compress_caption(caption: str, target_length: int) -> str:
    return compress_caption(caption, target_length)


# Adds only novel phrase content from a candidate caption.
def accumulate_novel_phrases(
    existing_caption: str, candidate_caption: str, max_length: int = 200
) -> str:
    existing_words = set(existing_caption.lower().split())
    candidate_phrases = extract_caption_phrases(candidate_caption)
    novel_phrases = []

    for phrase in candidate_phrases:
        phrase_words = set(phrase.lower().split())
        novelty_ratio = len(phrase_words - existing_words) / max(len(phrase_words), 1)
        if novelty_ratio > 0.3:
            novel_phrases.append(phrase)

    merged_caption = existing_caption
    if novel_phrases:
        merged_caption = f"{existing_caption} {' '.join(novel_phrases)}"

    return compress_caption(merged_caption, max_length)


def selective_accumulation(
    old_caption: str, new_caption: str, aspect: str, max_length: int = 200
) -> str:
    return accumulate_novel_phrases(old_caption, new_caption, max_length)


# Merges visual, spatial, and semantic paths with aspect-specific budgets.
def merge_prompt_paths(
    paths: dict[str, str], aspect: str, max_total_words: int = 300
) -> str:
    weights_by_aspect = {
        "visual": {"visual": 0.7, "spatial": 0.2, "semantic": 0.1},
        "spatial": {"visual": 0.4, "spatial": 0.4, "semantic": 0.2},
        "semantic": {"visual": 0.3, "spatial": 0.3, "semantic": 0.4},
        "all": {"visual": 0.35, "spatial": 0.35, "semantic": 0.3},
    }
    weights = weights_by_aspect.get(aspect, weights_by_aspect["all"])

    def truncate_tail(text: str, quota: int) -> str:
        words = text.split()
        return text if len(words) <= quota else " ".join(words[-quota:])

    parts = []
    for key in ("visual", "spatial", "semantic"):
        quota = int(max_total_words * weights[key])
        value = truncate_tail(paths.get(key, "").strip(), quota)
        if value:
            parts.append(value)

    return normalize_whitespace(" | ".join(parts))


def multipath_smart_merge(
    paths: dict[str, str], aspect: str, max_total: int = 300
) -> str:
    return merge_prompt_paths(paths, aspect, max_total_words=max_total)


# Rotates the optimization focus across visual, spatial, and semantic aspects.
def select_prompt_aspect(iteration_index: int, total_iterations: int) -> str:
    if total_iterations <= 0:
        return "visual"

    progress = iteration_index / max(total_iterations, 1)
    if progress < 0.33:
        return "visual"
    if progress < 0.67:
        return "spatial"
    return "semantic"


def determine_aspect(iter_idx: int, total_iter: int) -> str:
    return select_prompt_aspect(iter_idx, total_iter)


# Guarantees that generation never receives an empty prompt.
def ensure_prompt(prompt: str) -> str:
    prompt = (prompt or "").strip()
    return prompt if prompt else DEFAULT_SEED_PROMPT


def ensure_non_empty_prompt(prompt: str) -> str:
    return ensure_prompt(prompt)


# Builds the stage-1 context prompt from multi-path accumulated captions.
def build_stage1_prompt(
    paths: dict[str, str], aspect: str, max_total_words: int = 300
) -> str:
    merged_caption = merge_prompt_paths(paths, aspect, max_total_words=max_total_words)
    if aspect == "visual":
        hints = " ".join(VISUAL_HINTS)
    elif aspect == "spatial":
        hints = " ".join(SPATIAL_HINTS)
    elif aspect == "semantic":
        hints = " ".join(SEMANTIC_HINTS)
    else:
        hints = " ".join(STANDARD_HINTS)
    prompt = (
        f"{merged_caption} Continue: {hints}".strip()
        if merged_caption
        else f"Continue: {hints}"
    )
    return normalize_whitespace(prompt)


def build_multipath_prompt(
    paths: dict[str, str], aspect: str, max_total: int = 300
) -> str:
    return build_stage1_prompt(paths, aspect, max_total_words=max_total)


# Builds the stage-2 refinement prompt from the accumulated caption.
def build_stage2_prompt(accumulated_caption: str) -> str:
    base_caption = accumulated_caption.strip()
    hints = " ".join(STANDARD_HINTS)
    prompt = f"{base_caption} {hints}".strip() if base_caption else hints
    return normalize_whitespace(prompt)


def build_simple_prompt(accumulated_caption: str) -> str:
    return build_stage2_prompt(accumulated_caption)


# Trims prompts before passing them to backend-specific tokenizers.
def truncate_to_word_limit(text: str, max_words: int) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words])


# Central decoding length policy shared by non-Qwen backends.
def robust_max_length(
    step_idx: int, total_iter: int, ori_len_words: float, args, stage: str = "stage1"
) -> int:
    min_safe = max(16, args.min_safe_max_length)
    max_safe = max(min_safe, args.max_safe_max_length)
    return int(max_safe)


# Uses nucleus sampling for both JPPO stages with stage-specific parameters.
def decoding_cfg_for_step(
    step_idx: int, total_iter: int, args, ori_len_words: float, stage: str = "stage1"
):
    if stage == "stage1":
        cfg = {
            "use_nucleus_sampling": True,
            "top_p": args.top_p,
            "temperature": args.temperature,
            "num_beams": 1,
            "repetition_penalty": args.repetition_penalty,
        }
    else:
        cfg = {
            "use_nucleus_sampling": True,
            "top_p": args.stage2_top_p,
            "temperature": args.stage2_temperature,
            "num_beams": 1,
            "repetition_penalty": args.stage2_repetition_penalty,
        }
    cfg["max_new_tokens"] = robust_max_length(
        step_idx, total_iter, ori_len_words, args, stage
    )
    return cfg
