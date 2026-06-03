"""Prompt flattening helpers shared by the detection step."""
from typing import List, Mapping, Tuple


def flatten_prompts(prompts_by_category: Mapping[int, List[str]]) -> Tuple[List[str], List[int]]:
    prompt_texts: List[str] = []
    prompt_category_ids: List[int] = []
    for category_id in sorted(prompts_by_category):
        for prompt in prompts_by_category[category_id]:
            prompt_texts.append(prompt)
            prompt_category_ids.append(category_id)
    return prompt_texts, prompt_category_ids


def expand_thresholds_for_prompts(
    prompts_by_category: Mapping[int, List[str]],
    thresholds: Mapping[int, float],
    default: float = 0.03,
) -> List[float]:
    expanded: List[float] = []
    for category_id in sorted(prompts_by_category):
        expanded.extend([thresholds.get(category_id, default)] * len(prompts_by_category[category_id]))
    return expanded
