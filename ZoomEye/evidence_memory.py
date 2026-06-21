from __future__ import annotations

import base64
from dataclasses import dataclass, replace
from io import BytesIO
import json
import math
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from PIL import Image
import requests

from ZoomEye.tree import Node


BoxXYWH = Tuple[int, int, int, int]
BoxXYXY = Tuple[int, int, int, int]
EvidencePolicy = Literal["discard", "retain", "rerank"]
RefinementKind = Literal["langsam_top1", "observation_retention"]
VLMDecision = Literal["yes", "no"]


@dataclass(frozen=True)
class LangSAMConfig:
    endpoints: Tuple[str, ...]
    timeout: float
    max_retries: int


@dataclass(frozen=True)
class EvidenceMemoryConfig:
    langsam: LangSAMConfig
    policy: EvidencePolicy
    top_k_per_phrase: int
    context_pixels: int
    context_max_scale: float
    montage_max_side: int
    low_langsam_score_threshold: float


@dataclass(frozen=True)
class EvidenceProposal:
    phrase: str
    source_node_index: int
    node: Node
    source_bbox_xywh: BoxXYWH
    observation_bbox_xyxy: BoxXYXY


@dataclass(frozen=True)
class LangSAMTop1:
    local_bbox_xyxy: BoxXYXY
    score: Optional[float]
    endpoint: str
    box_count: int
    selected_index: int


@dataclass(frozen=True)
class EvidenceCandidate:
    phrase: str
    source_backend: str
    source_node_index: int
    source_bbox_xywh: BoxXYWH
    observation_bbox_xyxy: BoxXYXY
    evidence_bbox_xyxy: BoxXYXY
    vlm_decision: VLMDecision
    vlm_yes_probability: float
    vlm_no_probability: float
    vlm_yes_logprob: float
    vlm_no_logprob: float
    refinement: Optional[RefinementKind]
    langsam_has_box: bool
    langsam_box_count: int
    langsam_score: Optional[float]
    tool_disagreement_tags: Tuple[str, ...]
    combined_score: float


@dataclass(frozen=True)
class EvidenceMemoryResult:
    image: Optional[Image.Image]
    selected_candidates: Tuple[EvidenceCandidate, ...]
    reviewed_candidates: Tuple[EvidenceCandidate, ...]
    summary: Dict[str, Any]


def build_evidence_memory(
    zoom_model: Any,
    image_pil: Image.Image,
    proposal_records: Sequence[Tuple[str, Node]],
    config: EvidenceMemoryConfig,
) -> EvidenceMemoryResult:
    proposals, reviewed_candidates = review_evidence_candidates(
        zoom_model,
        image_pil,
        proposal_records,
        config,
    )
    return build_evidence_memory_from_reviews(
        image_pil,
        proposals,
        reviewed_candidates,
        config,
    )


def build_evidence_memory_comparison(
    zoom_model: Any,
    image_pil: Image.Image,
    proposal_records: Sequence[Tuple[str, Node]],
    config: EvidenceMemoryConfig,
    policies: Sequence[EvidencePolicy],
) -> Dict[str, EvidenceMemoryResult]:
    proposals, reviewed_candidates = review_evidence_candidates(
        zoom_model,
        image_pil,
        proposal_records,
        config,
    )
    results: Dict[str, EvidenceMemoryResult] = {}
    for policy in policies:
        policy_config = replace(config, policy=policy)
        results[policy] = build_evidence_memory_from_reviews(
            image_pil,
            proposals,
            reviewed_candidates,
            policy_config,
        )
    return results


def review_evidence_candidates(
    zoom_model: Any,
    image_pil: Image.Image,
    proposal_records: Sequence[Tuple[str, Node]],
    config: EvidenceMemoryConfig,
) -> Tuple[List[EvidenceProposal], List[EvidenceCandidate]]:
    validate_evidence_memory_config(config)
    proposals = build_evidence_proposals(zoom_model, image_pil, proposal_records)
    if len(proposals) == 0:
        return proposals, []

    reviewed_candidates: List[EvidenceCandidate] = []
    for proposal in proposals:
        candidate = review_proposal_evidence(zoom_model, image_pil, proposal, config)
        reviewed_candidates.append(candidate)
    return proposals, reviewed_candidates


def build_evidence_memory_from_reviews(
    image_pil: Image.Image,
    proposals: Sequence[EvidenceProposal],
    reviewed_candidates: Sequence[EvidenceCandidate],
    config: EvidenceMemoryConfig,
) -> EvidenceMemoryResult:
    validate_evidence_memory_config(config)
    policy_candidates = filter_candidates_by_policy(reviewed_candidates, config.policy)
    selected_candidates = select_top_k_candidates(policy_candidates, config.top_k_per_phrase)
    montage_image: Optional[Image.Image] = None
    montage_summary: Optional[Dict[str, Any]] = None
    if len(selected_candidates) > 0:
        montage_image, montage_summary = build_relation_preserving_montage(
            image_pil,
            selected_candidates,
            config.montage_max_side,
        )

    summary: Dict[str, Any] = {
        "policy": config.policy,
        "empty_selection": len(selected_candidates) == 0,
        "empty_reason": build_empty_selection_reason(proposals, reviewed_candidates, selected_candidates),
        "proposal_count": len(proposals),
        "reviewed_count": len(reviewed_candidates),
        "selected_count": len(selected_candidates),
        "vlm_yes_count": count_vlm_decisions(reviewed_candidates, "yes"),
        "vlm_no_count": count_vlm_decisions(reviewed_candidates, "no"),
        "langsam_refined_count": count_refinements(reviewed_candidates, "langsam_top1"),
        "observation_retention_count": count_refinements(reviewed_candidates, "observation_retention"),
        "disagreement_counts": count_disagreement_tags(reviewed_candidates),
        "low_langsam_score_threshold": config.low_langsam_score_threshold,
        "top_k_per_phrase": config.top_k_per_phrase,
        "target_phrases": deduplicate_phrases([proposal.phrase for proposal in proposals]),
        "reviewed_candidates": [evidence_candidate_to_dict(candidate) for candidate in reviewed_candidates],
        "selected_candidates": [evidence_candidate_to_dict(candidate) for candidate in selected_candidates],
        "montage": montage_summary,
    }
    return EvidenceMemoryResult(
        image=montage_image,
        selected_candidates=tuple(selected_candidates),
        reviewed_candidates=tuple(reviewed_candidates),
        summary=summary,
    )


def validate_evidence_memory_config(config: EvidenceMemoryConfig) -> None:
    if len(config.langsam.endpoints) == 0:
        raise ValueError("Evidence memory requires at least one LangSAM endpoint.")
    if config.policy not in {"discard", "retain", "rerank"}:
        raise ValueError(f"Evidence policy must be discard, retain, or rerank, got {config.policy}.")
    if config.langsam.timeout <= 0:
        raise ValueError(f"LangSAM timeout must be positive, got {config.langsam.timeout}.")
    if config.langsam.max_retries < 1:
        raise ValueError(f"LangSAM max_retries must be >= 1, got {config.langsam.max_retries}.")
    if config.top_k_per_phrase < 1:
        raise ValueError(f"top_k_per_phrase must be >= 1, got {config.top_k_per_phrase}.")
    if config.context_pixels < 0:
        raise ValueError(f"context_pixels must be >= 0, got {config.context_pixels}.")
    if config.context_max_scale < 1.0:
        raise ValueError(f"context_max_scale must be >= 1.0, got {config.context_max_scale}.")
    if config.montage_max_side < 1:
        raise ValueError(f"montage_max_side must be >= 1, got {config.montage_max_side}.")
    if config.low_langsam_score_threshold < 0.0 or config.low_langsam_score_threshold > 1.0:
        raise ValueError(
            "low_langsam_score_threshold must be in [0, 1], "
            f"got {config.low_langsam_score_threshold}."
        )


def build_evidence_proposals(
    zoom_model: Any,
    image_pil: Image.Image,
    proposal_records: Sequence[Tuple[str, Node]],
) -> List[EvidenceProposal]:
    proposals: List[EvidenceProposal] = []
    for source_node_index, record in enumerate(proposal_records):
        phrase, node = record
        clean_phrase = phrase.strip()
        if clean_phrase == "":
            raise ValueError(f"Evidence proposal phrase is empty at index {source_node_index}.")
        source_bbox = node_bbox_xywh(node, f"proposal_records[{source_node_index}]")
        observation_bbox = node_observation_bbox_xyxy(
            zoom_model,
            node,
            image_pil,
            f"proposal_records[{source_node_index}]",
        )
        proposals.append(
            EvidenceProposal(
                phrase=clean_phrase,
                source_node_index=source_node_index,
                node=node,
                source_bbox_xywh=source_bbox,
                observation_bbox_xyxy=observation_bbox,
            )
        )
    return proposals


def review_proposal_evidence(
    zoom_model: Any,
    image_pil: Image.Image,
    proposal: EvidenceProposal,
    config: EvidenceMemoryConfig,
) -> EvidenceCandidate:
    score_method = getattr(zoom_model, "score_yes_no_image", None)
    if score_method is None:
        raise TypeError(
            "Evidence memory requires zoom_model.score_yes_no_image(image_pil, prompt). "
            f"Got model type: {type(zoom_model).__name__}"
        )

    observation_crop = crop_xyxy(image_pil, proposal.observation_bbox_xyxy)
    containment_prompt = build_containment_prompt(proposal.phrase)
    distribution = score_method(observation_crop, containment_prompt)
    decision = str(distribution["decision"]).strip().lower()
    if decision not in {"yes", "no"}:
        raise ValueError(
            "Containment decision must be yes or no: "
            f"phrase={proposal.phrase}, decision={distribution.get('decision')}, distribution={distribution}"
        )

    langsam_top1 = request_langsam_top1(observation_crop, proposal.phrase, config.langsam)
    refinement: Optional[RefinementKind] = "observation_retention"
    evidence_box = proposal.observation_bbox_xyxy
    langsam_score: Optional[float] = None
    langsam_box_count = 0
    if langsam_top1 is not None:
        global_langsam_box = translate_local_box_to_global(
            langsam_top1.local_bbox_xyxy,
            proposal.observation_bbox_xyxy,
            image_pil.size,
            "langsam_top1.global_bbox",
        )
        evidence_box = expand_box_context(
            global_langsam_box,
            image_pil.size,
            config.context_pixels,
            config.context_max_scale,
            "langsam_top1.context_bbox",
        )
        refinement = "langsam_top1"
        langsam_score = langsam_top1.score
        langsam_box_count = langsam_top1.box_count

    return build_evidence_candidate(
        proposal,
        evidence_box,
        decision,
        refinement,
        langsam_top1 is not None,
        langsam_box_count,
        langsam_score,
        distribution,
        config.low_langsam_score_threshold,
    )


def build_evidence_candidate(
    proposal: EvidenceProposal,
    evidence_bbox_xyxy: BoxXYXY,
    vlm_decision: str,
    refinement: Optional[RefinementKind],
    langsam_has_box: bool,
    langsam_box_count: int,
    langsam_score: Optional[float],
    distribution: Dict[str, Any],
    low_langsam_score_threshold: float,
) -> EvidenceCandidate:
    decision = normalize_vlm_decision(vlm_decision)
    yes_probability = float(distribution["yes_probability"])
    no_probability = float(distribution["no_probability"])
    disagreement_tags = build_tool_disagreement_tags(
        decision,
        langsam_has_box,
        langsam_score,
        low_langsam_score_threshold,
    )
    combined_score = compute_combined_score(decision, yes_probability, langsam_score)
    return EvidenceCandidate(
        phrase=proposal.phrase,
        source_backend="zoomeye",
        source_node_index=proposal.source_node_index,
        source_bbox_xywh=proposal.source_bbox_xywh,
        observation_bbox_xyxy=proposal.observation_bbox_xyxy,
        evidence_bbox_xyxy=evidence_bbox_xyxy,
        vlm_decision=decision,
        vlm_yes_probability=yes_probability,
        vlm_no_probability=no_probability,
        vlm_yes_logprob=float(distribution["yes_logprob"]),
        vlm_no_logprob=float(distribution["no_logprob"]),
        refinement=refinement,
        langsam_has_box=langsam_has_box,
        langsam_box_count=langsam_box_count,
        langsam_score=langsam_score,
        tool_disagreement_tags=disagreement_tags,
        combined_score=combined_score,
    )


def normalize_vlm_decision(vlm_decision: str) -> VLMDecision:
    clean_decision = vlm_decision.strip().lower()
    if clean_decision == "yes":
        return "yes"
    if clean_decision == "no":
        return "no"
    raise ValueError(f"VLM decision must be yes or no, got {vlm_decision}.")


def build_tool_disagreement_tags(
    vlm_decision: VLMDecision,
    langsam_has_box: bool,
    langsam_score: Optional[float],
    low_langsam_score_threshold: float,
) -> Tuple[str, ...]:
    tags: List[str] = []
    if vlm_decision == "yes" and not langsam_has_box:
        tags.append("vlm_yes_langsam_empty")
    if vlm_decision == "no" and langsam_has_box:
        tags.append("vlm_no_langsam_box")
    if (
        vlm_decision == "yes"
        and langsam_has_box
        and langsam_score is not None
        and langsam_score < low_langsam_score_threshold
    ):
        tags.append("vlm_yes_low_langsam_score")
    if len(tags) == 0:
        tags.append("agreement_or_unflagged")
    return tuple(tags)


def compute_combined_score(
    vlm_decision: VLMDecision,
    yes_probability: float,
    langsam_score: Optional[float],
) -> float:
    bounded_yes_probability = min(max(yes_probability, 0.0), 1.0)
    proposal_score = 0.5 if langsam_score is None else min(max(langsam_score, 0.0), 1.0)
    decision_weight = 1.0 if vlm_decision == "yes" else 0.25
    return decision_weight * (0.5 * bounded_yes_probability + 0.5 * proposal_score)


def build_containment_prompt(phrase: str) -> str:
    clean_phrase = phrase.strip()
    if clean_phrase == "":
        raise ValueError("Containment phrase must not be empty.")
    return (
        f'Does this image contain "{clean_phrase}"?\n'
        "Answer Yes if the target is visible in this crop. "
        "Answer No only if it is clearly absent.\n"
        "You must answer with exactly one word: Yes or No."
    )


def request_langsam_top1(
    image_pil: Image.Image,
    phrase: str,
    config: LangSAMConfig,
) -> Optional[LangSAMTop1]:
    clean_phrase = phrase.strip()
    if clean_phrase == "":
        raise ValueError("LangSAM phrase must not be empty.")
    image_b64 = image_to_base64(image_pil)
    last_error: Optional[BaseException] = None
    attempted_endpoints: List[str] = []
    request_started_at = time.perf_counter()
    for attempt_index in range(config.max_retries):
        endpoint = config.endpoints[attempt_index % len(config.endpoints)]
        attempted_endpoints.append(endpoint)
        try:
            response_json = post_langsam_request(endpoint, image_b64, clean_phrase, config.timeout)
            return parse_langsam_top1_response(response_json, endpoint, clean_phrase, image_pil.size)
        except (requests.RequestException, RuntimeError, ValueError, json.JSONDecodeError) as error:
            last_error = error
            print(
                "LangSAM request retry",
                {
                    "attempt": attempt_index + 1,
                    "max_retries": config.max_retries,
                    "endpoint": endpoint,
                    "phrase": clean_phrase,
                    "elapsed_seconds": time.perf_counter() - request_started_at,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
    raise RuntimeError(
        "LangSAM request failed after retries: "
        f"phrase={clean_phrase}, endpoints={attempted_endpoints}, "
        f"timeout={config.timeout}, max_retries={config.max_retries}, last_error={last_error!r}"
    )


def post_langsam_request(endpoint: str, image_b64: str, phrase: str, timeout: float) -> Dict[str, Any]:
    response = requests.post(
        endpoint,
        json={"image": image_b64, "text": phrase},
        timeout=timeout,
    )
    if response.status_code != 200:
        raise RuntimeError(
            "LangSAM request failed: "
            f"endpoint={endpoint}, phrase={phrase}, status={response.status_code}, body={response.text[:1000]}"
        )
    response_json = response.json()
    if not isinstance(response_json, dict):
        raise ValueError(f"LangSAM response must be a JSON object, got {type(response_json)}.")
    return response_json


def parse_langsam_top1_response(
    response_json: Dict[str, Any],
    endpoint: str,
    phrase: str,
    crop_size: Tuple[int, int],
) -> Optional[LangSAMTop1]:
    raw_boxes = response_json.get("boxes")
    if not isinstance(raw_boxes, list):
        raise ValueError(
            "LangSAM response has invalid boxes field: "
            f"endpoint={endpoint}, phrase={phrase}, boxes_type={type(raw_boxes)}"
        )
    if len(raw_boxes) == 0:
        return None

    scores = parse_langsam_scores(response_json.get("scores"), len(raw_boxes), endpoint, phrase)
    selected_index = select_langsam_box_index(scores, len(raw_boxes))
    local_box = parse_local_box(raw_boxes[selected_index], crop_size, f"langsam.boxes[{selected_index}]")
    selected_score = scores[selected_index] if scores is not None else None
    return LangSAMTop1(
        local_bbox_xyxy=local_box,
        score=selected_score,
        endpoint=endpoint,
        box_count=len(raw_boxes),
        selected_index=selected_index,
    )


def parse_langsam_scores(
    raw_scores: Any,
    box_count: int,
    endpoint: str,
    phrase: str,
) -> Optional[List[float]]:
    if raw_scores is None:
        return None
    if not isinstance(raw_scores, list):
        raise ValueError(
            "LangSAM response scores must be a list when present: "
            f"endpoint={endpoint}, phrase={phrase}, scores_type={type(raw_scores)}"
        )
    if len(raw_scores) != box_count:
        raise ValueError(
            "LangSAM scores length must match boxes length: "
            f"endpoint={endpoint}, phrase={phrase}, scores={len(raw_scores)}, boxes={box_count}"
        )
    return [float(score) for score in raw_scores]


def select_langsam_box_index(scores: Optional[Sequence[float]], box_count: int) -> int:
    if box_count < 1:
        raise ValueError(f"box_count must be >= 1, got {box_count}.")
    if scores is None:
        return 0
    return max(range(box_count), key=lambda index: float(scores[index]))


def parse_local_box(raw_box: Any, crop_size: Tuple[int, int], field_name: str) -> BoxXYXY:
    if not isinstance(raw_box, list) or len(raw_box) != 4:
        raise ValueError(f"{field_name} must be a list of 4 values, got {raw_box}.")
    crop_width, crop_height = crop_size
    left = int(math.floor(float(raw_box[0])))
    top = int(math.floor(float(raw_box[1])))
    right = int(math.ceil(float(raw_box[2])))
    bottom = int(math.ceil(float(raw_box[3])))
    return clamp_box_xyxy((left, top, right, bottom), crop_width, crop_height, field_name)


def node_bbox_xywh(node: Node, field_name: str) -> BoxXYWH:
    if node.state is None:
        raise ValueError(f"{field_name} node has no state.")
    raw_bbox = node.state.bbox
    if len(raw_bbox) != 4:
        raise ValueError(f"{field_name} node bbox must have 4 values, got {raw_bbox}.")
    left = int(raw_bbox[0])
    top = int(raw_bbox[1])
    width = int(raw_bbox[2])
    height = int(raw_bbox[3])
    if width <= 0 or height <= 0:
        raise ValueError(f"{field_name} node bbox has non-positive size: {raw_bbox}.")
    return (left, top, width, height)


def node_observation_bbox_xyxy(
    zoom_model: Any,
    node: Node,
    image_pil: Image.Image,
    field_name: str,
) -> BoxXYXY:
    get_patch = getattr(zoom_model, "get_patch", None)
    if get_patch is None:
        raise TypeError(f"{field_name} zoom_model has no get_patch method: {type(zoom_model).__name__}.")
    if node.state is None:
        raise ValueError(f"{field_name} node has no state.")
    raw_box = get_patch(
        node.state.bbox,
        image_pil.width,
        image_pil.height,
        patch_size=zoom_model.input_size[0],
        patch_scale=zoom_model.patch_scale,
    )
    if len(raw_box) != 4:
        raise ValueError(f"{field_name} get_patch returned invalid bbox: {raw_box}.")
    return clamp_box_xyxy(
        (int(raw_box[0]), int(raw_box[1]), int(raw_box[2]), int(raw_box[3])),
        image_pil.width,
        image_pil.height,
        f"{field_name}.observation_bbox",
    )


def clamp_box_xyxy(box: BoxXYXY, image_width: int, image_height: int, field_name: str) -> BoxXYXY:
    left = max(0, min(image_width, int(box[0])))
    top = max(0, min(image_height, int(box[1])))
    right = max(0, min(image_width, int(box[2])))
    bottom = max(0, min(image_height, int(box[3])))
    if left >= right or top >= bottom:
        raise ValueError(
            f"{field_name} is empty after clamping: "
            f"box={box}, clamped={(left, top, right, bottom)}, image_size={(image_width, image_height)}"
        )
    return (left, top, right, bottom)


def translate_local_box_to_global(
    local_box: BoxXYXY,
    parent_box: BoxXYXY,
    image_size: Tuple[int, int],
    field_name: str,
) -> BoxXYXY:
    image_width, image_height = image_size
    global_box = (
        parent_box[0] + local_box[0],
        parent_box[1] + local_box[1],
        parent_box[0] + local_box[2],
        parent_box[1] + local_box[3],
    )
    return clamp_box_xyxy(global_box, image_width, image_height, field_name)


def expand_box_context(
    box: BoxXYXY,
    image_size: Tuple[int, int],
    context_pixels: int,
    context_max_scale: float,
    field_name: str,
) -> BoxXYXY:
    image_width, image_height = image_size
    width = box[2] - box[0]
    height = box[3] - box[1]
    if width <= 0 or height <= 0:
        raise ValueError(f"{field_name} source box has non-positive size: {box}.")
    target_width = max(width, int(round(min(width + context_pixels, width * context_max_scale))))
    target_height = max(height, int(round(min(height + context_pixels, height * context_max_scale))))
    center_x = (box[0] + box[2]) / 2.0
    center_y = (box[1] + box[3]) / 2.0
    left = int(round(center_x - target_width / 2.0))
    top = int(round(center_y - target_height / 2.0))
    right = left + target_width
    bottom = top + target_height
    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > image_width:
        left -= right - image_width
        right = image_width
    if bottom > image_height:
        top -= bottom - image_height
        bottom = image_height
    return clamp_box_xyxy((left, top, right, bottom), image_width, image_height, field_name)


def select_top_k_candidates(
    candidates: Sequence[EvidenceCandidate],
    top_k_per_phrase: int,
) -> List[EvidenceCandidate]:
    phrase_order = deduplicate_phrases([candidate.phrase for candidate in candidates])
    selected_candidates: List[EvidenceCandidate] = []
    for phrase in phrase_order:
        phrase_candidates = [candidate for candidate in candidates if candidate.phrase.casefold() == phrase.casefold()]
        ranked_candidates = sorted(
            phrase_candidates,
            key=lambda candidate: (
                candidate.combined_score,
                candidate.vlm_yes_probability,
                candidate.langsam_score if candidate.langsam_score is not None else 0.0,
                -candidate.source_node_index,
            ),
            reverse=True,
        )
        selected_candidates.extend(ranked_candidates[:top_k_per_phrase])
    return selected_candidates


def filter_candidates_by_policy(
    candidates: Sequence[EvidenceCandidate],
    policy: EvidencePolicy,
) -> List[EvidenceCandidate]:
    if policy == "discard":
        return [
            candidate
            for candidate in candidates
            if candidate.vlm_decision == "yes" and candidate.langsam_has_box
        ]
    if policy == "retain":
        return [candidate for candidate in candidates if candidate.vlm_decision == "yes"]
    if policy == "rerank":
        return [
            candidate
            for candidate in candidates
            if candidate.vlm_decision == "yes"
            or "vlm_no_langsam_box" in candidate.tool_disagreement_tags
        ]
    raise ValueError(f"Unknown evidence policy: {policy}.")


def build_empty_selection_reason(
    proposals: Sequence[EvidenceProposal],
    reviewed_candidates: Sequence[EvidenceCandidate],
    selected_candidates: Sequence[EvidenceCandidate],
) -> Optional[str]:
    if len(selected_candidates) > 0:
        return None
    if len(proposals) == 0:
        return "no_proposals"
    if len(reviewed_candidates) == 0:
        return "no_reviewed_candidates"
    return "policy_filtered_all_candidates"


def count_vlm_decisions(
    candidates: Sequence[EvidenceCandidate],
    decision: VLMDecision,
) -> int:
    return sum(1 for candidate in candidates if candidate.vlm_decision == decision)


def count_refinements(
    candidates: Sequence[EvidenceCandidate],
    refinement: RefinementKind,
) -> int:
    return sum(1 for candidate in candidates if candidate.refinement == refinement)


def count_disagreement_tags(candidates: Sequence[EvidenceCandidate]) -> Dict[str, int]:
    counts: Dict[str, int] = {
        "vlm_yes_langsam_empty": 0,
        "vlm_no_langsam_box": 0,
        "vlm_yes_low_langsam_score": 0,
        "agreement_or_unflagged": 0,
    }
    for candidate in candidates:
        for tag in candidate.tool_disagreement_tags:
            if tag not in counts:
                counts[tag] = 0
            counts[tag] += 1
    return counts


def build_relation_preserving_montage(
    image_pil: Image.Image,
    candidates: Sequence[EvidenceCandidate],
    montage_max_side: int,
) -> Tuple[Image.Image, Dict[str, Any]]:
    boxes = [candidate.evidence_bbox_xyxy for candidate in candidates]
    if len(boxes) == 0:
        raise ValueError("Cannot build evidence montage without boxes.")

    x_map = build_axis_compression_map([(box[0], box[2]) for box in boxes], "evidence_montage.x")
    y_map = build_axis_compression_map([(box[1], box[3]) for box in boxes], "evidence_montage.y")
    canvas_width = compressed_axis_length(x_map, "evidence_montage.x")
    canvas_height = compressed_axis_length(y_map, "evidence_montage.y")
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    transformed_boxes: List[BoxXYXY] = []

    for box in boxes:
        transformed_box = transform_box_xyxy(box, x_map, y_map, "evidence_montage.box")
        transformed_boxes.append(transformed_box)
        crop = crop_xyxy(image_pil, box).convert("RGB")
        canvas.paste(crop, (transformed_box[0], transformed_box[1]))

    output_image, resize_summary = resize_montage_if_needed(canvas, transformed_boxes, montage_max_side)
    summary: Dict[str, Any] = {
        "method": "axis_interval_gap_compression",
        "candidate_count": len(candidates),
        "original_bboxes": [list(box) for box in boxes],
        "compressed_bboxes": [list(box) for box in transformed_boxes],
        "compressed_canvas_size": [canvas_width, canvas_height],
        "output_canvas_size": [output_image.width, output_image.height],
        "resize": resize_summary,
    }
    return output_image, summary


def build_axis_compression_map(
    intervals: Sequence[Tuple[int, int]],
    field_name: str,
) -> List[Tuple[int, int, int]]:
    merged_intervals = merge_axis_intervals(intervals, field_name)
    coordinate_map: List[Tuple[int, int, int]] = []
    next_start = 0
    for original_start, original_end in merged_intervals:
        coordinate_map.append((original_start, original_end, next_start))
        next_start += original_end - original_start
    return coordinate_map


def merge_axis_intervals(
    intervals: Sequence[Tuple[int, int]],
    field_name: str,
) -> List[Tuple[int, int]]:
    if len(intervals) == 0:
        raise ValueError(f"{field_name} intervals must not be empty.")
    sorted_intervals = sorted((int(start), int(end)) for start, end in intervals)
    merged: List[Tuple[int, int]] = []
    for start, end in sorted_intervals:
        if start >= end:
            raise ValueError(f"{field_name} interval must have positive width: {(start, end)}.")
        if len(merged) == 0:
            merged.append((start, end))
            continue
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            merged[-1] = (previous_start, max(previous_end, end))
            continue
        merged.append((start, end))
    return merged


def compressed_axis_length(coordinate_map: Sequence[Tuple[int, int, int]], field_name: str) -> int:
    if len(coordinate_map) == 0:
        raise ValueError(f"{field_name} coordinate map must not be empty.")
    original_start, original_end, transformed_start = coordinate_map[-1]
    if original_start >= original_end:
        raise ValueError(f"{field_name} final interval is invalid: {coordinate_map[-1]}.")
    return transformed_start + original_end - original_start


def transform_box_xyxy(
    box: BoxXYXY,
    x_map: Sequence[Tuple[int, int, int]],
    y_map: Sequence[Tuple[int, int, int]],
    field_name: str,
) -> BoxXYXY:
    return (
        transform_axis_coordinate(box[0], x_map, f"{field_name}.left"),
        transform_axis_coordinate(box[1], y_map, f"{field_name}.top"),
        transform_axis_coordinate(box[2], x_map, f"{field_name}.right"),
        transform_axis_coordinate(box[3], y_map, f"{field_name}.bottom"),
    )


def transform_axis_coordinate(
    value: int,
    coordinate_map: Sequence[Tuple[int, int, int]],
    field_name: str,
) -> int:
    for original_start, original_end, transformed_start in coordinate_map:
        if original_start <= value <= original_end:
            return transformed_start + value - original_start
    raise ValueError(f"{field_name} coordinate {value} is outside compression map {coordinate_map}.")


def resize_montage_if_needed(
    image: Image.Image,
    transformed_boxes: Sequence[BoxXYXY],
    montage_max_side: int,
) -> Tuple[Image.Image, Dict[str, Any]]:
    max_side = max(image.width, image.height)
    if max_side <= montage_max_side:
        return image, {"resized": False, "scale": 1.0, "boxes_before_resize": [list(box) for box in transformed_boxes]}
    scale = montage_max_side / max_side
    target_width = max(1, int(round(image.width * scale)))
    target_height = max(1, int(round(image.height * scale)))
    return image.resize((target_width, target_height)), {
        "resized": True,
        "scale": scale,
        "boxes_before_resize": [list(box) for box in transformed_boxes],
    }


def crop_xyxy(image_pil: Image.Image, box: BoxXYXY) -> Image.Image:
    return image_pil.crop(box)


def image_to_base64(image_pil: Image.Image) -> str:
    buffer = BytesIO()
    image_pil.convert("RGB").save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def evidence_candidate_to_dict(candidate: EvidenceCandidate) -> Dict[str, Any]:
    return {
        "phrase": candidate.phrase,
        "source_backend": candidate.source_backend,
        "source_node_index": candidate.source_node_index,
        "source_bbox_xywh": list(candidate.source_bbox_xywh),
        "observation_bbox_xyxy": list(candidate.observation_bbox_xyxy),
        "evidence_bbox_xyxy": list(candidate.evidence_bbox_xyxy),
        "vlm_decision": candidate.vlm_decision,
        "vlm_yes_probability": candidate.vlm_yes_probability,
        "vlm_no_probability": candidate.vlm_no_probability,
        "vlm_yes_logprob": candidate.vlm_yes_logprob,
        "vlm_no_logprob": candidate.vlm_no_logprob,
        "refinement": candidate.refinement,
        "langsam_has_box": candidate.langsam_has_box,
        "langsam_box_count": candidate.langsam_box_count,
        "langsam_score": candidate.langsam_score,
        "tool_disagreement_tags": list(candidate.tool_disagreement_tags),
        "combined_score": candidate.combined_score,
    }


def deduplicate_phrases(phrases: Sequence[str]) -> List[str]:
    deduplicated: List[str] = []
    seen: set[str] = set()
    for phrase in phrases:
        clean_phrase = phrase.strip()
        if clean_phrase == "":
            continue
        key = clean_phrase.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(clean_phrase)
    return deduplicated


def build_evidence_memory_question(question: str) -> str:
    clean_question = question.strip()
    if clean_question == "":
        raise ValueError("Evidence memory final question must not be empty.")
    return (
        "The image is a compact evidence montage. It preserves the original left-right "
        "and top-bottom order of retained evidence while removing empty gaps.\n"
        f"{clean_question}"
    )
