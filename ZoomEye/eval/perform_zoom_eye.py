import sys
import os
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root_dir)
from PIL import Image
import argparse
import json
import warnings
from typing import Optional, Tuple
warnings.filterwarnings("ignore")
import torch
from tqdm import tqdm
from ZoomEye.zoom_eye import get_zoom_eye_evidence_comparison, get_zoom_eye_response, get_direct_response
from ZoomEye.evidence_memory import EvidenceMemoryConfig, LangSAMConfig
from ZoomEye.zoom_model import ZoomModelGlobalLocal, ZoomModelLocal
from ZoomEye.zoom_model_internvl import ZoomModelInternvl
from ZoomEye.zoom_model_qwenvl import ZoomModelQwenVL
from ZoomEye.zoom_model_remote import RemoteQwenVLZoomModel

def get_chunk(lst, n, k):
    subarrays = [[] for _ in range(n)]
    for i in range(n):
        subarrays[i] = lst[i::n]
    return subarrays[k]

def get_basename(path):
    return os.path.basename(path)

def pop_limit_func(max_depth):
    return max_depth * 3

def parse_langsam_endpoints(raw_endpoints: str) -> Tuple[str, ...]:
    endpoints = tuple(endpoint.strip() for endpoint in raw_endpoints.split(",") if endpoint.strip())
    if len(endpoints) == 0:
        raise ValueError(f"No LangSAM endpoints parsed from: {raw_endpoints}")
    return endpoints

def parse_evidence_policies(raw_policies: str) -> Tuple[str, ...]:
    policies = tuple(policy.strip() for policy in raw_policies.split(",") if policy.strip())
    valid_policies = {"discard", "retain", "rerank"}
    invalid_policies = [policy for policy in policies if policy not in valid_policies]
    if invalid_policies:
        raise ValueError(f"Invalid evidence policies: {invalid_policies}. Valid policies: {sorted(valid_policies)}")
    if len(policies) == 0:
        raise ValueError(f"No evidence policies parsed from: {raw_policies}")
    return policies

def build_evidence_memory_config(args: argparse.Namespace) -> Optional[EvidenceMemoryConfig]:
    if not args.evidence_memory:
        return None
    if not args.model_path.startswith("remote"):
        raise ValueError(
            "Evidence memory currently requires the remote Qwen backend: "
            f"model_path={args.model_path}"
        )
    return EvidenceMemoryConfig(
        langsam=LangSAMConfig(
            endpoints=parse_langsam_endpoints(args.langsam_endpoints),
            timeout=args.langsam_timeout,
            max_retries=args.langsam_max_retries,
        ),
        policy=args.evidence_policy,
        top_k_per_phrase=args.evidence_top_k_per_phrase,
        context_pixels=args.evidence_context_pixels,
        context_max_scale=args.evidence_context_max_scale,
        montage_max_side=args.evidence_montage_max_side,
        low_langsam_score_threshold=args.evidence_low_langsam_score_threshold,
    )

def build_zoom_model(args):
    model_path = args.model_path
    if model_path.startswith("remote"):
        zoom_model = RemoteQwenVLZoomModel(
            api_base=args.openai_api_base,
            model_name=args.openai_model,
            timeout=args.openai_timeout,
            max_retries=args.openai_max_retries,
            patch_scale=1.2,
            bias_value=0.6,
            input_size=args.remote_input_size,
        )
        search_kwargs = {
            "pop_limit": pop_limit_func,
            "threshold_descrease": [0.05, 0.1, 0.2],
            "answering_confidence_threshold_lower": 0,
            "answering_confidence_threshold_upper": 0.95,
            "visual_cue_threshold": 0.6,
        }
        return zoom_model, search_kwargs

    config_path = os.path.join(model_path, "config.json")
    config = json.load(open(config_path, "r"))
    
    if "llava" in model_path.lower():
        if "anyres" in config['image_aspect_ratio']:
            zoom_model = ZoomModelGlobalLocal(model_path=model_path, conv_type="qwen_1_5", patch_scale=1.2, bias_value=0.6)
        else:
            zoom_model = ZoomModelLocal(model_path=model_path, conv_type="v1", patch_scale=None, bias_value=0.2)
        search_kwargs = {
            "pop_limit": pop_limit_func,
            "threshold_descrease": [0.1, 0.1, 0.2],
            "answering_confidence_threshold_lower": 0,
            "answering_confidence_threshold_upper": 0.6,
            "visual_cue_threshold": 0.6,
        }
    elif "internvl" in model_path.lower():
        zoom_model = ZoomModelInternvl(model_path=model_path, device="cuda:0", torch_dtype=torch.bfloat16, patch_scale=1.2)
        search_kwargs = {
            "pop_limit": pop_limit_func,
            "threshold_descrease": [0.1, 0.1, 0.2],
            "answering_confidence_threshold_lower": -0.2,
            "answering_confidence_threshold_upper": 0.2,
            "visual_cue_threshold": 0.6,
        }
    elif "qwen" in model_path.lower():
        if "32b" in model_path.lower():
            kwargs = {"load_in_8bit": True}
        else:
            kwargs = {}
        zoom_model = ZoomModelQwenVL(model_path=model_path, device="cuda:0", torch_dtype=torch.bfloat16, patch_scale=1.2, **kwargs)
        search_kwargs = {
            "pop_limit": pop_limit_func,
            "threshold_descrease": [0.05, 0.1, 0.2],
            "answering_confidence_threshold_lower": 0,
            "answering_confidence_threshold_upper": 0.95,
            "visual_cue_threshold": 0.6,
        }
    else:
        raise ValueError(f"Model {model_path} not supported")
    return zoom_model, search_kwargs

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--answers-file", type=str, default=None)
    parser.add_argument("--split-num", type=int, default=4)
    parser.add_argument("--model-path", type=str, default="/training/shz/project/ZoomEye/ckpt/InternVL2_5-8B")
    parser.add_argument("--openai-api-base", type=str, default="http://10.126.62.90:8003/v1")
    parser.add_argument("--openai-model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--openai-timeout", type=float, default=120.0)
    parser.add_argument("--openai-max-retries", type=int, default=3)
    parser.add_argument("--remote-input-size", type=int, default=448)
    parser.add_argument("--evidence-memory", action="store_true")
    parser.add_argument("--evidence-policy", type=str, choices=["discard", "retain", "rerank"], default="retain")
    parser.add_argument("--evidence-compare-policies", type=str, default=None)
    parser.add_argument("--langsam-endpoints", type=str, default="http://127.0.0.1:8008/predict,http://127.0.0.1:8007/predict")
    parser.add_argument("--langsam-timeout", type=float, default=60.0)
    parser.add_argument("--langsam-max-retries", type=int, default=2)
    parser.add_argument("--evidence-top-k-per-phrase", type=int, default=1)
    parser.add_argument("--evidence-context-pixels", type=int, default=96)
    parser.add_argument("--evidence-context-max-scale", type=float, default=1.8)
    parser.add_argument("--evidence-montage-max-side", type=int, default=1344)
    parser.add_argument("--evidence-low-langsam-score-threshold", type=float, default=0.35)
    parser.add_argument("--annotation_path", type=str, default="/training/shz/project/ZoomEye/zoom_eye_data")
    parser.add_argument("--benchmark",  type=str, choices=["vstar", "hr-bench_4k", "hr-bench_8k", "mme-realworld"], default="vstar")
    parser.add_argument("--direct-answer", action="store_true")
    args = parser.parse_args()

    model_path = args.model_path
    annoataion_path = args.annotation_path
    benchmark = args.benchmark
    split_num = args.split_num

    if args.answers_file is None:
        answers_dir = f"ZoomEye/eval/answers/{benchmark}"
        answers_dir = os.path.join(answers_dir, os.path.basename(args.model_path))
        os.makedirs(answers_dir, exist_ok=True)
        answer_tag = "zoom_eye" if not args.direct_answer else "direct_answer"
        args.answers_file = os.path.join(answers_dir, f"{answer_tag}.jsonl")
        print(args.answers_file)
    else:
        answers_dir = os.path.dirname(args.answers_file)
        if answers_dir:
            os.makedirs(answers_dir, exist_ok=True)

    zoom_model, search_kwargs = build_zoom_model(args)
    evidence_memory_config = build_evidence_memory_config(args)
    
    print(search_kwargs)

    decomposed_question_template = "What is the appearance of the {}?"  
    ic_examples_path = f"ZoomEye/ic_examples/{benchmark}.json"
    m = json.load(open(os.path.join(annoataion_path, f"{benchmark}/annotation_{benchmark}.json"), "r"))
    m = get_chunk(m, args.num_chunks, args.chunk_idx)

    comparison_files = None
    if args.evidence_compare_policies is not None:
        if not args.evidence_memory:
            raise ValueError("--evidence-compare-policies requires --evidence-memory.")
        comparison_policies = parse_evidence_policies(args.evidence_compare_policies)
        if args.answers_file is None:
            raise ValueError("--answers-file is required for evidence comparison.")
        comparison_base, comparison_ext = os.path.splitext(args.answers_file)
        comparison_files = {
            policy: open(f"{comparison_base}.{policy}{comparison_ext}", "w")
            for policy in comparison_policies
        }
    else:
        comparison_policies = tuple()

    results_file = None if comparison_files is not None else open(args.answers_file, 'w')
    for annotation in tqdm(m):
        if comparison_files is not None:
            comparison_outputs = get_zoom_eye_evidence_comparison(
                zoom_model=zoom_model,
                annotation=annotation,
                ic_examples=json.load(open(ic_examples_path, "r")),
                decomposed_question_template=decomposed_question_template,
                image_folder=os.path.join(annoataion_path, f"{benchmark}"),
                split_num=split_num,
                evidence_memory_config=evidence_memory_config,
                policies=list(comparison_policies),
                **search_kwargs,
            )
            for policy, policy_file in comparison_files.items():
                policy_annotation = dict(annotation)
                output, evidence_summary = comparison_outputs[policy]
                policy_annotation["output"] = output
                policy_annotation["evidence_memory"] = evidence_summary
                policy_file.write(json.dumps(policy_annotation) + "\n")
                policy_file.flush()
        else:
            if not args.direct_answer:
                response = get_zoom_eye_response(
                    zoom_model=zoom_model,
                    annotation=annotation,
                    ic_examples=json.load(open(ic_examples_path, "r")),
                    decomposed_question_template=decomposed_question_template,
                    image_folder=os.path.join(annoataion_path, f"{benchmark}"),
                    split_num=split_num,
                    evidence_memory_config=evidence_memory_config,
                    **search_kwargs,
                )
            else:
                response = get_direct_response(
                    zoom_model=zoom_model,
                    annotation=annotation,
                    image_folder=os.path.join(annoataion_path, f"{benchmark}"),
                )
            annotation['output'] = response
            results_file.write(json.dumps(annotation) + "\n")
            results_file.flush()
    if results_file is not None:
        results_file.close()
    if comparison_files is not None:
        for policy_file in comparison_files.values():
            policy_file.close()
