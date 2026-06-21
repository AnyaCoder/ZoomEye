import base64
from copy import deepcopy
from io import BytesIO
import math
import time
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import requests
from transformers import AutoTokenizer

from ZoomEye.tree import Node
from ZoomEye.utils import (
    expand2square,
    extract_targets,
    merge_bbox_list,
    split_targets_sentence,
    union_all_bboxes,
    visualize_bbox_and_arrow,
)


BOX_COLOR = "red"


class RemoteQwenVLZoomModel:
    def __init__(
        self,
        api_base: str,
        model_name: str,
        timeout: float,
        max_retries: int,
        patch_scale: float,
        bias_value: float,
        input_size: int,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout
        self.max_retries = max_retries
        self.patch_scale = patch_scale
        self.bias_value = bias_value
        self.input_size = (input_size, input_size)
        self.background_color = (255, 255, 255)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.index_yes = self._single_token_id("Yes")
        self.index_no = self._single_token_id("No")
        self.prompts = {
            "global": {
                "latent_prompt": "According to your common sense knowledge and the content of image, is it possible to find a {} by further zooming in the image? Answer Yes or No.",
                "existence_prompt": "Is there a {} in the image? Answer Yes or No.",
                "answering_prompt": "Question: {}\nCould you answer the question based on the available visual information? Answer Yes or No.",
            },
            "zoom": {
                "latent_prompt": "According to your common sense knowledge and the content of the zoomed-in view, along with its location in the image, is it possible to find a {} by further zooming in the current view? Answer Yes or No.",
                "existence_prompt": "Is there a {} in the zoomed-in view? Answer Yes or No.",
                "answering_prompt": "Question: {}\nCould you answer the question based on the available visual information? Answer Yes or No.",
            },
        }

    def get_confidence_weight(self, node: Node, max_depth: int) -> float:
        coeff = (1 - self.bias_value) / (max_depth ** 2)
        return coeff * (node.depth**2) + self.bias_value

    def generate_visual_cues_using_ic(self, ic_examples: Dict[str, Any], question: str, split_tag: str = r" and |, ") -> List[str]:
        messages: List[Dict[str, Any]] = []
        question_template = ic_examples["question_template"]
        for example_question, example_response in zip(ic_examples["question_list"], ic_examples["response_list"]):
            messages.append({"role": "user", "content": question_template.format(example_question)})
            messages.append({"role": "assistant", "content": example_response})
        final_prompt = (
            f"{question_template.format(question)}\n"
            'Respond in exactly this format: "So I need the information about the following objects: <object phrases>."'
        )
        messages.append({"role": "user", "content": final_prompt})
        response = self._post_chat(messages=messages, max_tokens=256, logprobs=False)
        text = self._response_text(response)
        targets_sentence = extract_targets(text)
        if targets_sentence is None:
            raise ValueError(
                f"Could not extract visual cues from remote response: question={question}, response={text}"
            )
        return split_targets_sentence(targets_sentence, split_tag)

    def filter_visual_cues(
        self,
        image_pil: Image.Image,
        targets: List[str],
        root_node: Node,
        decomposed_question_template: str,
        answering_confidence_threshold_upper: float,
        show_value: bool = False,
    ) -> List[str]:
        ret: List[str] = []
        if len(targets) <= 1:
            return targets[:]
        for target in targets:
            if target.startswith("all "):
                ret.append(target)
                continue
            confidence = self.get_confidence_value(
                node=root_node,
                image_pil=image_pil,
                confidence_type="answering",
                input_ele=decomposed_question_template.format(target),
            )
            if show_value:
                print(target, confidence)
            if confidence < answering_confidence_threshold_upper:
                ret.append(target)
        return ret

    def get_confidence_value(self, node: Node, image_pil: Image.Image, confidence_type: str, input_ele: str) -> float:
        if confidence_type not in {"existence", "latent", "answering"}:
            raise ValueError(f"Invalid confidence_type: {confidence_type}")
        image_list = self.process_nodes_to_image_list([node], image_pil)
        prompt_tag = self.get_prompt_tag(image_list)
        prompt = (
            f"{self.prompts[prompt_tag][f'{confidence_type}_prompt'].format(input_ele)}\n"
            "You must answer with exactly one word: Yes or No. Do not answer the underlying visual question."
        )
        response = self._post_chat(
            messages=[
                {"role": "system", "content": "You are a binary visual verifier. You only output Yes or No."},
                {"role": "user", "content": self._content_from_images_and_text(image_list, prompt)},
            ],
            max_tokens=1,
            logprobs=True,
            logit_bias={self.index_yes: 100, self.index_no: 100},
        )
        return self._yes_no_confidence(response)

    def free_form_using_nodes(
        self,
        image_pil: Image.Image,
        question: str,
        searched_nodes: List[Node],
        return_zoomed_view: bool = False,
    ) -> Any:
        image_list = self.process_nodes_to_image_list(searched_nodes, image_pil)
        response = self._post_chat(
            messages=[{"role": "user", "content": self._content_from_images_and_text(image_list, question)}],
            max_tokens=256,
            logprobs=False,
        )
        text = self._response_text(response)
        if return_zoomed_view:
            return {"text": text, "output_image": image_list[1] if len(image_list) > 1 else image_list[0]}
        return text

    def multiple_choices_inference(self, image_pil: Image.Image, question: str, options: List[str], searched_nodes: List[Node]) -> int:
        image_list = self.process_nodes_to_image_list(searched_nodes, image_pil)
        losses = [
            self._option_negative_log_likelihood(image_list=image_list, question=question, option=option)
            for option in options
        ]
        return int(np.argmin(losses))

    def multiple_choices_inference_on_image(self, image_pil: Image.Image, question: str, options: List[str]) -> int:
        losses = [
            self._option_negative_log_likelihood(image_list=[image_pil], question=question, option=option)
            for option in options
        ]
        return int(np.argmin(losses))

    def free_form_using_image(self, image_pil: Image.Image, question: str) -> str:
        response = self._post_chat(
            messages=[{"role": "user", "content": self._content_from_images_and_text([image_pil], question)}],
            max_tokens=256,
            logprobs=False,
        )
        return self._response_text(response)

    def score_yes_no_image(self, image_pil: Image.Image, prompt: str) -> Dict[str, float | str]:
        response = self._post_chat(
            messages=[
                {"role": "system", "content": "You are a binary visual verifier. You only output Yes or No."},
                {"role": "user", "content": self._content_from_images_and_text([image_pil], prompt)},
            ],
            max_tokens=1,
            logprobs=True,
            logit_bias={self.index_yes: 100, self.index_no: 100},
        )
        return self._yes_no_distribution(response)

    def process_nodes_to_image_list(self, nodes: List[Node], image_pil: Image.Image) -> List[Image.Image]:
        square_image, left, top = expand2square(image_pil, self.background_color)
        if self._is_root_only(nodes):
            return [deepcopy(image_pil)]
        if len(nodes) == 0 or self._include_root(nodes):
            return [deepcopy(image_pil)]

        resized_bboxes = [
            self.get_patch(node.state.bbox, image_pil.width, image_pil.height, patch_size=self.input_size[0], patch_scale=self.patch_scale)
            for node in nodes
        ]
        resized_bboxes = merge_bbox_list(resized_bboxes, threshold=0)
        full_color_bboxes = []
        for bbox in resized_bboxes:
            resized_bbox = self._get_bbox_in_square_image(bbox, left, top)
            color_bbox = self._draw_bbox_arrow_in_square_image(square_image, resized_bbox, BOX_COLOR)
            full_color_bboxes.append(color_bbox)
        union_color_bboxes = union_all_bboxes(full_color_bboxes)
        if union_color_bboxes is None:
            return [deepcopy(image_pil)]
        zoomed_view = square_image.crop(union_color_bboxes)
        original_image_with_color_bbox = square_image.crop([left, top, left + image_pil.width, top + image_pil.height])
        return [self._resize_image(original_image_with_color_bbox), zoomed_view]

    def get_prompt_tag(self, image_list: List[Image.Image]) -> str:
        if len(image_list) == 1:
            return "global"
        if len(image_list) == 2:
            return "zoom"
        raise ValueError(f"Invalid image list length: {len(image_list)}")

    def get_patch(
        self,
        bbox: List[int],
        image_width: int,
        image_height: int,
        patch_size: int,
        patch_scale: Optional[float],
    ) -> List[int]:
        object_width = int(np.ceil(bbox[2]))
        object_height = int(np.ceil(bbox[3]))
        object_center_x = int(bbox[0] + bbox[2] / 2)
        object_center_y = int(bbox[1] + bbox[3] / 2)
        patch_width = max(object_width, patch_size)
        patch_height = max(object_height, patch_size)
        if patch_scale is not None:
            patch_width = int(patch_width * patch_scale)
            patch_height = int(patch_height * patch_scale)
        left = max(0, object_center_x - patch_width // 2)
        right = min(left + patch_width, image_width)
        top = max(0, object_center_y - patch_height // 2)
        bottom = min(top + patch_height, image_height)
        return [left, top, right, bottom]

    def _post_chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        logprobs: bool,
        logit_bias: Optional[Dict[int, int]] = None,
        prompt_logprobs: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 20
        if logit_bias is not None:
            payload["logit_bias"] = {str(token_id): bias for token_id, bias in logit_bias.items()}
        if prompt_logprobs is not None:
            payload["prompt_logprobs"] = prompt_logprobs
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = requests.post(f"{self.api_base}/chat/completions", json=payload, timeout=self.timeout)
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"Remote Qwen request failed: status={response.status_code}, body={response.text[:2000]}, payload_keys={list(payload.keys())}"
                    )
                return response.json()
            except Exception as exc:
                last_error = exc
                print(
                    "Remote Qwen request retry",
                    {
                        "attempt": attempt + 1,
                        "max_retries": self.max_retries,
                        "api_base": self.api_base,
                        "model": self.model_name,
                        "error": str(exc),
                    },
                )
                time.sleep(1 + attempt)
        if last_error is None:
            raise RuntimeError("Remote Qwen request failed without an exception")
        raise last_error

    def _content_from_images_and_text(self, image_list: List[Image.Image], text: str) -> List[Dict[str, Any]]:
        content: List[Dict[str, Any]] = []
        for image in image_list:
            content.append({"type": "image_url", "image_url": {"url": self._image_to_data_url(image)}})
        content.append({"type": "text", "text": text})
        return content

    def _image_to_data_url(self, image: Image.Image) -> str:
        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=90)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    def _yes_no_confidence(self, response: Dict[str, Any]) -> float:
        distribution = self._yes_no_distribution(response)
        yes_probability = float(distribution["yes_probability"])
        return 2 * (yes_probability - 0.5)

    def _yes_no_distribution(self, response: Dict[str, Any]) -> Dict[str, float | str]:
        top_logprobs = self._first_token_top_logprobs(response)
        yes_logprob = self._find_token_logprob(top_logprobs, {"yes", " yes"})
        no_logprob = self._find_token_logprob(top_logprobs, {"no", " no"})
        if yes_logprob is not None and no_logprob is not None:
            yes_probability = self._softmax_first(yes_logprob, no_logprob)
            no_probability = 1.0 - yes_probability
            return {
                "decision": "yes" if yes_probability >= no_probability else "no",
                "yes_probability": yes_probability,
                "no_probability": no_probability,
                "yes_logprob": yes_logprob,
                "no_logprob": no_logprob,
            }
        raise ValueError(f"Could not compute yes/no confidence from logprobs: {response}")

    def _first_token_top_logprobs(self, response: Dict[str, Any]) -> List[Dict[str, Any]]:
        choices = response.get("choices", [])
        if len(choices) == 0:
            return []
        content_logprobs = choices[0].get("logprobs", {}).get("content", [])
        if len(content_logprobs) == 0:
            return []
        return content_logprobs[0].get("top_logprobs", [])

    def _find_token_logprob(self, top_logprobs: List[Dict[str, Any]], candidates: set[str]) -> Optional[float]:
        for item in top_logprobs:
            token = str(item.get("token", "")).strip().lower()
            if token in {candidate.strip().lower() for candidate in candidates}:
                return float(item["logprob"])
        return None

    def _response_text(self, response: Dict[str, Any]) -> str:
        choices = response.get("choices", [])
        if len(choices) == 0:
            raise ValueError(f"Remote Qwen response has no choices: {response}")
        content = choices[0].get("message", {}).get("content", "")
        if not isinstance(content, str):
            raise ValueError(f"Remote Qwen response content is not text: {response}")
        return content

    def _softmax_first(self, first_logprob: float, second_logprob: float) -> float:
        max_logprob = max(first_logprob, second_logprob)
        first = math.exp(first_logprob - max_logprob)
        second = math.exp(second_logprob - max_logprob)
        return first / (first + second)

    def _option_negative_log_likelihood(self, image_list: List[Image.Image], question: str, option: str) -> float:
        response = self._post_chat(
            messages=[
                {"role": "user", "content": self._content_from_images_and_text(image_list, question)},
                {"role": "assistant", "content": option},
            ],
            max_tokens=1,
            logprobs=False,
            prompt_logprobs=1,
        )
        prompt_logprobs = response.get("prompt_logprobs")
        if not isinstance(prompt_logprobs, list):
            raise ValueError(f"Remote Qwen response has no prompt_logprobs: option={option}, response={response}")
        option_token_ids = self.tokenizer(option, add_special_tokens=False).input_ids
        if len(option_token_ids) == 0:
            raise ValueError(f"Option tokenization is empty: option={option}")
        start_index = self._find_last_token_sequence(prompt_logprobs, option_token_ids)
        if start_index is None:
            raise ValueError(
                f"Could not locate option tokens in prompt_logprobs: option={option}, "
                f"option_token_ids={option_token_ids}, prompt_tail={self._prompt_logprob_tail(prompt_logprobs)}"
            )
        logprob_sum = 0.0
        for offset, token_id in enumerate(option_token_ids):
            item = prompt_logprobs[start_index + offset]
            if not isinstance(item, dict) or str(token_id) not in item:
                raise ValueError(
                    f"Missing option token logprob: option={option}, token_id={token_id}, "
                    f"position={start_index + offset}, item={item}"
                )
            logprob_sum += float(item[str(token_id)]["logprob"])
        return -logprob_sum / len(option_token_ids)

    def _find_last_token_sequence(self, prompt_logprobs: List[Any], token_ids: List[int]) -> Optional[int]:
        for start_index in range(len(prompt_logprobs) - len(token_ids), -1, -1):
            matched = True
            for offset, token_id in enumerate(token_ids):
                item = prompt_logprobs[start_index + offset]
                if not isinstance(item, dict) or str(token_id) not in item:
                    matched = False
                    break
            if matched:
                return start_index
        return None

    def _prompt_logprob_tail(self, prompt_logprobs: List[Any]) -> List[Any]:
        tail = []
        for item in prompt_logprobs[-40:]:
            if not isinstance(item, dict):
                tail.append(item)
                continue
            values = list(item.values())
            tail.append(values[:3])
        return tail

    def _resize_image(self, image: Image.Image) -> Image.Image:
        input_size = self.input_size[0]
        if image.width > image.height:
            return image.resize((input_size, int(image.height * input_size / image.width)))
        return image.resize((int(image.width * input_size / image.height), input_size))

    def _is_root_only(self, nodes: List[Node]) -> bool:
        return len(nodes) == 1 and nodes[0].is_root

    def _include_root(self, nodes: List[Node]) -> bool:
        return any(node.is_root for node in nodes)

    def _get_bbox_in_square_image(self, bbox: List[int], left: int, top: int) -> List[int]:
        x1, y1, x2, y2 = bbox
        return [x1 + left, y1 + top, x2 + left, y2 + top]

    def _draw_bbox_arrow_in_square_image(self, square_image: Image.Image, resized_bbox: List[int], color: str) -> List[int]:
        thickness = max(1, square_image.width // 120)
        return visualize_bbox_and_arrow(square_image, resized_bbox, color, thickness, xyxy=True)

    def _single_token_id(self, text: str) -> int:
        token_ids = self.tokenizer(text).input_ids
        if len(token_ids) != 1:
            raise ValueError(f"Expected one token for {text!r}, got token_ids={token_ids}")
        return int(token_ids[0])
