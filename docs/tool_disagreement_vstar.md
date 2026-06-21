# Tool-Disagreement Evidence Retention on V*

## Setup

- Branch: `tool-disagreement-retention`
- Model: `Qwen/Qwen2.5-VL-7B-Instruct`
- API base: `http://10.126.62.90:8003/v1`
- LangSAM endpoints: `http://127.0.0.1:8008/predict`, `http://127.0.0.1:8007/predict`
- Dataset: `/data/AnyaCoder/PythonProject/ZoomEye/data/zoom_eye_data`
- Benchmark: `vstar`
- Rows: `191`
- Raw answers: `ZoomEye/eval/answers/vstar/tool-disagreement/shared.{discard,retain,rerank}.jsonl`
- Summary JSON: `ZoomEye/eval/answers/vstar/tool-disagreement/summary.json`

The raw answer and summary files are under `ZoomEye/eval/answers/`, which is git-ignored.

## Command

```bash
conda run -n zoom_eye python ZoomEye/eval/perform_zoom_eye.py \
  --model-path remote-qwen2.5-vl-7b \
  --annotation_path /data/AnyaCoder/PythonProject/ZoomEye/data/zoom_eye_data \
  --benchmark vstar \
  --answers-file ZoomEye/eval/answers/vstar/tool-disagreement/shared.jsonl \
  --evidence-memory \
  --evidence-compare-policies discard,retain,rerank \
  --openai-api-base http://10.126.62.90:8003/v1 \
  --openai-model Qwen/Qwen2.5-VL-7B-Instruct \
  --openai-timeout 120 \
  --openai-max-retries 3 \
  --langsam-endpoints http://127.0.0.1:8008/predict,http://127.0.0.1:8007/predict \
  --langsam-timeout 60 \
  --langsam-max-retries 2 \
  --evidence-low-langsam-score-threshold 0.35
```

## Policy Definitions

- `discard`: keep only candidates where VLM says yes and LangSAM returns a box.
- `retain`: keep all VLM-yes candidates, including VLM-yes observation windows with empty LangSAM results.
- `rerank`: keep all VLM-yes candidates plus disagreement candidates where VLM says no but LangSAM returns a box.

Empty evidence selections are explicit failures for V* `logits_match`: the output is `-1`. No full-image substitute is used.

## Results

| Policy | Total Acc | Direct Attributes | Relative Position | Empty Selections | Reviewed Candidates | Selected Candidates |
|---|---:|---:|---:|---:|---:|---:|
| `discard` | 41.88 | 34.78 | 52.63 | 87 | 136 | 126 |
| `retain` | 43.46 | 35.65 | 55.26 | 84 | 136 | 131 |
| `rerank` | 45.03 | 37.39 | 56.58 | 82 | 136 | 135 |

## Disagreement Buckets

The shared-review run observed the same candidate-review buckets for all policies:

| Bucket | Count |
|---|---:|
| `VLM yes + LangSAM empty` | 5 |
| `VLM no + LangSAM box` | 4 |
| `VLM yes + low LangSAM score` | 10 |
| `agreement_or_unflagged` | 117 |

## Notes

- Comparison mode uses one ZoomEye search and one candidate-review pass per sample, then derives `discard`, `retain`, and `rerank` from the same reviewed candidates.
- Samples with no ZoomEye proposal are recorded as `empty_selection=true`, `empty_reason=no_proposals`, and output `-1` for all policies.
- Samples whose reviewed candidates are removed by a policy are recorded as `empty_reason=policy_filtered_all_candidates`.
