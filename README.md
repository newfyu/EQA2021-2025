# EQA 2021-2025
[中文说明](README_ZH.md)

This repo uses the EQA exam set to evaluate multimodal LLMs on clinical laboratory morphology (blood cells, parasites, urine sediment) from 2021-2025.

## Overview
- External Quality Assessment (EQA) set from the National Health Commission’s clinical lab center; includes morphological exam items for blood cells, parasites, and urine sediment across 2021-2025.  
- Per year: 30 blood-cell images, 15 parasite images, 15 urine-sediment images.  
- Unified tooling: `eval.py` batches model inference; `score_results.py` auto-grades answers with keyword matching.

## Data Layout
- `2021`-`2025`: Raw images grouped by year; subfolders are categories (血细胞/寄生虫/尿沉渣).  
- `eqa_annotations.jsonl`: One JSON object per line with `file_path`, `keywords`, and brief description.  
- `configs/`: Model config samples (e.g., `gpt_config.json`, `qwen_config.json`, `lingjian_config.json`).  
- `eval.py`: Entry point to call models on all items.  
- `results/`: Raw model outputs written by `eval.py`.  
- `score_results.py`: Keyword-based scoring.  
- `scores/`: Scoring outputs written by `score_results.py`.

## Evaluation Workflow
1) Install deps  
```bash
python -m pip install --upgrade openai pillow
```  
Use Python 3.9+ (virtual env recommended).

2) Prepare a config (`configs/*.json`)  
- Key fields:  
  - `model`: Model or route name (e.g., `openai/gpt-5.1`, `qwen-vl`).  
  - `base_url`: API gateway.  
  - `api_key` or `api_key_env`: Inline key or env var name.  
  - `prompts`: List of prompts; each image is queried with all prompts, concatenated with newlines.  
  - Others: `stream`, `temperature`, `image_input` (`image` or `image_url`), `max_pixels` (downscale cap), `text_first`, `strip_think_tag`, `extra_headers_env/extra_headers/extra_body`.  
- Example (`configs/gpt_config.json` excerpt):  
```json
{
  "name": "gpt",
  "model": "openai/gpt-5.1",
  "base_url": "https://openrouter.ai/api/v1",
  "api_key_env": "OPENROUTER_API_KEY",
  "prompts": ["图中箭头所指（或中间）的目标是什么，中文回答"],
  "output_filename": "gpt_results.json",
  "image_input": "image_url",
  "stream": false,
  "temperature": 0.6,
  "max_pixels": 802816
}
```

3) Export your key  
```bash
export OPENROUTER_API_KEY=your_key_here  # matches api_key_env
```

4) Run evaluation  
```bash
python eval.py -c configs/gpt_config.json
```  
- Writes `results/<output_filename>`. If the file already exists, previously completed images are skipped (resume-friendly).  
- Supports streaming responses (`stream: true`) and multi-prompt concatenation.

5) Score results  
```bash
python score_results.py --results-path results/gpt_results.json
```  
- Outputs `scores/gpt_results.json` (same filename as input).  
- `stats` includes overall accuracy, missing responses, and accuracy by year/category; `details` lists per-item hit/miss keywords.

## Annotation Format
- File: `eqa_annotations.jsonl`  
- Example line:  
```json
{"file_path": "2021/寄生虫/全国寄生虫形态学检查室间质量评价图（2021）_3e05fe7f_image_002.png", "concise": "图中箭头所指为疟原虫裂殖体", "keywords": ["疟原虫|裂殖体"]}
```  
- `keywords`: use `|` to denote synonyms; hitting any token in a group counts as correct.

## Notes
- Image input: `image` embeds base64 in the request body; `image_url` sends a data URL. Switch if your gateway requires URLs.  
- Long runs: `eval.py` reuses existing result files for checkpointing.  
- Custom models: add a new config, set `prompts`, and choose a unique `output_filename` to keep results separate.
