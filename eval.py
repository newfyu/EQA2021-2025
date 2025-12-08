from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openai import OpenAI
from PIL import Image

from score_results import score_file

BASE_DIR = Path(__file__).resolve().parent
ANNOTATIONS_PATH = BASE_DIR / "eqa_annotations.jsonl"
RESULTS_DIR = BASE_DIR / "results"
DEFAULT_SYSTEM_PROMPT = "你是一个检验医学专家，仔细分析图片，不要遗漏任何异常"
DEFAULT_MAX_PIXELS = 802816


@dataclass
class EvalConfig:
    name: str
    model: str
    base_url: str
    api_key: str
    prompts: List[str]
    output_filename: str
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    stream: bool = False
    temperature: float = 0.0
    max_pixels: int = DEFAULT_MAX_PIXELS
    image_input: str = "image_url"  # image_url | image
    text_first: bool = True
    strip_think_tag: bool = False
    extra_headers_env: Dict[str, str] = field(default_factory=dict)
    extra_headers: Dict[str, str] = field(default_factory=dict)
    extra_body: Dict[str, Any] = field(default_factory=dict)


def resolve_api_key(data: Dict[str, Any]) -> str:
    api_key_env = data.get("api_key_env")
    api_key = data.get("api_key") or ""
    if api_key_env:
        api_key = os.getenv(api_key_env, api_key)
    if not api_key:
        hint = f"请设置环境变量 {api_key_env}" if api_key_env else "请在配置中提供 api_key"
        raise ValueError(f"API key 为空，{hint}")
    return api_key


def _string_dict(raw: Dict[str, Any]) -> Dict[str, str]:
    return {str(k): str(v) for k, v in (raw or {}).items() if isinstance(k, str) and isinstance(v, str)}


def load_config(path: Path) -> EvalConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    name = data.get("name") or path.stem
    prompts = data.get("prompts")
    if not prompts or not isinstance(prompts, list):
        raise ValueError("配置 prompts 必须是非空列表")

    api_key = resolve_api_key(data)
    output_filename = data.get("output_filename") or f"{name}_results.json"

    return EvalConfig(
        name=name,
        model=data["model"],
        base_url=data.get("base_url", "https://api.openai.com/v1"),
        api_key=api_key,
        prompts=prompts,
        output_filename=output_filename,
        system_prompt=data.get("system_prompt", DEFAULT_SYSTEM_PROMPT),
        stream=bool(data.get("stream", False)),
        temperature=float(data.get("temperature", 0.0)),
        max_pixels=int(data.get("max_pixels", DEFAULT_MAX_PIXELS)),
        image_input=data.get("image_input", "image_url"),
        text_first=bool(data.get("text_first", True)),
        strip_think_tag=bool(data.get("strip_think_tag", False)),
        extra_headers_env=_string_dict(data.get("extra_headers_env", {})),
        extra_headers=_string_dict(data.get("extra_headers", {})),
        extra_body=data.get("extra_body") or {},
    )


def limit_image_with_pixels(img: Image.Image, max_pixels: int) -> Image.Image:
    width, height = img.size
    if max_pixels is None or max_pixels <= 0 or width * height <= max_pixels:
        return img

    ratio = width / height
    height_scaled = math.sqrt(max_pixels / ratio)
    width_scaled = height_scaled * ratio
    return img.resize((int(width_scaled), int(height_scaled)), Image.Resampling.BILINEAR)


def encode_image(image_path: Path, max_pixels: int) -> str:
    with Image.open(image_path) as img:
        processed_image = limit_image_with_pixels(img, max_pixels)
        buffer = io.BytesIO()
        processed_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def build_headers(config: EvalConfig) -> Dict[str, str]:
    headers = dict(config.extra_headers)
    for key, env_var in config.extra_headers_env.items():
        value = os.getenv(env_var)
        if value:
            headers[key] = value
    return headers


def build_user_content(image_base64: str, prompt: str, config: EvalConfig) -> List[Dict[str, Any]]:
    image_payload: Dict[str, Any]
    if config.image_input == "image":
        image_payload = {"type": "image", "image": f"data:image/png;base64,{image_base64}"}
    else:
        image_payload = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}}

    text_part = {"type": "text", "text": prompt}
    if config.text_first:
        return [text_part, image_payload]
    return [image_payload, text_part]


def append_content(parts: List[str], delta_content: Any) -> None:
    if isinstance(delta_content, str):
        parts.append(delta_content)
    elif isinstance(delta_content, list):
        for part in delta_content:
            if isinstance(part, dict):
                text = part.get("text")
                if text:
                    parts.append(text)


def extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                text_value = part.get("text")
                if text_value:
                    texts.append(text_value)
        return "".join(texts).strip()
    return ""


def post_process_response(text: str, config: EvalConfig) -> str:
    response = (text or "").strip()
    if config.strip_think_tag and "</think>" in response:
        response = response.split("</think>", 1)[1].strip()
    return response


def ask_model(client: OpenAI, image_base64: str, prompt: str, config: EvalConfig) -> str:
    user_content = build_user_content(image_base64, prompt, config)
    messages = [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": user_content},
    ]

    headers = build_headers(config)
    kwargs: Dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
    }
    if headers:
        kwargs["extra_headers"] = headers
    if config.extra_body:
        kwargs["extra_body"] = config.extra_body

    if config.stream:
        stream = client.chat.completions.create(stream=True, **kwargs)
        parts: List[str] = []
        for chunk in stream:
            if chunk is None or not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                append_content(parts, delta.content)
        return post_process_response("".join(parts), config)

    response = client.chat.completions.create(**kwargs)
    choices = response.choices
    if not choices:
        return ""

    return post_process_response(extract_text(choices[0].message.content), config)


def load_annotations(path: Path) -> Tuple[List[Tuple[int, Dict[str, Any]]], List[Dict[str, Any]]]:
    items: List[Tuple[int, Dict[str, Any]]] = []
    errors: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append((line_number, json.loads(line)))
            except json.JSONDecodeError as exc:
                errors.append({"line_number": line_number, "error": f"JSON decode error: {exc}", "raw_line": line})
    return items, errors


def run_single(item: Dict[str, Any], config: EvalConfig, client: OpenAI) -> Dict[str, Any]:
    if not config.prompts:
        raise ValueError("prompts list must not be empty")

    relative_path = item.get("file_path")
    if not relative_path:
        raise ValueError("file_path is missing in annotation")

    image_path = BASE_DIR / relative_path
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")

    image_base64 = encode_image(image_path, config.max_pixels)
    responses: List[str] = []
    for prompt in config.prompts:
        responses.append(ask_model(client, image_base64=image_base64, prompt=prompt, config=config))

    merged_response = "\n\n".join(responses)
    return {"file_path": relative_path, "response": merged_response}


def load_existing_results(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data.get("results", [])
        if isinstance(data, list):
            return data
    except Exception:
        return []
    return []


def write_results(
    results: List[Dict[str, Any]],
    parse_errors: List[Dict[str, Any]],
    config: EvalConfig,
    output_path: Path,
) -> None:
    merged = list(results) + list(parse_errors)
    merged.sort(key=lambda item: item.get("line_number") or item.get("file_path") or "")
    merged_with_prompts: List[Dict[str, Any]] = []
    for item in merged:
        item_copy = dict(item)
        item_copy.setdefault("prompts", config.prompts)
        merged_with_prompts.append(item_copy)

    payload = {
        "prompts": config.prompts,
        "model": config.model,
        "generated_at": datetime.now().isoformat(),
        "config_name": config.name,
        "results": merged_with_prompts,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate(config: EvalConfig) -> Path:
    annotations, parse_errors = load_annotations(ANNOTATIONS_PATH)
    if not annotations and parse_errors:
        raise ValueError(f"No valid annotations found in {ANNOTATIONS_PATH}")
    if parse_errors:
        print(f"发现 {len(parse_errors)} 条 JSON 解析失败的记录，将直接写入结果。")

    output_path = RESULTS_DIR / config.output_filename

    client = OpenAI(api_key=config.api_key, base_url=config.base_url)
    existing_results = load_existing_results(output_path)
    result_map: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for item in existing_results:
        if "file_path" in item:
            result_map[("file", item["file_path"])] = item

    done_file_paths = {
        key[1]
        for key, value in result_map.items()
        if key[0] == "file" and value.get("response")
    }

    total = len(annotations)
    print(f"配置: {config.name}，模型: {config.model}")
    print(f"总计 {total} 条有效记录，已完成 {len(done_file_paths)} 条，待处理 {total - len(done_file_paths)} 条")

    for idx, (line_number, annotation) in enumerate(annotations, 1):
        file_path = annotation.get("file_path")
        if file_path in done_file_paths:
            print(f"[{idx}/{total}] 跳过已完成: {file_path}")
            continue

        print(f"[{idx}/{total}] 处理 {file_path} ...")
        try:
            result = run_single(annotation, config, client)
            result["line_number"] = line_number
            result_map[("file", file_path)] = result
            print(f"[{idx}/{total}] 完成")
        except Exception as exc:
            result = {"file_path": file_path, "error": str(exc), "line_number": line_number}
            result_map[("file", file_path)] = result
            print(f"[{idx}/{total}] 出错: {exc}")

        write_results(list(result_map.values()), parse_errors, config, output_path)

    write_results(list(result_map.values()), parse_errors, config, output_path)
    print(f"已写入结果到 {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="统一的 EQA 评估入口")
    parser.add_argument("-c", "--config", type=Path, required=True, help="模型配置 JSON 路径，例如 gpt_config.json")
    args = parser.parse_args()

    config = load_config(args.config)
    results_path = evaluate(config)
    score_path = score_file(results_path)
    print(f"评分完成，写入 {score_path}")


if __name__ == "__main__":
    main()
