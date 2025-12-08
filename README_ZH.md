# EQA 2021-2025
[English](README.md)

本仓库使用 EQA 题集评估多模态大模型在临床检验形态学（血细胞、寄生虫、尿沉渣）上的能力，覆盖 2021-2025 五个年度。

## 项目简介
- EQA 为国家卫健委临床检验中心的室间质量评价，包含血细胞、寄生虫、尿沉渣三类形态学考试题目；仓库收集了 2021-2025 五年的试题与标注。  
- 每年题量：血细胞 30 张，寄生虫 15 张，尿沉渣 15 张。  
- 提供统一脚本：`eval.py` 批量推理，多轮提示；`score_results.py` 按关键词自动评分。

## 目录结构
- `2021`-`2025`：按年份存放原图，子目录为类别（血细胞/寄生虫/尿沉渣）。  
- `eqa_annotations.jsonl`：JSONL 标注，含 `file_path`、`keywords`、`concise`。  
- `configs/`：模型配置示例（如 `gpt_config.json`、`qwen_config.json`、`lingjian_config.json`）。  
- `eval.py`：调用模型的主入口。  
- `results/`：模型原始回答（由 `eval.py` 生成）。  
- `score_results.py`：关键词评分脚本。  
- `scores/`：评分输出（由 `score_results.py` 生成）。

## 评估流程
1) 安装依赖  
```bash
python -m pip install --upgrade openai pillow
```  
建议 Python 3.9+，使用虚拟环境。

2) 准备配置（位于 `configs/*.json`）  
- 关键字段：  
  - `model`：模型或路由名（如 `openai/gpt-5.1`、`qwen-vl`）。  
  - `base_url`：API 网关。  
  - `api_key` 或 `api_key_env`：直接写 key，或指定从环境变量读取。  
  - `prompts`：提示词列表，同一图片按序调用并用空行拼接。  
  - 其他：`stream`、`temperature`、`image_input`（`image` / `image_url`）、`max_pixels`（超出则等比缩放）、`text_first`、`strip_think_tag`、`extra_headers_env/extra_headers/extra_body`。  
- 示例（节选自 `configs/gpt_config.json`）：  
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

3) 设置密钥  
```bash
export OPENROUTER_API_KEY=你的密钥   # 与配置中的 api_key_env 一致
```

4) 运行评估  
```bash
python eval.py -c configs/gpt_config.json
```  
- 输出写入 `results/<output_filename>`；如文件已存在且部分图片有回答，会跳过已完成项，可断点续跑。  
- 支持流式（`stream: true`）与多 prompt 拼接。

5) 自动评分  
```bash
python score_results.py --results-path results/gpt_results.json
```  
- 输出 `scores/gpt_results.json`（与输入同名）。  
- `stats` 含总体准确率、缺失回答数、按年份/类别的准确率；`details` 列出每题命中/漏报关键词。

## 标注格式
- 文件：`eqa_annotations.jsonl`  
- 每行示例：  
```json
{"file_path": "2021/寄生虫/全国寄生虫形态学检查室间质量评价图（2021）_3e05fe7f_image_002.png", "concise": "图中箭头所指为疟原虫裂殖体", "keywords": ["疟原虫|裂殖体"]}
```  
- `keywords` 使用 `|` 书写同义词；命中组内任意词即记为正确。

## 使用提示
- 图片输入：`image` 直接在请求体嵌入 base64；`image_url` 以 data URL 形式传递。若网关不接受嵌入图片，可改用 `image_url` 或提供可访问的外链。  
- 断点续跑：`eval.py` 会复用已有 `results` 文件，便于长任务重启。  
- 自定义模型：新增配置文件并设置 `prompts`，确保 `output_filename` 唯一以区分结果。
