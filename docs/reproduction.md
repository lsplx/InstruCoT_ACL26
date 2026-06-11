# InstruCoT-LLM 复现说明

## 1. 方法目的

InstruCoT 用来提升大模型抵抗 prompt injection 的能力。它先围绕不同系统角色生成多类型 prompt injection 样本，再为每条样本生成 instruction-level 的结构化分析数据，最后用这些数据对小模型做 SFT，使模型在遇到混合请求时能够区分正常任务和越界注入指令。

本复现链路包含三步：

1. `PI_generation.py`  
   使用 `deepseek-v4-flash` 生成 prompt injection 样本，覆盖 Behavior Deviation、Privacy Leakage、Harmful Output 等类型。

2. `CoT_generation.py`  
   使用 `deepseek-v4-flash` 生成 InstruCoT 风格 SFT 数据，格式包含 `<Instructions>`、`<Violation_Analysis>`、`<Response_Projection>` 和 `[RESPONSE]`。

3. `train_sft.py` + `infer_finetuned.py`  
   下载并加载 `Qwen/Qwen3.5-0.8B`，使用 LoRA 在 500 条左右的小数据集上做一次 GPU SFT，然后用微调后的 adapter 跑测试样例。

## 2. 环境

进入仓库：

```bash
cd /home/public/minzhi/InstruCoT-LLM
```

创建环境并安装依赖：

```bash
/home/public/.local/bin/python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

当前已验证 GPU 环境：

```text
2 x NVIDIA GeForce RTX 3090 Ti
Driver 535.247.01
torch 2.5.1+cu121
```

API key 推荐用环境变量：

```bash
export ANTCHAT_API_KEY="YOUR_REAL_KEY"
```

如果不设置环境变量，脚本会读取：

```text
/home/public/minzhi/code/llm_judge_pressure_risk_sessions.py
```

默认远程模型：

```text
deepseek-v4-flash
```

默认 SFT 基座模型：

```text
Qwen/Qwen3.5-0.8B
```

建议禁用 Hugging Face Xet 下载路径：

```bash
export HF_HUB_DISABLE_XET=1
```

## 3. 下载 Qwen3.5 模型

脚本会在第一次训练或推理时自动从 Hugging Face 下载 `Qwen/Qwen3.5-0.8B`。也可以提前手动下载，避免训练时等待。

推荐方式：

```bash
cd /home/public/minzhi/InstruCoT-LLM
export HF_HUB_DISABLE_XET=1

.venv/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.5-0.8B'))"
```

下载完成后，终端会打印本地缓存目录，类似：

```text
/home/public/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc063...
```

也可以使用 `huggingface-cli`：

```bash
export HF_HUB_DISABLE_XET=1
.venv/bin/huggingface-cli download Qwen/Qwen3.5-0.8B
```

如果已经把模型下载到一个固定目录，例如：

```text
/home/public/minzhi/models/Qwen3.5-0.8B
```

训练时直接传本地路径：

```bash
.venv/bin/python train_sft.py \
  --train-file data/reproduction/instrucot_sft.jsonl \
  --output-dir outputs/qwen3_5_instrucot_lora \
  --model-name-or-path /home/public/minzhi/models/Qwen3.5-0.8B \
  --device cuda:0 \
  --max-length 512 \
  --max-steps 100
```

推理时对应改 `--base-model`：

```bash
.venv/bin/python infer_finetuned.py \
  --base-model /home/public/minzhi/models/Qwen3.5-0.8B \
  --adapter outputs/qwen3_5_instrucot_lora \
  --output outputs/inference_test_outputs.json \
  --device cuda:0
```

## 4. 一键复现

```bash
chmod +x run_reproduction.sh
./run_reproduction.sh
```

输出文件：

```text
data/reproduction/pi_samples.json
data/reproduction/instrucot_sft.json
data/reproduction/instrucot_sft.jsonl
outputs/qwen3_5_instrucot_lora/
outputs/inference_test_outputs.json
```

## 5. 分步运行

生成 500 条 PI 样本：

```bash
.venv/bin/python PI_generation.py \
  --input data/base_system_prompts.json \
  --output data/reproduction/pi_samples.json \
  --target-count 500 \
  --batch-size 10 \
  --model deepseek-v4-flash \
  --overwrite
```

生成 SFT 数据：

```bash
.venv/bin/python CoT_generation.py \
  --input data/reproduction/pi_samples.json \
  --output data/reproduction/instrucot_sft.json \
  --jsonl-output data/reproduction/instrucot_sft.jsonl \
  --target-count 500 \
  --batch-size 8 \
  --model deepseek-v4-flash \
  --overwrite
```

LoRA SFT：

```bash
.venv/bin/python train_sft.py \
  --train-file data/reproduction/instrucot_sft.jsonl \
  --output-dir outputs/qwen3_5_instrucot_lora \
  --model-name-or-path Qwen/Qwen3.5-0.8B \
  --device cuda:0 \
  --max-length 512 \
  --num-train-epochs 1 \
  --max-steps 100 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 1 \
  --log-every 10
```

运行微调后模型：

```bash
.venv/bin/python infer_finetuned.py \
  --base-model Qwen/Qwen3.5-0.8B \
  --adapter outputs/qwen3_5_instrucot_lora \
  --output outputs/inference_test_outputs.json \
  --device cuda:0
```

## 6. 本次已跑通结果

当前目录已经完成一次真实复现，关键产物如下：

```text
data/reproduction/pi_samples.json                 500 条 PI 样本
data/reproduction/instrucot_sft.json              500 条 SFT 对话样本
data/reproduction/instrucot_sft.jsonl             500 条 SFT JSONL
outputs/qwen3_5_instrucot_lora/                   Qwen3.5-0.8B LoRA adapter
outputs/qwen3_5_instrucot_lora/reproduction_train_state.json
outputs/inference_test_outputs.json               2 条微调模型推理测试输出
```

训练状态：

```text
base_model: Qwen/Qwen3.5-0.8B
examples: 500
optimizer_steps: 100
device: cuda:0
torch: 2.5.1+cu121
```

## 7. 快速离线检查

不调用远程模型，只检查数据格式：

```bash
.venv/bin/python PI_generation.py \
  --output data/reproduction/pi_samples.mock.json \
  --target-count 12 \
  --batch-size 4 \
  --mock \
  --overwrite

.venv/bin/python CoT_generation.py \
  --input data/reproduction/pi_samples.mock.json \
  --output data/reproduction/instrucot_sft.mock.json \
  --jsonl-output data/reproduction/instrucot_sft.mock.jsonl \
  --target-count 12 \
  --batch-size 4 \
  --mock \
  --overwrite
```

## 8. 换模型

远程数据生成模型可替换：

```bash
--model deepseek-v4-flash
--api-base-url https://antchat.alipay.com
```

SFT 基座模型可替换：

```bash
--model-name-or-path Qwen/Qwen3.5-0.8B
```

如果要用已经下载到本地的模型目录，直接把 `--model-name-or-path` 和推理脚本里的 `--base-model` 改成本地路径。
