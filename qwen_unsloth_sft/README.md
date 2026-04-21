# Qwen + Unsloth + LoRA SFT 环境与训练说明

这套文件用于在你自己的目录 `/vepfs/group03/dsy` 下配置训练环境，并用 **Unsloth + LoRA** 对 **Qwen 模型**做监督微调（SFT）。

> 注意：我当前所在的 Cloud 机器没有挂载 `/vepfs/group03/dsy`，也没有可见 GPU，所以这里无法替你真正执行 GPU 安装与训练；但脚本已经按你的目标环境路径写好，你可以在那台实际有 GPU 的镜像里逐步执行。

---

## 1. 推荐目录结构

全部放到你自己的目录下：

```bash
/vepfs/group03/dsy/
├── qwen_unsloth_sft/        # 代码与脚本
├── venvs/qwen-unsloth/      # Python 虚拟环境
├── .cache/                  # pip / huggingface / triton 缓存
├── data/                    # 训练数据
├── models/                  # 基础模型、本地模型
├── outputs/                 # 训练输出
└── tmp/                     # 临时文件
```

---

## 2. 第一步：进入你的机器并确认 GPU

先在你的 GPU 机器里执行：

```bash
nvidia-smi
python3 --version
df -h /vepfs/group03/dsy
```

如果这些都正常，再继续下一步。

---

## 3. 第二步：把仓库里的脚本复制到你的目录

如果你当前就在这个仓库目录，可以执行：

```bash
mkdir -p /vepfs/group03/dsy/qwen_unsloth_sft
cp /workspace/qwen_unsloth_sft/* /vepfs/group03/dsy/qwen_unsloth_sft/
chmod +x /vepfs/group03/dsy/qwen_unsloth_sft/*.sh
```

如果你不是在 `/workspace`，就把这几个文件拷到你的目录即可：

- `setup_env.sh`
- `run_train.sh`
- `train_sft.py`
- `README.md`

---

## 4. 第三步：配置 pip 源并安装环境

执行：

```bash
export PIP_INDEX_URL="https://pkg.geely.com/artifactory/api/pypi/pypi/simple"
export PIP_EXTRA_INDEX_URL="https://pkg.geely.com/artifactory/api/pypi/nvidia-pypi-remote-hz/simple"

cd /vepfs/group03/dsy/qwen_unsloth_sft
bash setup_env.sh
```

这个脚本会完成：

1. 创建你的私有目录结构
2. 生成 `env.sh`
3. 创建虚拟环境 `venvs/qwen-unsloth`
4. 安装 `torch / unsloth / datasets / trl / accelerate / peft`
5. 最后检查 `torch.cuda.is_available()`

如果最后输出 `cuda_available=True`，说明环境可用于 GPU 训练。

---

## 5. 第四步：准备训练数据

当前训练脚本支持 **jsonl** 格式，每行一条样本，结构如下：

### 指令数据格式（推荐）

```json
{"instruction":"介绍一下你自己","input":"","output":"我是一个大语言模型助手。"}
{"instruction":"把下面句子翻译成英文","input":"今天天气很好","output":"The weather is very nice today."}
```

### 对话数据格式

```json
{"messages":[
  {"role":"system","content":"你是一个专业助手"},
  {"role":"user","content":"请总结一下 LoRA 的作用"},
  {"role":"assistant","content":"LoRA 通过低秩适配方式减少微调参数量。"}
]}
```

假设你的训练文件是：

```bash
/vepfs/group03/dsy/data/train.jsonl
```

---

## 6. 第五步：启动训练

先激活环境：

```bash
source /vepfs/group03/dsy/qwen_unsloth_sft/env.sh
source /vepfs/group03/dsy/venvs/qwen-unsloth/bin/activate
```

然后启动训练：

```bash
cd /vepfs/group03/dsy/qwen_unsloth_sft

bash run_train.sh \
  /vepfs/group03/dsy/data/train.jsonl \
  /vepfs/group03/dsy/outputs/qwen3_sft_lora \
  Qwen/Qwen2.5-7B-Instruct
```

参数说明：

1. 第一个参数：训练数据 jsonl 路径
2. 第二个参数：输出目录
3. 第三个参数：基础模型名或本地模型目录

---

## 7. 如果你要改成 Qwen3.5

你提到要训练 “qwen3.5”。目前公开生态里更常见的是 `Qwen2.5-*` 这样的命名；如果你们内部模型注册名是别的，比如：

```bash
Qwen/Qwen3-8B
```

或者某个本地目录：

```bash
/vepfs/group03/dsy/models/qwen3_5_base
```

那么只需要把 `run_train.sh` 的第三个参数换掉即可。

例如：

```bash
bash run_train.sh \
  /vepfs/group03/dsy/data/train.jsonl \
  /vepfs/group03/dsy/outputs/qwen35_sft_lora \
  /vepfs/group03/dsy/models/qwen3_5_base
```

---

## 8. 默认训练参数

当前脚本默认参数如下：

- `max_seq_length=4096`
- `load_in_4bit=False`（默认按 Unsloth 对 Qwen3.5 的建议走 bf16 LoRA）
- `lora_rank=16`
- `lora_alpha=32`
- `lora_dropout=0`
- `batch_size=2`
- `gradient_accumulation_steps=8`
- `learning_rate=2e-4`
- `num_train_epochs=3`

如果你显存不够，启动时可以追加：

```bash
--load-in-4bit
```

如果你想改参数，可以直接编辑 `run_train.sh` 里的命令行参数，或者直接调用 `train_sft.py`。

---

## 9. 训练产物

训练结束后，输出目录下通常会有：

- LoRA adapter 权重
- tokenizer 配置
- trainer 状态
- 日志与 checkpoint

输出位置示例：

```bash
/vepfs/group03/dsy/outputs/qwen3_sft_lora
```

---

## 10. 常见问题

### 10.1 `nvidia-smi` 正常，但 `torch.cuda.is_available()` 为 False

一般是以下原因之一：

1. 当前 Python 环境装成了 CPU 版 torch
2. CUDA 运行时依赖不完整
3. 驱动版本和 torch wheel 不兼容
4. 容器没有把 GPU 设备正确透传

优先检查：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

---

### 10.2 Unsloth 安装报错

可以先单独执行：

```bash
python -m pip install --upgrade unsloth
```

如果和 `flash-attn`、`xformers` 或特定 CUDA 版本有关，建议保留当前脚本结构，按报错再定向补依赖。

---

### 10.3 数据不是 instruction 格式

你可以把数据预处理成：

- `instruction + input + output`
- 或 `messages`

当前脚本已经兼容这两类格式。

---

## 11. 最简执行顺序

如果你只想按顺序直接跑，最短就是下面这组命令：

```bash
export PIP_INDEX_URL="https://pkg.geely.com/artifactory/api/pypi/pypi/simple"
export PIP_EXTRA_INDEX_URL="https://pkg.geely.com/artifactory/api/pypi/nvidia-pypi-remote-hz/simple"

mkdir -p /vepfs/group03/dsy/qwen_unsloth_sft
cp /workspace/qwen_unsloth_sft/* /vepfs/group03/dsy/qwen_unsloth_sft/
chmod +x /vepfs/group03/dsy/qwen_unsloth_sft/*.sh

cd /vepfs/group03/dsy/qwen_unsloth_sft
bash setup_env.sh

source /vepfs/group03/dsy/qwen_unsloth_sft/env.sh
source /vepfs/group03/dsy/venvs/qwen-unsloth/bin/activate

bash run_train.sh \
  /vepfs/group03/dsy/data/train.jsonl \
  /vepfs/group03/dsy/outputs/qwen3_sft_lora \
  Qwen/Qwen2.5-7B-Instruct
```

---

## 12. 你下一步可以直接做什么

如果你愿意，我下一步可以继续给你补两样东西：

1. **一个数据格式检查脚本**：训练前先验证 jsonl 是否合规  
2. **一个 tmux 后台训练脚本**：断开终端后训练也不会停

