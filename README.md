# 天涯老哥 · 用 LoRA 和 DPO 微调 DeepSeek

[在 Colab 体验](https://colab.research.google.com/github/code-cheers/tianya-deepseek-lora/blob/main/Tianya.ipynb) · [下载 LoRA](https://huggingface.co/codecheers/Tianya-DeepSeek-R1-0528-Qwen3-8B-LoRA) · [基础模型](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B)

> 31岁手里只有5万块存款，想裸辞去北漂学完全不懂的新行业，现实吗？
>
> **你有这个能力，但没有这个资本。**

这是视频里一次开发集实测的第一句。换个问题看看它会怎么回。生成内容受精度、运行环境和提示词影响，可能出现虚构经历、重复和偏见，请勿当成专业建议。

## 最快体验

打开上面的 Colab 链接，选择 GPU 运行时，点击「全部运行」。首次下载底座约 17 GB，使用你自己的算力额度。默认以 4-bit 加载，改最后一个单元格的问题即可再次提问。GPU 是否可用取决于账户配额。

私有验收阶段需要两个仓库的读取权限。若 Colab 无法读取 GitHub 私库，可下载 [Tianya.ipynb](./Tianya.ipynb) 并在 Colab 中上传。在 Colab 密钥里添加具有模型读取权限的 HF_TOKEN 并授权当前笔记本访问。请勿在代码中写入凭据。

## 本地运行

建议 Python 3.12。完整精度建议至少 24 GB 可用显存或足够的统一内存，脚本依次选择 CUDA、Apple MPS 或 CPU。私有阶段请在虚拟环境中先执行 `hf auth login`。

```bash
git clone https://github.com/code-cheers/tianya-deepseek-lora.git
cd tianya-deepseek-lora
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python chat.py "换工作多拿两千，通勤多两小时，值吗？"
```

NVIDIA 显存有限时，安装 `python -m pip install "bitsandbytes>=0.48"`，再运行 `python chat.py --four-bit`。离线使用可通过 `--base` 和 `--adapter` 分别指定完整底座目录与适配器目录。

## 实验路径

|阶段|样本|设置|
|---|---:|---|
|独立对照|10,055 条|rank 32，1.5 轮，学习率 1e-4|
|最终版 SFT|1,454 条|从原始底座重新开始，rank 16，alpha 32，2 轮，学习率 4.5e-5|
|偏好优化|296 对|从最佳 SFT 适配器继续，DPO 加辅助损失，最多 14 步，本次第 10 步早停|

最终权重已包含后两阶段结果。体验时只加载一次。没有分发原始论坛数据、训练集或底座。下面的命令演示如何用自己有权使用的数据跑同一流程，无法单凭仓库还原视频权重。训练按 CUDA 环境设计，原实验使用 A100 80GB。

## 自备数据训练

在 data 下准备 UTF-8 JSONL，每行一个对象。train.jsonl 和 val.jsonl 各自保留独立样本，验证集应有 tianya 类别。通用样本的 domain_type 使用 general_replay。pairs.jsonl 的 chosen 为更喜欢的答案，rejected 为备用负例，脚本会尝试从底座补充负例。

```json
{"question":"下班后想学摄影，先换相机吗？","answer":"先把手里那台带出门，连拍一个月再说。","domain_type":"tianya"}
```
```json
{"question":"练摄影先做什么？","chosen":"今天出门，给同一个路口拍三张不同的照片。","rejected":"摄影涉及很多方面，需要综合考虑。"}
```

```bash
python scripts/ds_train_sft.py --exp-name sft --train-file data/train.jsonl --val-file data/val.jsonl --out-dir runs
python scripts/ds_train_dpo.py --sft-adapter runs/sft/best_adapter --seed-file data/pairs.jsonl --out-dir runs --exp-name dpo
python chat.py --adapter runs/dpo/final_adapter
```

## 评测自己的问题

```bash
python scripts/ds_eval_suite.py --run-name demo --adapter codecheers/Tianya-DeepSeek-R1-0528-Qwen3-8B-LoRA --eval-kind iconic --eval-file examples/questions.jsonl --batch-size 1 --out-dir runs
```

删除 `--adapter` 及其参数可以对照相同提示词下的底座。输出保留在 runs 目录。套话计数只检查预设词和分点格式，不能判断回答是否正确。使用底座和依赖时请遵守各自许可。
