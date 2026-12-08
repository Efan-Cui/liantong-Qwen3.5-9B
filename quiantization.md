# Qwen3.5-9B 量化实验

项目根目录为 `/home/featurize/work/liantong/qwen_lora_layers_project_quant`。

基座模型为 `/home/featurize/data/fp_model/Qwen3.5-9B`，LoRA 为 `/home/featurize/data/fp_model/last-checkpoint`。原始基座和 LoRA 的权重合计 **18.744 GiB**。旧版量化方案的结果作为历史记录保留。当前代码只允许运行 AWQ + GPTQ qa-g64，LoRA 独立保存为 FP16。

## Checkpoint-18396 重跑

本节对应新实验，下面的历史实验和结果保持不变。新实验使用 `/home/featurize/data/fp_model/checkpoint-18396`，只评估 `/home/featurize/data/test/data_new_5` 的 test split。

512 条校准样本只从 Data5 的 train split 抽取。两个任务各 256 条，在每个任务内按来源分层抽样。

| 任务 | 通用校准 | 专用校准 | 合计 |
| --- | ---: | ---: | ---: |
| 检测 | 0 | 256 | 256 |
| 分类 | 0 | 256 | 256 |
| 理解 | 0 | 0 | 0 |

测试集不参与抽样，通用数据和理解任务仍保留在全量评测中。抽样按来源文件名和图片文件 SHA-256 跨三项测试任务排除重合，并在独立候选不足时报错。可单独运行 `python -Bu tools/prepare_data5_calibration.py` 生成校准集，或加 `--check-only` 查看配额和候选数量。

当前量化入口只生成并评测 AWQ + GPTQ qa-g64，校准数据为 512 条 train 样本。其他旧方案的模型与评测输出保留作历史记录，当前入口不再提供这些方案。

```bash
conda activate qwen_quant
export PYTHONPATH="/home/featurize/work/liantong/qwen_quant/lib/python3.11/site-packages:/home/featurize/work/liantong/qwen_lora_layers_project_quant/llm-compressor/src${PYTHONPATH:+:$PYTHONPATH}"
python -Bu /home/featurize/work/liantong/qwen_lora_layers_project_quant/tools/run_data5_train512.py --candidate qa-g64
```

项目内 `outputs/data5_calibration/manifest.json` 记录配额、样本来源和哈希。评测 [输出目录](/home/featurize/data/output/requant_checkpoint18396_data5) 下的 `comparison.md` 和 `comparison.json` 汇总权重体积及三任务的 overall、general、specialized 指标。理解的 specialized 结果为 null。Data3/Data4 的旧目录不复用。

## FP16 基线评估

FP16 基线的评估结果保存于 `/home/featurize/data/output/fp16_result`。评估使用原始基座、原始 LoRA 和 7,584 条检测测试样本。

```bash
conda activate qwen_quant
cd /home/featurize/work/liantong/qwen_lora_layers_project_quant

python test/test_lora.py \
  --model /home/featurize/data/fp_model/Qwen3.5-9B \
  --adapter /home/featurize/data/fp_model/last-checkpoint \
  --allow-base-model-path-change \
  --data-root /home/featurize/data/data_new_3 \
  --task detection --split test --prompt-version categories \
  --output-dir /home/featurize/data/output/fp16_result \
  --batch-size 16 --merge-lora --dtype float16 --attention sdpa \
  --min-pixels 16384 --max-pixels 458752 --no-enable-thinking \
  --detection-max-new-tokens 4096 --max-dets 100 --limit 0 --execute
```

## 校准数据

校准数据目录为 `/home/featurize/data/cla_data`，其中包含以下文件。

```text
/home/featurize/data/cla_data/calibration.jsonl
/home/featurize/data/cla_data/manifest.json
/home/featurize/data/cla_data/detection/images/train/...
```

`calibration.jsonl` 共 512 条样本，全部来自 `/home/featurize/data/data_new_3/detection/train_qwen_categories.jsonl`。各来源的样本数量如下。

| 数据来源 | 训练集条数 | 校准抽取条数 |
| --- | ---: | ---: |
| ACDC | 3,428 | 61 |
| BDD100K/val_selected | 470 | 23 |
| ConstructionSafety | 1,068 | 34 |
| DAWN | 1,378 | 39 |
| ODinW-13/EgoHands | 3,830 | 65 |
| ODinW-13/PascalVOC | 15,405 | 130 |
| ODinW-13/VehiclesOpenImages | 439 | 22 |
| SHWD | 3,061 | 58 |
| chef1 | 5,850 | 80 |
| **合计** | **34,929** | **512** |

### 抽样脚本

脚本按图片路径中的数据来源分组，按上表的固定配额在各组内随机无放回抽样。随机种子为 `20260918`，各组抽完后统一打乱。每条记录保留图片路径、类别提示词和检测框标注。脚本通过硬链接将图片放入校准目录，并在 `manifest.json` 中记录样本数和文件校验值。[prepare_awq_calibration.py](/home/featurize/work/liantong/qwen_lora_layers_project_quant/tools/prepare_awq_calibration.py)

```python
SEED = 20260918
rng = random.Random(SEED)
rows = [row for source, quota in QUOTAS.items() for row in rng.sample(groups[source], quota)]
rng.shuffle(rows)
```

历史量化实验使用现有的 512 条校准数据。当前 qa-g64 流程使用 Data5 校准数据，以上命令仅用于旧实验复现。

```bash
conda activate qwen_quant
cd /home/featurize/work/liantong/qwen_lora_layers_project_quant
python /home/featurize/work/liantong/qwen_lora_layers_project_quant/tools/prepare_awq_calibration.py \
  --data-root /home/featurize/data/data_new_3 \
  --output-dir /home/featurize/data/cla_data
```

## 历史量化层配置

以下方案说明和结果表用于记录历史实验。当前量化脚本只接受 `awq_gptq` + `qa-g64`，旧方案命令已从入口中移除。

量化脚本使用 LLM Compressor 的 `AWQModifier` 做激活感知缩放。AWQ 方案随后使用 `QuantizationModifier` 做权重量化，AWQ + GPTQ 方案随后使用 `GPTQModifier` 对参与校准前向的线性层做 GPTQ。

### AWQ INT4/INT8 和 AWQ + GPTQ INT4/INT8

两种混合位宽方案的目标矩阵相同，共 226 个 INT4 矩阵和 142 个 INT8 矩阵。

| 模块 | 精度 | 量化方式 |
| --- | --- | --- |
| 32 层语言骨干中的 MLP 投影 `mlp.gate_proj`、`mlp.up_proj`、`mlp.down_proj` | INT4 | 每 128 个输入权重一组 |
| 24 个 DeltaNet 层的 `linear_attn.in_proj_qkv`、`in_proj_a`、`in_proj_b`、`in_proj_z`、`out_proj` | INT4 | 每 128 个输入权重一组 |
| `model.language_model.embed_tokens` | INT4 | 每 128 个输入权重一组 |
| `lm_head` | INT4 | 每 128 个输入权重一组 |
| MTP 线性层 | INT4 | 每 128 个输入权重一组 |
| 8 个全注意力层的 `q_proj`、`k_proj`、`v_proj`、`o_proj` | INT8 | 按输出通道 |
| 27 个视觉块的 `attn.qkv`、`attn.proj` | INT8 | 按输出通道 |
| 27 个视觉块的 `mlp.linear_fc1`、`mlp.linear_fc2` | INT8 | 按输出通道 |
| `model.visual.merger.linear_fc1`、`linear_fc2` | INT8 | 按输出通道 |
| bias、归一化、视觉图块卷积、视觉位置嵌入 | 原精度 | 不量化 |
| LoRA | FP16 | 独立保存 |

执行 AWQ INT4/INT8。

```bash
conda activate qwen_quant
cd /home/featurize/work/liantong/qwen_lora_layers_project_quant

python tools/quantize_qwen35_awq.py \
  --profile int \
  --output-dir /home/featurize/data/output/quant_model
```

执行 AWQ + GPTQ INT4/INT8。

```bash
python tools/quantize_qwen35_awq.py \
  --profile awq_gptq \
  --output-dir /home/featurize/data/output/quant_model_awq_gptq
```

AWQ + GPTQ 会先完成 AWQ 缩放，再重新采集激活统计。GPTQ 处理 358 个参与校准前向的线性矩阵，词嵌入、`lm_head` 和 MTP 的 10 个矩阵使用权重 min/max 量化。

### AWQ 全 INT4 和 AWQ + GPTQ 全 INT4

这两个方案将上表中的 142 个 INT8 矩阵也改为 INT4，共 368 个 INT4 矩阵。

| 模块 | 精度 | 量化方式 |
| --- | --- | --- |
| 语言 MLP、DeltaNet 投影、词嵌入、`lm_head`、MTP 线性层 | INT4 | 每 128 个输入权重一组 |
| 语言全注意力投影、视觉块注意力、视觉块 MLP、视觉连接模块线性层 | INT4 | 按输出通道 |
| bias、归一化、视觉图块卷积、视觉位置嵌入 | 原精度 | 不量化 |
| LoRA | FP16 | 独立保存 |

视觉块 `mlp.linear_fc2` 的输入宽度为 4,304，按输出通道量化，因此不要求输入宽度能被 128 整除。

执行 AWQ 全 INT4。

```bash
python tools/quantize_qwen35_awq.py \
  --profile int \
  --weight-layout all-int4 \
  --output-dir /home/featurize/data/output/quant_model_all_int4
```

执行 AWQ + GPTQ 全 INT4。

```bash
python tools/quantize_qwen35_awq.py \
  --profile awq_gptq \
  --weight-layout all-int4 \
  --output-dir /home/featurize/data/output/quant_model_awq_gptq_all_int4
```

## 模型和评估结果路径

| 子目录 | 内容 |
| --- | --- |
| [quant_model](/home/featurize/data/output/quant_model) | **AWQ INT4/INT8** 模型 |
| [quant_model_awq_gptq](/home/featurize/data/output/quant_model_awq_gptq) | **AWQ + GPTQ INT4/INT8** 模型 |
| [quant_model_all_int4](/home/featurize/data/output/quant_model_all_int4) | **AWQ 全 INT4** 模型 |
| [quant_model_awq_gptq_all_int4](/home/featurize/data/output/quant_model_awq_gptq_all_int4) | **AWQ + GPTQ 全 INT4** 模型 |
| [fp16_result](/home/featurize/data/output/fp16_result) | 原始模型的 FP16 基线评估结果 |
| [quant_result](/home/featurize/data/output/quant_result) | AWQ INT4/INT8 评估结果 |
| [quant_result_awq_gptq](/home/featurize/data/output/quant_result_awq_gptq) | AWQ + GPTQ INT4/INT8 评估结果 |
| [quant_result_all_int4](/home/featurize/data/output/quant_result_all_int4) | AWQ 全 INT4 评估结果 |
| [quant_result_awq_gptq_all_int4](/home/featurize/data/output/quant_result_awq_gptq_all_int4) | AWQ + GPTQ 全 INT4 评估结果 |
| [quant_suite_logs](/home/featurize/data/output/quant_suite_logs) | 实验队列、量化和评估日志，含早期 AutoRound 日志 |

每个量化模型目录包含 `base`、`adapter` 和 `quantization_report.json`。`base` 保存压缩基座，`adapter` 保存独立的 FP16 LoRA。评估目录包含 `predictions.jsonl`、`metrics.json`、`invalid_predictions.json`、`run.json` 和 `environment.json`。

所有评估都使用 `/home/featurize/data/data_new_3` 中的 7,584 条检测测试样本。

评估 AWQ INT4/INT8。

```bash
python test/test_lora.py \
  --model /home/featurize/data/output/quant_model/base \
  --adapter /home/featurize/data/output/quant_model/adapter \
  --data-root /home/featurize/data/data_new_3 \
  --task detection --split test --prompt-version categories \
  --output-dir /home/featurize/data/output/quant_result \
  --batch-size 16 --dtype float16 --attention sdpa \
  --min-pixels 16384 --max-pixels 458752 --no-enable-thinking \
  --detection-max-new-tokens 4096 --max-dets 100 --limit 0 --execute
```

其余三个方案只需将 `--model`、`--adapter` 和 `--output-dir` 替换为对应目录。评估入口会加载压缩基座并解包权重后注入 FP16 LoRA。

## 最终对比

指标来自同一批 7,584 条检测测试样本。压缩率按基座权重加 LoRA 权重的实际文件大小计算。

校准与量化耗时取各方案成功运行时，量化流程从初始化完成到结束的日志时间差，按秒四舍五入。四个方案均使用同一批 512 条校准样本。模型加载、权重导出、检测评估和失败重跑的耗时另计。

| 方案 | 模型体积 | 压缩率 | 校准与量化耗时 | mAP | AP50 | 相对 FP16 mAP / AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| FP16 基线 | 18.744 GiB | 0% | 无需量化 | 47.58% | 67.57% | 基线 |
| AWQ INT4/INT8 | 5.442 GiB | 70.97% | 17 分 15 秒 | 46.73% | 66.73% | -0.85 / -0.84 个百分点 |
| AWQ + GPTQ INT4/INT8 | 5.442 GiB | 70.97% | 20 分 19 秒 | **47.42%** | **67.53%** | -0.16 / -0.05 个百分点 |
| AWQ 全 INT4 | 5.013 GiB | **73.25%** | 14 分 53 秒 | 33.35% | 51.28% | -14.22 / -16.29 个百分点 |
| AWQ + GPTQ 全 INT4 | 5.013 GiB | **73.25%** | 20 分 30 秒 | **45.56%** | **65.82%** | -2.02 / -1.76 个百分点 |

[AWQ INT4/INT8 日志](/home/featurize/data/output/quant_model_awq.log) · [AWQ + GPTQ INT4/INT8 日志](/home/featurize/data/output/quant_suite_logs/awq_gptq.quantize.log) · [AWQ 全 INT4 日志](/home/featurize/data/output/quant_suite_logs/int_all_int4.quantize.log) · [AWQ + GPTQ 全 INT4 日志](/home/featurize/data/output/quant_suite_logs/awq_gptq_all_int4.quantize.log)
