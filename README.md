# Qwen3.5 可选语言层与视觉层 LoRA

创建日期：2026-11-12。基于qwen_lora_project创建的独立代码版本，原项目不修改；未复制任何数据集、模型权重或output/outputs。详细命令见[COMMANDS_LORA.md](COMMANDS_LORA.md)。

量化工具所需的 `llm-compressor` 固定源码版本随仓库一同提交，克隆后即可运行项目内量化脚本。

## 训练范围

| 参数 | 默认 | 含义 |
|---|---|---|
| `--lora-last-n-layers N` | 0 | 语言模型最后N层；0保持旧语义，表示全部语言层 |
| `--language-layers SPEC` | 未设置 | 语言层显式选择：all、none、0-7,24-31等 |
| `--vision-last-n-layers N` | 0 | 视觉编码器最后N层；0表示不训练视觉层 |
| `--vision-layers SPEC` | 未设置 | 视觉层显式选择：all、none、0-3,20-23等；上限以模型配置为准 |
| `--lora-aligner` | 不开启 | 对视觉merger的两个线性层添加LoRA |

语言层与视觉层编号各自从0开始，分别读取模型config.json中的text_config.num_hidden_layers和vision_config.depth。不要将语言32层当作视觉层数。“最后N层”与同一分支的显式范围不能同时使用；空选择必须至少启用另一个分支或aligner。

语言目标模块：普通注意力q/k/v/o投影，DeltaNet的in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/out_proj，以及MLP gate/up/down投影。

视觉目标模块：所选blocks中的attn.qkv、attn.proj、mlp.linear_fc1、mlp.linear_fc2。连接模块：visual.merger.linear_fc1/linear_fc2。明确排除patch embedding卷积、位置嵌入、归一化、lm_head及DeltaNet卷积。所选分支的原始基座权重仍由PEFT冻结；新增的是LoRA，不是全参数解冻。

语言/视觉/连接模块使用同一组lora-r、lora-alpha、lora-dropout和学习率。此版本没有增加分模块学习率、独立rank或训练中验证功能。

## 配置、保存与恢复

- 新建适配器时使用明确的目标正则，不再靠all-linear隐式选择。实际层编号、正则、冻结开关和完整启动命令写入训练输出的training_run.json。
- 改变训练层范围应使用新的output-dir并新建adapter。严格resume仍要求范围、数据、优化参数一致。
- init-adapter只继承已有adapter_config.json的目标模块，禁止同时指定新的层范围；不能靠这个参数把语言LoRA自动扩成视觉LoRA。
- 测试依旧通过PEFT加载adapter，视觉LoRA目标随adapter_config恢复；merge-lora合并已保存的目标适配层。
- 新版本训练与测试优先读取data-root/dataset_categories.json；没有时才回退project-root/configs。使用data_new_3应完整携带其配置，不要仅复制images。
- 数据、模型均通过外部路径指定。脚本运行后才会创建输出目录。

## 环境与验证范围

沿用原项目environment.yml和requirements文件，不引入新运行依赖。训练入口要求兼容版本的MS-SWIFT、Transformers、PEFT，详见docs/ENVIRONMENT-nvidia.md。模块名称依据工作区保存的Qwen3.5模型实现编写。

本地仅进行代码静态检查；没有模型、GPU训练、推理或冒烟测试。远程运行时会先打印LoRA范围；MS-SWIFT/PEFT应记录选中的适配模块。若远程模型实现更改了模块命名，需根据实际模型调整tools/lora_scope.py，不能忽略目标模块不匹配的错误。

保留tools、test/tests及voc等原有代码工具。历史文档中的旧命令以本目录COMMANDS_LORA.md为当前层选择用法；它们并不意味着已复制对应数据或输出。

## 昇腾 910B2 量化推理

Data5 三模式评测、虚拟环境配置及自动对比表见 [评测代码使用说明](docs/代码使用说明.md)。已有实验数据和指标口径见 [部署技术报告](docs/部署技术报告.md)。

本机的 `/data/quant/model/base` 是 `compressed-tensors` 的混合 INT4/INT8 权重，配套适配器位于 `/data/quant/model/adapter`。在 CANN 9.2.1 和 `.venv-ascend-fp` 下，评测入口使用 `--ascend-packed` 调用昇腾权重量化矩阵乘，激活为 BF16。启动时重排 INT4 权重，词嵌入展开为 BF16，LoRA 在前向中叠加。`--ascend-gdn` 在单卡 BF16 下使用 CANN 的 Gated DeltaNet 算子，支持批量推理。

导出时，AWQ 的等价缩放已经折叠进相邻层权重，并同步调整配套 LoRA。GPTQ 生成的 `weight_scale` 随压缩权重传入 `npu_weight_quant_batchmatmul`，由同一个算子完成权重反量化和矩阵乘。INT4 投影使用分组 scale，INT8 投影使用逐输出通道 scale。

对比两套优化后的路径时使用以下命令。脚本取 Data5 `test` 的前 10 条检测样本，两组都使用 BF16 激活，以 batch=10 运行并启用原生因果卷积和 NPU 解码图。FP 组在内存中合并 LoRA，并融合 MLP 的 gate/up 投影。量化组直接加载原 INT4/INT8 权重，使用原生权重量化矩阵乘和单 token Gated DeltaNet Triton 内核。脚本每组预热一批，然后计入图像预处理和生成时间，检查样本吞吐及输出 token 吞吐是否均提速超过 30%。在空闲的 NPU 上运行。

```bash
cd /data/quant/qwen_lora_layers_project_quant
bash scripts/benchmark_ascend_optimized.sh
```

```bash
cd /data/quant/qwen_lora_layers_project_quant
bash scripts/benchmark_ascend_quant.sh 6
```

脚本依次在相同的 Data5 测试样本上运行原 BF16、开启 Gated DeltaNet 优化的 BF16，以及混合量化模型。每个任务预热一批，速度包含图像预处理与生成，从预热后开始计时。`outputs/ascend-quant-benchmark-*/comparison.json` 中，`speedup_vs_bf16` 是相对原 FP 模型的吞吐倍率，`speedup_vs_bf16_fused` 是相对开启融合算子的 FP 模型的吞吐倍率。脚本用第二组 BF16 检查样本吞吐和输出 token 吞吐是否都超过 1.30 倍。

单独评测量化模型时，可以使用以下命令。`--limit` 是每类任务的样本数，`0` 评测整个划分。

```bash
cd /data/quant/qwen_lora_layers_project_quant
unset PYTHONPATH RANK WORLD_SIZE LOCAL_RANK
source /usr/local/Ascend/cann/set_env.sh
source .venv-ascend-fp/bin/activate
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python -u test/test_lora.py \
  --model /data/quant/model/base --adapter /data/quant/model/adapter \
  --data-root /data/quant/data/data_new_5 --task all --split test \
  --limit 6 --batch-size 1 --device npu:0 --dtype bfloat16 --attention sdpa \
  --ascend-packed --ascend-gdn --execute
```
