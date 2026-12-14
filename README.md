# Qwen3.5 可选语言层与视觉层 LoRA

首次安装请看[昇腾 NPU 部署环境配置说明](docs/环境说明/部署环境与依赖库配置说明.md)和[NVIDIA GPU 量化环境配置说明](docs/环境说明/量化环境与依赖库配置说明.md)。在 NVIDIA 量化机执行 `bash scripts/install_quant_cuda.sh`，在昇腾推理机执行 `bash scripts/install_ascend_cann9.sh`。已有量化权重且只需部署时，执行昇腾安装脚本即可。

## 交付文档

| 成果类别 | 交付项 | 文档 |
|---|---|---|
| 模型成果 | [量化压缩模型](docs/量化压缩模型/) | [量化技术报告](docs/量化压缩模型/量化技术报告.md) |
| 模型成果 | [部署服务模型](docs/部署服务模型/) | [部署技术报告](docs/部署服务模型/部署技术报告.md) · [结果](docs/部署服务模型/结果.md) · [三千条子集测试](docs/部署服务模型/三千条子集测试.md) |
| 工具/模块成果 | [模型量化与部署优化模块](docs/模型量化与部署优化模块/) | [模型量化与压缩模块使用说明](docs/模型量化与部署优化模块/模型量化与压缩模块使用说明.md) · [推理优化与部署模块使用说明](docs/模型量化与部署优化模块/推理优化与部署模块使用说明.md) |
| 部署成果 | [推理服务接口](docs/推理服务接口/) | [模型推理API接口及调用文档](docs/推理服务接口/模型推理API接口及调用文档.md) |
| 部署成果 | [配置文件](docs/配置文件/) | [模型部署配置与推理参数配置说明](docs/配置文件/模型部署配置与推理参数配置说明.md) |
| 部署成果 | [运行脚本](docs/运行脚本/) | [API部署与监控](docs/运行脚本/API部署与监控.md) |
| 部署成果 | [环境说明](docs/环境说明/) | [部署环境与依赖库配置说明](docs/环境说明/部署环境与依赖库配置说明.md) · [量化环境与依赖库配置说明](docs/环境说明/量化环境与依赖库配置说明.md) |

创建日期：2026-11-12。基于qwen_lora_project创建的独立代码版本，原项目不修改；未复制任何数据集、模型权重或output/outputs。详细命令见[COMMANDS_LORA.md](COMMANDS_LORA.md)。

[模型量化与部署优化模块](quant_deploy/README.md) 提供 `Quantizer` 和 `InferenceEngine` 两个 Python 入口，分别用于 CUDA 量化压缩和昇腾推理。量化所需的 `llm-compressor` 源码随仓库提供。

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

沿用原项目environment.yml和requirements文件，不引入新运行依赖。训练入口要求兼容版本的MS-SWIFT、Transformers、PEFT，详见[训练环境配置](environment.yml)。模块名称依据工作区保存的Qwen3.5模型实现编写。

本地仅进行代码静态检查；没有模型、GPU训练、推理或冒烟测试。远程运行时会先打印LoRA范围；MS-SWIFT/PEFT应记录选中的适配模块。若远程模型实现更改了模块命名，需根据实际模型调整tools/lora_scope.py，不能忽略目标模块不匹配的错误。

`evaluation/` 存放模型评测程序和指标计算，`tests/` 存放自动化测试。训练入口为 `python tools/launch_training.py`，LoRA 评测入口为 `python evaluation/evaluate_lora.py`。4B 模型可追加 `--model Qwen/Qwen3.5-4B`。详细参数见 [LoRA 命令](COMMANDS_LORA.md)。

## 昇腾 910B2 量化推理

Data5 三模式评测及结果对比见[离线评测与优化对照](docs/模型量化与部署优化模块/推理优化与部署模块使用说明.md#eval)。已有实验数据和指标口径见 [部署技术报告](docs/部署服务模型/部署技术报告.md)。

本机的 `/data/quant/model/base` 是 `compressed-tensors` 的混合 INT4/INT8 权重，配套适配器位于 `/data/quant/model/adapter`。在 CANN 9.2.1 和 `qwen-infer` 下，评测入口使用 `--ascend-packed` 调用昇腾权重量化矩阵乘，激活为 BF16。启动时重排 INT4 权重，词嵌入展开为 BF16，LoRA 在前向中叠加。`--ascend-gdn` 在单卡 BF16 下使用 CANN 的 Gated DeltaNet 算子，支持批量推理。

导出时，AWQ 的等价缩放已经折叠进相邻层权重，并同步调整配套 LoRA。GPTQ 生成的 `weight_scale` 随压缩权重传入 `npu_weight_quant_batchmatmul`，由同一个算子完成权重反量化和矩阵乘。INT4 投影使用分组 scale，INT8 投影使用逐输出通道 scale。

使用统一入口评测 Data5。第二个参数表示每项任务的样本数，填 0 可运行全量评测。以下命令分别执行量化模型评测和三组模型对比。

```bash
bash scripts/evaluate_ascend.sh quant-opt 6
bash scripts/evaluate_ascend.sh all 10
```

服务启动和实时监控见 [API 部署与监控](docs/运行脚本/API部署与监控.md)。运行自动化测试可执行 `python -m unittest discover -s tests`。
