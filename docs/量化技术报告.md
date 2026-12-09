# Qwen3.5-9B AWQ + GPTQ INT4/INT8 量化技术报告

本项目对 Qwen3.5-9B 图像检测模型执行后训练权重量化。AWQ 先用校准激活搜索语言骨干的通道缩放，GPTQ 再对缩放后的基座及视觉线性层做逐列误差补偿。最终导出的基座含 226 个 INT4 矩阵和 142 个 INT8 矩阵，LoRA 独立保存为 FP16。基座加 LoRA 的权重体积从 **18.744 GiB** 降至 **5.442 GiB**，压缩率为 **70.97%**。[实测量化报告](/home/featurize/data/output/quant_model_awq_gptq/quantization_report.json)

## 1. 校准数据与位宽配置

校准集从检测训练集的 34,929 条记录中按 9 个来源分组，使用固定配额随机无放回抽取 **512 条**，随机种子为 `20260918`。校准文件位于 `/home/featurize/data/cla_data/calibration.jsonl`。每条样本都包含图像、类别提示词和检测框标注。校准时将标注作为助手回答纳入对话，执行前向计算以收集激活。检测评估时仅输入图像和提示词，由模型生成检测 JSON。[校准清单](/home/featurize/data/cla_data/manifest.json) · [抽样脚本](/home/featurize/work/liantong/qwen_lora_layers_project_quant/tools/prepare_awq_calibration.py:28)

| 权重 | 矩阵数 | 位宽与粒度 | 最终取整方式 |
| --- | ---: | --- | --- |
| 32 层语言 MLP 的 `gate_proj`、`up_proj`、`down_proj` | 96 | INT4，每 128 个输入权重为一组 | GPTQ |
| 24 个 DeltaNet 层的 `in_proj_qkv`、`in_proj_z`、`in_proj_a`、`in_proj_b`、`out_proj` | 120 | INT4，每 128 个输入权重为一组 | GPTQ |
| 词嵌入 `embed_tokens`、输出头 `lm_head` 和 8 个 MTP 线性权重 | 10 | INT4，每 128 个输入权重为一组 | min/max 确定尺度后直接舍入 |
| 8 个全注意力层的 `q_proj`、`k_proj`、`v_proj`、`o_proj` | 32 | INT8，按输出通道 | GPTQ |
| 27 个视觉块的 `attn.qkv`、`attn.proj`、`mlp.linear_fc1`、`mlp.linear_fc2` | 108 | INT8，按输出通道 | GPTQ |
| 视觉连接模块的 `merger.linear_fc1`、`merger.linear_fc2` | 2 | INT8，按输出通道 | GPTQ |

INT4 的分组在每个输出行内沿输入维度进行。INT8 让每个输出行共享一个尺度。偏置、归一化、视觉图块卷积和视觉位置嵌入继续以浮点存储。表中的位宽仅用于权重，激活保持浮点。[目标层定义](/home/featurize/work/liantong/qwen_lora_layers_project_quant/tools/quantize_qwen35_awq.py:41)

## 2. AWQ 如何选择缩放

记线性层权重为 $W\in\mathbb{R}^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$，校准激活为 $X\in\mathbb{R}^{d_{\mathrm{in}}\times T}$，其中 $T$ 是输入位置数。省略偏置时，输出为 $Y=WX$。AWQ 为每个输入通道设置正尺度 $s_j$，组成对角矩阵 $D=\operatorname{diag}(s)$。在量化之前，以下变换保持线性层的数学输出一致。

$$
W'=WD,\qquad X'=D^{-1}X,\qquad W'X'=WX.
$$

令 $Q_b$ 表示以 $b$ 位整数取整后再反量化的算子。AWQ 选择使校准输出误差最小的尺度。对单个线性层，可写成

$$
s^\star=\arg\min_{s>0}\left\|Q_b(WD)D^{-1}X-WX\right\|_F^2.
$$

输入激活越大，同等幅度的权重误差对输出的潜在影响也越大。AWQ 原论文以各通道平均绝对激活 $a_j$ 构造候选尺度 $s_j=a_j^\alpha$，再搜索 $\alpha$。[AWQ 原论文，第 3.2 节](https://arxiv.org/html/2306.00978v6)

本项目用 LLM Compressor 的 `AWQModifier` 在语言骨干上做双重缩放（duo scaling）。设 $u_j$ 为第 $j$ 个输入通道的权重幅度统计量，先按各权重所属量化组的最大绝对值归一化，再沿输出维度取均值。实现用以下公式构造候选尺度，并用其最大值与最小值的几何平均进行归一化。

$$
\widetilde{s}_j(\alpha)=
\max\left(10^{-4},\frac{a_j^\alpha}{u_j^{1-\alpha}+10^{-4}}\right),
\qquad
s_j(\alpha)=
\frac{\widetilde{s}_j(\alpha)}
{\sqrt{\max_k\widetilde{s}_k(\alpha)\,\min_k\widetilde{s}_k(\alpha)}}.
$$

每组比较 10 个候选，包括恒等缩放和 9 个 $\alpha$ 网格点。搜索时模拟目标位宽，按映射模块的输出均方误差选取候选。32 层语言骨干各有 3 组映射，共 **96 组**。

| 缩放位置 | 对应权重 |
| --- | --- |
| 注意力输入归一化 | 全注意力的 Q、K、V 投影，或 DeltaNet 的 QKV、Z、A、B 输入投影 |
| MLP 输入归一化 | `gate_proj`、`up_proj` |
| MLP 中间表示 | `up_proj` 输出与 `down_proj` 输入 |

选定尺度后，脚本将变换折叠进浮点基座参数。视觉编码器和视觉连接模块随后参与 GPTQ 求解，AWQ 缩放映射集中在语言骨干。[AWQ 网格搜索实现](/home/featurize/work/liantong/qwen_lora_layers_project_quant/llm-compressor/src/llmcompressor/modifiers/transform/awq/base.py:690) · [项目量化入口](/home/featurize/work/liantong/qwen_lora_layers_project_quant/tools/quantize_qwen35_awq.py:257)

## 3. GPTQ 如何补偿取整误差

### 3.1 量化网格

本实验使用零点为 0 的对称整数映射。记 $G$ 为共享尺度的权重集合，$b$ 为位宽。按当前 min/max 实现，非零集合的尺度及取整公式为

$$
\begin{aligned}
q_{\min}&=-2^{b-1}, & q_{\max}&=2^{b-1}-1,\\
\Delta_G&=\frac{\max_{w\in G}|w|}{(q_{\max}-q_{\min})/2},\\
q_b(w)&=\operatorname{clip}\bigl(\operatorname{round}(w/\Delta_G),q_{\min},q_{\max}\bigr),\\
Q_b(w)&=\Delta_G q_b(w).
\end{aligned}
$$

全零集合使用正的极小尺度。$q_b(w)$ 是整数码值，$Q_b(w)$ 是恢复到原尺度的权重值。GPTQ 使用这一量化网格舍入各列，同时根据校准数据调整后续列的待量化权重。

### 3.2 从校准激活得到 Hessian

AWQ 完成后，脚本用同一批校准样本重新执行前向。对有 AWQ 映射的层，GPTQ 在变换后的 $W'$ 和该阶段实际采集的输入 $X'$ 上求解。以下以 $W,X$ 表示 GPTQ 接收到的权重与输入。近似优化目标是线性层的输出重建误差。

$$
\min_{\widehat W\,\text{取自量化网格}} \left\|(W-\widehat W)X\right\|_F^2.
$$

对某个输出行，令 $e=(w-\widehat w)^\top$，其损失为 $e^\top XX^\top e$，Hessian 为 $2XX^\top$。对角线反映通道激活的能量，非对角项反映通道之间的相关性。实现用 FP32 累计各样本的 $2X_iX_i^\top$，除以模块记录的样本数，并处理对角值为零的通道。记所得矩阵为 $H_0$，求解时使用

$$
H=H_0+\lambda I,\qquad
\lambda=0.01\,\operatorname{mean}\bigl(\operatorname{diag}H_0\bigr).
$$

[GPTQ 原论文，第 3 节](https://arxiv.org/html/2210.17323) · [Hessian 累计与分解源码](/home/featurize/work/liantong/qwen_lora_layers_project_quant/llm-compressor/src/llmcompressor/modifiers/gptq/helpers.py:40)

### 3.3 逐列舍入与误差传播

设 $R$ 为 $H^{-1}$ 的上三角 Cholesky 因子，即 $R^\top R=H^{-1}$。对工作矩阵的当前列 $w_j$，GPTQ 先舍入并恢复尺度，再更新尚未量化的列。

$$
\widehat w_j=Q_b(w_j),\qquad
v_j=\frac{w_j-\widehat w_j}{R_{jj}},\qquad
W_{:,\,j+1:}\gets W_{:,\,j+1:}-v_jR_{j,\,j+1:}.
$$

$v_j R_{j,\,j+1:}$ 将取整误差分配给后续列，使它们在校准输入上的输出可以抵消部分残差。实现以 128 列为一个计算块，块内逐列更新，块外合并传播。`actorder=weight` 按 Hessian 对角值排序，求解后恢复原始列顺序。两处 128 含义分别是 GPTQ 计算块宽度与 INT4 尺度分组大小。[GPTQ 原论文，第 4 节算法 1](https://arxiv.org/html/2210.17323) · [导出的量化配方](/home/featurize/data/output/quant_model_awq_gptq/base/recipe.yaml)

本次 **358 个目标矩阵**全部完成 GPTQ 求解，求解失败后回退至直接舍入的数量为 **0**。另外 10 个矩阵在配置中预先指定使用 min/max 直接舍入。词嵌入使用权重观察器，MTP 的 8 个线性层在本次检测校准前向中未被调用，输出头采用直接舍入以控制大词表的求解开销。[量化报告](/home/featurize/data/output/quant_model_awq_gptq/quantization_report.json)

## 4. LoRA 补偿与权重导出

基座独立完成上述校准。对于 LoRA 的权重增量 $\Delta W=cBA$，其中 $c$ 是适配器缩放系数，脚本把 AWQ 的坐标变换同步应用到 LoRA。输入侧变化乘到 $A$ 的右侧，输出侧变化乘到 $B$ 的左侧。对同时存在两种缩放的线性层，等价关系为

$$
W'=D_{\mathrm{out}}^{-1}WD_{\mathrm{in}},\qquad
A'=AD_{\mathrm{in}},\qquad
B'=D_{\mathrm{out}}^{-1}B.
$$

这使 LoRA 增量在浮点取整前满足 $cB'A'=D_{\mathrm{out}}^{-1}(cBA)D_{\mathrm{in}}$。脚本对映射到的后继层调整 `lora_A`，对 MLP 中作为缩放来源的 `up_proj` 调整 `lora_B`，再把适配器独立保存为 FP16。[LoRA 导出实现](/home/featurize/work/liantong/qwen_lora_layers_project_quant/tools/quantize_qwen35_awq.py:148)

基座导出采用 compressed-tensors 的 `pack-quantized` 格式。`weight_packed` 的每个 32 位存储单元打包 8 个 INT4 或 4 个 INT8 码值，`weight_scale` 保存浮点尺度，`weight_shape` 保存原矩阵形状。设 $B_{\mathrm{orig}}$ 与 $B_{\mathrm{quant}}$ 分别为原始和量化后的基座与 LoRA 权重文件总字节数。

$$
C=100\%\left(1-\frac{B_{\mathrm{quant}}}{B_{\mathrm{orig}}}\right)
 =100\%\left(1-\frac{5{,}843{,}451{,}832}{20{,}126{,}657{,}448}\right)
 \approx70.97\%.
$$

## 5. 复现与结果

在实验使用的 Conda 环境中运行。将 `--output-dir` 指向空目录即可重新导出。

```bash
conda activate /environment/miniconda3/envs/qwen_quant
python /home/featurize/work/liantong/qwen_lora_layers_project_quant/tools/quantize_qwen35_awq.py \
  --profile awq_gptq \
  --weight-layout mixed \
  --calibration-dir /home/featurize/data/cla_data \
  --limit 512 \
  --output-dir /home/featurize/data/output/quant_model_awq_gptq
```

本次导出的 [量化基座](/home/featurize/data/output/quant_model_awq_gptq/base) 和 [FP16 LoRA](/home/featurize/data/output/quant_model_awq_gptq/adapter) 可直接用于现有检测评估脚本。评估时先将打包权重解包成浮点再加载 LoRA，因此表中精度对应这条推理路径。[检测评估命令](/home/featurize/work/liantong/qwen_lora_layers_project_quant/quiantization.md:147)

| 方案 | 权重体积 | 压缩率 | 校准与量化耗时 | mAP | AP50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 推理基线 | 18.744 GiB | 0% | — | 47.58% | 67.57% |
| AWQ + GPTQ INT4/INT8 | **5.442 GiB** | **70.97%** | 20 分 19 秒 | **47.42%** | **67.53%** |

两行评估均使用相同的 **7,584 条**检测测试样本。mAP 使用 IoU 0.50 至 0.95 的 COCO 边框平均精度，AP50 仅使用 IoU 0.50，预测框置信度统一为 1.0。相对基线，mAP 和 AP50 分别下降 **0.16** 和 **0.05 个百分点**，差值由原始指标计算后再四舍五入。耗时取成功运行的校准与量化阶段，模型加载、导出与评估另计。[FP16 基线指标](/home/featurize/data/output/fp16_result/metrics.json) · [量化后指标](/home/featurize/data/output/quant_result_awq_gptq/metrics.json) · [量化日志](/home/featurize/data/output/quant_suite_logs/awq_gptq.quantize.log)
