# 昇腾 910B2 推理环境配置与量化加速说明（CANN 9.2.1 & CANN 8.2.RC1）

> 适用项目目录：`/data/quant/qwen_lora_layers_project_quant`  
> 验证日期：2026-12-07（容器主机名：`8d6915ccb1ae`，宿主机驱动：`npu-smi 25.2.1`）

## 1. 项目已有环境文档盘点

项目目录中原先已存在以下环境相关文档：

| 文件路径 | 原适用环境 | 与当前机器的差异 |
|---|---|---|
| `docs/ENVIRONMENT.md` | Linux x86_64 + NVIDIA GPU（CUDA 12.8、PyTorch 2.10） | 面向 NVIDIA 显卡训练与评测，不适用于 Ascend NPU |
| `docs/REMOTE_ENVIRONMENT.md` | 原 NVIDIA 服务器 `/home/liuhao/...`（Conda `qwen` 环境） | 仅记录旧 GPU 服务器配置 |
| `README.md`（“昇腾 910B2 量化推理”一节） | 旧昇腾服务器（CANN 9.2.1 + Python 3.12.16） | 当前容器出厂为 CANN 8.2.RC1 + Python 3.11.13，且原 `.venv-ascend-fp` 软链失效 |

当前服务器已**并行配置好两套互不干扰的环境**（强烈推荐使用 **CANN 9.2.1** 环境）：

1. **推荐环境（CANN 9.2.1 + `.venv-ascend-cann9`）**：
   - 安装位置：`/data/Ascend/cann921`（Toolkit + 910b-ops + NNAL ATB 9.2.1）
   - 激活脚本：`source scripts/activate_ascend_cann9.sh`
   - 基准脚本：`bash scripts/benchmark_ascend_cann9.sh 20 10`
   - 实测效果（60 条 Data5 样本、`batch_size=10`、严格 BF16 激活不量化）：
     - 对比**优化后 FP**（`--merge-lora --ascend-dense-mlp --ascend-gdn --ascend-decode-graph`）：**`1.340x`（+34.0%）** ✅（检测任务 **`1.476x` / +47.6%**）
     - 对比**原生 FP**（`BF16 + LoRA`）：**`7.97x`（+697%）** ✅
2. **保留兼容环境（CANN 8.2.RC1 + `.venv-ascend-fp`）**：
   - 保留系统自带 `/usr/local/Ascend/ascend-toolkit`（8.2.RC1）与系统 `vllm`/`vllm-ascend` 不受影响
   - 激活脚本：`source scripts/activate_ascend.sh`
   - 基准脚本：`bash scripts/benchmark_ascend_cann82.sh 20 10`
   - 实测效果（60 条 Data5 样本、`batch_size=10`）：对比**原生 FP** **`6.44x`（+544%）** ✅

---

## 2. 当前服务器软硬件与依赖清单

### 2.1 硬件与系统基础
- **CPU**：HiSilicon Kunpeng-920 (`aarch64`, 192 核)
- **NPU**：Huawei Ascend **910B2**（单卡 64GB HBM）
- **驱动**：`npu-smi 25.2.1`（已写入 `/etc/ld.so.conf.d/ascend_driver.conf` 并执行 `ldconfig` 修复 `libc_sec.so` / `libascend_hal.so`）

### 2.2 推荐环境：CANN 9.2.1 + `.venv-ascend-cann9`
- **CANN 路径**：`/data/Ascend/cann921/cann-9.2.1/set_env.sh` + `/data/Ascend/cann921/nnal/atb/set_env.sh`
- **Python 虚拟环境**：`/data/quant/qwen_lora_layers_project_quant/.venv-ascend-cann9`（基于 `/usr/local/python3.11.13` 独立创建，不混用系统 site-packages）

| 依赖包 | 版本 | 说明 |
|---|---|---|
| `torch` | `2.10.0+cpu` | PyTorch CPU/NPU wheel |
| `torchvision` | `0.25.0+cpu` | 图像预处理依赖 |
| `torch-npu` | `2.10.0.post7` | 配套 CANN 9.2.1，提供 `npu_weight_quant_batchmatmul`、`npu_chunk_gated_delta_rule`、`npu_rms_norm`、`npu_swiglu`、`NPUGraph` |
| `triton-ascend` | `3.2.0` | 编译运行 `test/ascend_gdn.py` 的单 token DeltaNet 与 GatedRMSNorm 内核（需安装 `pybind11`） |
| `transformers` | `5.19.0` | 支持 `Qwen3_5ForConditionalGeneration` |
| `peft` | `0.20.0` | 加载 LoRA 适配器 |
| `accelerate` | `1.14.0` | 模型加载与设备映射 |
| `pycocotools` | `2.0.11` | 检测任务 COCO mAP 评测 |

### 2.3 兼容环境：CANN 8.2.RC1 + `.venv-ascend-fp`
- **CANN 路径**：`/usr/local/Ascend/ascend-toolkit/set_env.sh` + `/usr/local/Ascend/nnal/atb/set_env.sh`
- **Python 虚拟环境**：`/data/quant/qwen_lora_layers_project_quant/.venv-ascend-fp`（`--system-site-packages`，复用系统 `torch 2.7.1+cpu` + `torch-npu 2.7.1.dev20250724`，并安装 `transformers==5.19.0`、`peft==0.20.0`、`accelerate==1.14.0`、`pycocotools==2.0.11`）

---

## 3. 从零复现 CANN 9.2.1 环境步骤

### 步骤 1：修复 Ascend 驱动共享库路径
```bash
cat > /etc/ld.so.conf.d/ascend_driver.conf <<'CONF'
/usr/local/Ascend/driver/lib64/driver
/usr/local/Ascend/driver/lib64/common
CONF
ldconfig
npu-smi info
```

### 步骤 2：下载并并行安装 CANN 9.2.1（不覆盖系统 CANN 8.2）
> 当前服务器安装包已缓存在 `/data/cann921_installers/`（约 4.3GB，如无需保留可随时 `rm -rf /data/cann921_installers` 释放空间）。

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
mkdir -p /data/cann921_installers && cd /data/cann921_installers
BASE="https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1"
for f in \
  "Ascend-cann-toolkit_9.2.1_linux-aarch64.run" \
  "Ascend-cann-910b-ops_9.2.1_linux-aarch64.run" \
  "Ascend-cann-nnal_9.2.1_linux-aarch64.run"; do
  curl -fL -H "Referer: https://www.hiascend.com/" -o "$f" "$BASE/$f"
  chmod +x "$f"
done

unset ASCEND_TOOLKIT_HOME ASCEND_OPP_PATH ASCEND_AICPU_PATH ASCEND_HOME_PATH TOOLCHAIN_HOME PYTHONPATH
mkdir -p /data/Ascend/cann921
./Ascend-cann-toolkit_9.2.1_linux-aarch64.run --full --quiet --install-path=/data/Ascend/cann921
source /data/Ascend/cann921/cann-9.2.1/set_env.sh
./Ascend-cann-910b-ops_9.2.1_linux-aarch64.run --install --quiet --install-path=/data/Ascend/cann921
./Ascend-cann-nnal_9.2.1_linux-aarch64.run --install --quiet --install-path=/data/Ascend/cann921
```

### 步骤 3：创建 `.venv-ascend-cann9` 并安装 Python 依赖
```bash
cd /data/quant/qwen_lora_layers_project_quant
/usr/local/python3.11.13/bin/python3 -m venv .venv-ascend-cann9
source scripts/activate_ascend_cann9.sh
pip install --upgrade pip
pip install --no-cache-dir \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.10.0+cpu torchvision==0.25.0+cpu \
  torch-npu==2.10.0.post7 \
  transformers==5.19.0 peft==0.20.0 accelerate==1.14.0 pycocotools==2.0.11 \
  numpy pillow scipy pyyaml attrs decorator psutil ml_dtypes cloudpickle pybind11 \
  triton-ascend==3.2.0
```

---

## 4. 代码优化与修复记录

在严格保持**激活不量化（BF16）**、**保留现有 `/data/quant/model/base`（INT4 g=64 + INT8 per-channel）与 `/data/quant/model/adapter` 权重不变**的前提下，仅对两处推理代码做了针对性优化（均保留 `.orig` 原始备份）：

1. **`test/ascend_gdn.py`（备份 `test/ascend_gdn.py.orig`）**：
   - 将 `gated_rms_norm` 的 `rows` 和 `programs` 参数移除 `tl.constexpr`，修复多任务/多分辨率下批次序列长度变化触发 Triton 重复编译（每次 ~2.5s~5.5s）的性能退化，使内核全生命周期仅编译一次（后续不同 `rows` 耗时 ~0.4ms）。
2. **`test/ascend_inference.py`（备份 `test/ascend_inference.py.orig`）**：
   - `AscendQuantMLP` 接入原生 `torch_npu.npu_swiglu`；
   - `AscendQuantLinear` / `AscendFusedQuantLinear` 用 `.add_(F.linear(...) @ ...)` 替代 `torch.addmm`；
   - 为 CANN 8.2.RC1 补充纯 NPU 分块递归 64×64 下三角求逆（替代 `solve_triangular` CPU 回退）、无 `Conv2D` aclop 的因果卷积更新、无 Triton 时的 `AscendNativeGatedRMSNorm` 以及 `NPUGraph` 解码图兼容（CANN 9.2.1 下自动走原生 `npu_chunk_gated_delta_rule` + Triton 路径）。

---

## 5. 日常使用与一键评测命令

### 5.1 激活 CANN 9.2.1 推理环境（推荐）
```bash
cd /data/quant/qwen_lora_layers_project_quant
source scripts/activate_ascend_cann9.sh
```

### 5.2 一键运行优化后 FP vs 量化模型对比评测（CANN 9.2.1）
```bash
cd /data/quant/qwen_lora_layers_project_quant
bash scripts/benchmark_ascend_cann9.sh 20 10
```
- 参数 1：每任务测试样本数（默认 `20`，`--task all` 共 60 条）；
- 参数 2：`batch_size`（默认 `10`）；
- 自动校验：`activation_dtype == "bfloat16"`、数据 SHA256 一致、0 无效预测、`decode_graph_replays > 0`，并检查样本吞吐与输出 token 吞吐是否均 `> 1.30x`。

### 5.3 单独运行量化模型推理（W4A16/W8A16）
```bash
source scripts/activate_ascend_cann9.sh
python -B -u test/test_lora.py \
  --model /data/quant/model/base \
  --adapter /data/quant/model/adapter \
  --allow-base-model-path-change \
  --data-root /data/quant/data/data_new_5 \
  --task all --split test --prompt-version categories \
  --limit 20 --batch-size 10 \
  --device npu:0 --dtype bfloat16 --attention sdpa --no-enable-thinking \
  --detection-max-new-tokens 512 \
  --ascend-packed --ascend-gdn --ascend-causal-conv --ascend-decode-graph \
  --benchmark --output-dir outputs/quant-cann9-run --execute
```

### 5.4 单独运行 FP 模型推理（原生或优化版）
```bash
source scripts/activate_ascend_cann9.sh
python -B -u test/test_lora.py \
  --model /data/quant/fp_model/Qwen3.5-9B \
  --adapter /data/quant/fp_model/checkpoint-18396 \
  --allow-base-model-path-change \
  --data-root /data/quant/data/data_new_5 \
  --task all --split test --prompt-version categories \
  --limit 20 --batch-size 10 \
  --device npu:0 --dtype bfloat16 --attention sdpa --no-enable-thinking \
  --detection-max-new-tokens 512 \
  --merge-lora --ascend-dense-mlp --ascend-gdn --ascend-causal-conv --ascend-decode-graph \
  --benchmark --output-dir outputs/fp-cann9-run --execute
```
*(如需测未优化的原生 FP 基线，去掉 `--merge-lora --ascend-dense-mlp --ascend-gdn --ascend-causal-conv --ascend-decode-graph` 即可。)*

---

## 6. 实测验证结果汇总（60 条 Data5 样本，`batch_size=10`）

- 实测目录（CANN 9.2.1）：`outputs/bench-cann921-b10-fixed-20261207-101329`
- 实测目录（CANN 8.2.RC1 原生 FP 对照）：`outputs/ascend-cann82-benchmark-20261207-092551`
- 数据指纹：`d931489030b196552976701b19ae97f8487fba3c7822448e3709c41be3088492`（三组完全一致，0 无效预测）
- 单元测试：13/13 全部通过

| 对比组 | 总耗时 (60 样本) | 样本吞吐 (`samples/s`) | Token 吞吐 (`tok/s`) | Detection 耗时 | Classification 耗时 | Understanding 耗时 | 相对优化后 FP | 相对原生 FP |
|---|---|---|---|---|---|---|---|---|
| **原生 FP** (`BF16 + LoRA`) | `118.81 s` | `0.505` | `16.60` | `63.26 s` | `28.88 s` | `26.67 s` | — | `1.00x` |
| **优化后 FP（CANN 9.2.1）** (`merge-lora + dense-mlp + GDN + Graph`) | `19.98 s` | `3.003` | `98.71` | `14.94 s` | `2.96 s` | `2.08 s` | `1.00x` | `5.95x` |
| **优化后量化（CANN 9.2.1）** (`INT4/INT8 + BF16 激活 + Triton GDN + Graph`) | **`14.91 s`** | **`4.025`** | **`132.28`** | **`10.12 s` (`1.476x`)** | **`2.80 s` (`1.056x`)** | **`1.99 s` (`1.048x`)** | **`1.340x` (+34.0%) ✅** | **`7.97x` (+697%) ✅** |

**精度指标对比（同一批 60 条样本）**：
- **Detection**：优化后 FP `mAP50=1.0000 / mAP=0.8143` vs 量化 `mAP50=1.0000 / mAP=0.7986`
- **Classification**：优化后 FP `ACC=1.0000` vs 量化 `ACC=1.0000`
- **Understanding**：优化后 FP `QA ACC=0.9500` vs 量化 `QA ACC=0.9000`

---

## 7. 模型量化压缩代码环境说明（`tools/quantize_qwen35_awq.py`）

- 项目内量化压缩代码依赖 `llm-compressor/`（要求 `torch>=2.10.0`、`compressed-tensors>=0.20.1`、`accelerate>=1.15.0`、`datasets>=4.8.4`、`auto-round>=0.15.1`、`nvidia-ml-py`），面向 **NVIDIA GPU** 离线量化环境（本机 `/data/quant/model/` 中的量化权重已离线生成，详见 `/data/quant/model/quantization_report.json`）。请勿在 `.venv-ascend-cann9` 或 `.venv-ascend-fp` 中安装 `llm-compressor` 以免破坏 NPU 推理依赖。
