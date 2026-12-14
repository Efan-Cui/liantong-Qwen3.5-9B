# Qwen3.5-9B 模型量化与部署优化模块

重新量化请看[模型量化与压缩模块使用说明](../docs/模型量化与部署优化模块/模型量化与压缩模块使用说明.md)。本地推理、API 服务和性能评测请看[推理优化与部署模块使用说明](../docs/模型量化与部署优化模块/推理优化与部署模块使用说明.md)。

`Quantizer` 用于在 NVIDIA CUDA 环境生成混合 INT4/INT8 基座和配套 FP16 LoRA。`InferenceEngine` 在昇腾上加载两者，支持本地图片、视频和文本。已有交付权重时可直接从昇腾推理开始。

## 昇腾推理

在项目根目录按[部署环境说明](../docs/环境说明/部署环境与依赖库配置说明.md)准备 CANN 9.2.1、torch-npu 和 Python 3.11，然后执行以下命令。项目内脚本可直接使用源码，安装后也可在其他目录导入。若已取得 wheel 安装包，可将下面的 `python -m pip install .` 换成 `python -m pip install ./outputs/qwen_quant_deploy-0.1.0-py3-none-any.whl`。安装包仅含模块代码，硬件依赖按运行平台单独安装。

```bash
source scripts/activate_ascend_cann9.sh
python -m pip install -r requirements-serve.txt
python -m pip install .
```

每个进程创建一次引擎，多次调用 `infer` 复用模型和解码图。

```python
from quant_deploy import InferenceEngine

engine = InferenceEngine(
    model_path="/data/quant/model/base",
    adapter_path="/data/quant/model/adapter",
    device="npu:0",
    memory_profile="32g",
)
print(engine.infer("请描述图片中的主要物体。", image_path="./photo.jpg"))
print(engine.infer(
    "Describe what is happening in this video in detail.",
    video_path="/data/quant/data/video/N1cdUjctpG8.mp4",
    max_tokens=256,
))
```

每次传入一个非空 `prompt`，可附带一张图片或一个视频。返回值为回答字符串。单次 `max_tokens` 取值从 1 到引擎的 `max_new_tokens`，默认上限 512。显存档位 `32g` 和 `64g` 控制分批及缓存参数。要限制 PyTorch 的 NPU 分配预算，可在创建引擎时传入 `memory_limit_gb=30`。

同一个本地引擎串行执行生成。多用户并发请使用[推理 API](../docs/推理服务接口/模型推理API接口及调用文档.md)，服务会按解码参数、媒体类型和 token 预算自动合批。

```bash
bash scripts/serve_ascend.sh --backend ascend --memory-profile 32g \
  --model /data/quant/model/base --adapter /data/quant/model/adapter \
  --device npu:0 --port 1201
```

## CUDA 量化与压缩

在 NVIDIA 机器的独立 Python 3.11 环境中准备支持 CUDA 的 PyTorch。以下命令使用项目附带的 llm-compressor 源码，安装时指定源码快照的版本号。量化依赖由该子项目声明。

```bash
SETUPTOOLS_SCM_PRETEND_VERSION=0.15.1.dev66+g2de1fe83f python -m pip install ./llm-compressor
python -m pip install .
python -c "import torch; assert torch.cuda.is_available()"
```

示例使用已准备好的 512 条 Data5 训练样本。校准目录需包含 `manifest.json`、`calibration.jsonl` 和其中引用的图片。若需重新抽取，指定原始数据目录和新的输出目录。

```bash
python tools/prepare_data5_calibration.py --data-root /data/quant/data/data_new_5 \
  --output-dir ./outputs/data5_calibration
```

将 `calibration_dir` 设为实际校准目录。导出目录应为空或尚未创建。

```python
from quant_deploy import Quantizer

quantizer = Quantizer(
    model_path="/data/quant/fp_model/Qwen3.5-9B",
    adapter_path="/data/quant/fp_model/checkpoint-18396",
    method="awq_gptq",
    weight_layout="qa-g64",
)
report = quantizer.quantize(
    calibration_dir="/data/quant/data5_calibration",
    output_dir="/data/quant/quantized_model",
)
print(f"权重体积减少 {report['reduction_percent']:.2f}%")
```

等效命令如下。

```bash
python tools/quantize_qwen35_awq.py \
  --model /data/quant/fp_model/Qwen3.5-9B \
  --adapter /data/quant/fp_model/checkpoint-18396 \
  --calibration-dir /data/quant/data5_calibration \
  --output-dir /data/quant/quantized_model
```

成功后输出 `base/`、`adapter/` 和 `quantization_report.json`。将这两个目录配套传给推理引擎。导出过程会同步补偿 LoRA 权重，并核验矩阵位宽、形状和权重体积。

## 源码入口

| 目录或文件 | 职责 |
|---|---|
| [quantization](quantization/) | 校准样本准备、AWQ 缩放、GPTQ 误差补偿 |
| [compression](compression/) | 位宽分配、LoRA 补偿、打包导出与校验 |
| [optimization](optimization/) | 昇腾量化矩阵乘、算子融合、GDN、视觉优化、解码图 |
| [inference](inference/) | 加载权重、处理媒体、组批、生成回答 |
| [config.py](config.py) | 推理默认参数和显存档位 |
