# Qwen3.5 环境安装

项目根目录的 `environment.yml` 包含当前 LoRA 训练、模型测试及 mAP/ACC 评测所需环境，供 **Linux x86_64 + NVIDIA GPU 服务器**使用。当前 Windows 数据准备电脑不需要安装此完整环境。

环境文件与 requirements 文件的分工见 [文件功能清单](FILES.md#1-根目录文档和环境文件)。

默认组合：Python 3.11、PyTorch 2.10.0 / torchvision 0.25.0（CUDA 12.8）、MS-SWIFT 4.5.3、Transformers 5.16.0、PEFT 0.20.0、Accelerate 1.14.0，另包含图像处理、数据转换和 pycocotools 评测依赖。

## 安装

```bash
cd /server/path/qwen_multitask_project
nvidia-smi
conda env create -f environment.yml
conda activate qwen
python -m pip check
```

普通 pip 包通过阿里云镜像下载；CUDA 版 PyTorch 仍从 PyTorch 官方源下载，环境文件中的 Conda 渠道为 conda-forge。镜像不会替代所有外部下载源。环境文件不下载模型权重，也不会启动训练。

当前未取得服务器驱动信息，文件先选用 CUDA 12.8 wheel。**服务器 NVIDIA 驱动需支持该运行时。** `nvidia-smi` 中的 CUDA Version 表示驱动支持的最高 CUDA 版本，不是本机 CUDA Toolkit 的安装版本。如果需要其他 CUDA wheel，请参照 [PyTorch 官方版本组合](https://pytorch.org/get-started/previous-versions/)，同时修改 extra-index-url、torch 和 torchvision 的 CUDA 后缀，不要只改其中一项。普通 wheel 推理/训练不需要另外安装同版 CUDA Toolkit；编译可选加速包时则需要相应编译环境。

## 更新已有环境

```bash
conda env update -n 你的环境名 -f environment.yml
conda activate 你的环境名
python -m pip check
```

`-n` 指定实际更新的环境；不需要修改 YAML 的 name。不加 `--prune`。更新会按文件约束调整 Python/PyTorch/Transformers 等包，可能影响同一环境中的其他项目。

已有合适的 PyTorch/CUDA 环境，也可只安装 `requirements-train.txt`；该文件不显式固定 PyTorch，但 pip 仍可能根据依赖约束调整已有包，安装后应检查版本和 `pip check`。

## 安装后检查

```bash
python -c "import torch, torchvision, swift, peft; from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor; from pycocotools.coco import COCO; print('torch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('bf16:', torch.cuda.is_available() and torch.cuda.is_bf16_supported())"
python -m unittest discover -s tests -v
python tools/launch_training.py --stage smoke
```

默认训练使用 bf16，需要检查 `CUDA available` 和 `bf16` 均为 True。最后一条命令仅预览；确认模型路径、数据和显存配置后再参照 [训练说明](TRAINING.md) 添加 `--execute`。

默认 SDPA、单卡或 DDP 配置无需 DeepSpeed、flash-attn。只有选择相应训练参数时才安装它们。Qwen3.5 线性注意力的 `flash-linear-attention` / `causal-conv1d` 也是可选加速项，需要按服务器 CUDA/PyTorch 版本安装，未放入基础环境文件。

已在远程服务器创建 `qwen` 环境并完成安装、依赖检查和 CPU 验证，记录见 [远程环境说明](REMOTE_ENVIRONMENT.md)；正式 GPU 训练仍未验证。`environment.yml` 不是所有间接依赖都锁定的 lockfile，实际解析版本已保存在远程 `outputs/server_setup/requirements-server-lock.txt`。后续可重新记录：

```bash
python -m pip freeze > requirements-server-lock.txt
```

如果只在当前电脑继续处理数据，沿用 `requirements-prep.txt` 即可；运行 mAP 逻辑测试还需 numpy 和 pycocotools，无需加载模型。
