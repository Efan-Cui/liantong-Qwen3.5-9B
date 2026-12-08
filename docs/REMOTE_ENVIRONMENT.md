# 已配置的远程环境

远程项目：`/home/liuhao/data_hw/Project/LianTong_Project/qwen_multitask_project`。

Conda 环境名：**qwen**；环境目录：`/home/liuhao/.conda/envs/qwen`。

```bash
source /home/public/anaconda3/etc/profile.d/conda.sh
conda activate qwen
cd /home/liuhao/data_hw/Project/LianTong_Project/qwen_multitask_project
```

已安装 Python 3.11.16、PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、MS-SWIFT 4.5.3、Transformers 5.16.0、PEFT 0.20.0、Accelerate 1.14.0 和 pycocotools 等依赖。该环境的 `pip.conf` 已配置阿里云镜像与用户指定的 trusted-host，不影响其他 Conda 环境。

安装后已验证：

- `pip check` 无依赖冲突。
- Qwen3.5、MS-SWIFT、PEFT、图像/评测模块可导入，MS-SWIFT SFT CLI 可运行。
- 项目 24 项单元测试通过，包含 mAP/ACC 和置信度 100% 的口径检查。
- 训练命令预览及每任务 2 张现有测试图片的读取通过。
- CPU 随机小型 Qwen3.5 的图文前向、LoRA 反向传播通过；这不是预训练 9B 模型的正式训练。
- decord CPU 视频读取通过。

全部测试隐藏 GPU，没有下载模型权重，没有启动正式微调。CUDA 12.8 wheel 已安装，但真实 GPU 计算、9B 显存需求及完整模型训练/推理，仍需等待可用显卡后验证。

## 日志与复现

项目 `outputs/server_setup/` 保存：

- `environment_report.json`：环境版本、路径和验证结果。
- `requirements-server-lock.txt`：该服务器最终 pip freeze。
- `install.log`、`validation.log`、`tiny_probe.log`：安装与测试过程。
- `tiny_model_probe.json`：CPU 小模型验证结果。
- `decord_wheel_repair.json`：decord 打包标签修复记录。

decord 0.6.0 发布 wheel 的文件名是 `py3-none`，内部 WHEEL 标签却是 `cp36-cp36m`，新版 pip 因此报平台不匹配。已将其内部标签校正为与发布文件名一致，并重建 RECORD 哈希；Python 代码和共享库没有修改。原始及修复后的 wheel、修复脚本均保存在 `outputs/server_setup/`。修复后 pip 检查与实际视频解码均通过。版本清单中的 decord 会指向该服务器的修复 wheel，跨机器复现时需一并迁移或重新执行修复脚本。

当前 GPU 忙碌时只运行不加载模型的检查：

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES="" python tools/launch_training.py --stage smoke
CUDA_VISIBLE_DEVICES="" python tools/run_evaluation.py --limit 2
```

显卡可用后，按 [训练说明](TRAINING.md) 设置实际基础模型路径，先执行 smoke，再进行正式 LoRA 训练和 mAP/ACC 评测。
