# VOC2007 微调与测试

在 qwen_lora_project 目录运行以下命令。代码复用原 tools/launch_training.py 和 evaluation/evaluate_lora.py，不修改原任务配置。环境沿用现有环境，无新增依赖；这里没有执行数据转换、训练或冒烟测试。

## 1. 转换原始 VOC 数据

```bash
python voc/prepare_data.py \
  --voc-root "./vocdata" \
  --output "./voc/data" \
  --train-split train
```

读取 VOCdevkit-trainval/VOC2007 与 VOCdevkit-test/VOC2007 下的 ImageSets/Main、Annotations 和 JPEGImages。默认按官方 train/val/test 划分；使用 `--train-split trainval` 可合并官方 train 和 val 训练，此时不输出 val，避免拿训练图像做验证。test 始终来自独立测试部分，不进入训练。

输出 detection/train_qwen_categories.jsonl、val/test 对应文件、classes.txt、图片和 preparation_report.json。图片优先硬链接，跨磁盘时复制，不修改原始文件。硬链接图片不要原地编辑；移动至服务器时需携带完整的 voc/data，或在服务器重新转换。输出非空时拒绝覆盖，请换一个输出目录。

使用原 category_prompt 提示词、VOC 原始 20 类名称和 0–1000 整数 xyxy。VOC 一基包含端点坐标转换为零基边界后归一化。difficult 对象默认保留为普通目标，退化的量化框跳过并计数；空目标图片保留为 []。

## 2. 4 卡 LoRA 微调

```bash
python voc/train.py \
  --model "../qwen_multitask_sft_project/Models/Qwen3.5-9B" \
  --data-root "./voc/data" \
  --output-dir "./voc/outputs/qwen35-lora-voc-5epochs" \
  --nproc 4 \
  --epochs 5 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 5e-5 \
  --lora-r 64 \
  --lora-alpha 128 \
  --lora-dropout 0.05 \
  --lora-last-n-layers 0 \
  --model-max-length 8192 \
  --min-pixels 16384 \
  --max-pixels 458752 \
  --deepspeed none \
  --attention sdpa \
  --no-enable-thinking \
  --save-steps 100 \
  --save-total-limit 2 \
  --execute
```

训练机制与原任务相同：MS-SWIFT + PEFT、默认 DDP、bf16、梯度检查点、cosine、3% warmup，冻结视觉编码器及对齐层。默认不启用思考；可改成 --enable-thinking。原入口支持的层数选择、来源筛选、完整断点恢复 --resume 和权重续训 --init-adapter 均保留。权重续训必须使用新输出目录；LoRA 结构继承旧 adapter。

示例参数是 VOC 新训练配置，可自行调整；没有更改共享入口的默认超参数。训练仍不自动执行验证（与原流程相同），需要用下面的测试入口指定 --split val 单独查看验证指标。

## 3. 4 卡测试

```bash
torchrun --standalone --nnodes 1 --nproc_per_node 4 \
  voc/test.py \
  --model "../qwen_multitask_sft_project/Models/Qwen3.5-9B" \
  --adapter "./voc/outputs/qwen35-lora-voc-5epochs" \
  --data-root "./voc/data" \
  --split test \
  --output-dir "./voc/outputs/eval-voc-5epochs" \
  --batch-size 4 \
  --merge-lora \
  --dtype bfloat16 \
  --attention sdpa \
  --min-pixels 16384 \
  --max-pixels 458752 \
  --no-enable-thinking \
  --detection-max-new-tokens 4096 \
  --limit 0 \
  --execute
```

adapter 可填写训练输出目录（自动找最新有效 checkpoint），或具体 checkpoint 路径。单卡改用 python voc/test.py。测试原模型时去掉 --adapter 和 --merge-lora，加入 --base-only。开启思考用 --enable-thinking，并可设置 --detection-max-new-tokens 8192。中断续测保留原参数，增加 --resume。

每卡只加载一次模型，按原方法切分样本、批量生成，rank 0 合并 predictions.jsonl 并输出 metrics.json、invalid_predictions.json 和按来源指标。格式审查、整图无效判定、置信度处理、COCO mAP/AP50 与 IoU50 P/R/F1 均复用原流程。

这些是本项目的 COCO 风格评测指标，并非 VOC2007 官方 11 点 AP；当前评测不会按 VOC 官方规则忽略 difficult 框。保持原方法便于项目内部比较，但不能将其直接标为官方 VOC 分数。

## 4. 仅重新计算指标

```bash
python evaluation/evaluate_predictions.py \
  --run-dir "./voc/outputs/eval-voc-5epochs" \
  --project-root "./voc" \
  --max-dets 100
```

数据路径由已有运行记录读取；需要保留转换后的数据。训练/推理入口都可以用 --data-root 指定其他转换数据目录，不能直接指向原始 XML 数据目录。VOC 专属配置位于 voc/configs，不修改项目原 configs/dataset_categories.json。
