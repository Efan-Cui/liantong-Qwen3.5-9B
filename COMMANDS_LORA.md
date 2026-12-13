# 可选层 LoRA 完整命令

在服务器qwen_lora_layers_project目录运行。以下均为新建LoRA训练，基座路径和数据路径按实际位置替换；不使用MODEL_PATH环境变量。默认数据为已上传的data_new_3。所有命令中的续行反斜杠后不要加空格。

## 1. 全部语言层 + 视觉最后4层（单卡示例）

这是针对小目标/多目标问题的实验配置，不保证比纯语言LoRA准确率更高。连接模块保持冻结。视觉LoRA增加显存占用；如果batch=4不足以运行，改batch=2、累积=8可保持有效batch为16。

```bash
python tools/launch_training.py \
  --model "/home/featurize/work/liantong/Models/Qwen3.5-9B" \
  --data-root "/home/featurize/data_new_3" \
  --tasks detection \
  --prompt-version categories \
  --output-dir "outputs/qwen35-lora-langlast0-visionlast27-aligner-data_new_3-10ep" \
  --lora-last-n-layers 0 \
  --vision-last-n-layers 27 \
  --lora-aligner \
  --nproc 1 \
  --port 29542 \
  --epochs 10 \
  --batch-size 4 \
  --gradient-accumulation-steps 4 \
  --learning-rate 1e-5 \
  --lora-r 64 \
  --lora-alpha 128 \
  --lora-dropout 0.05 \
  --model-max-length 8192 \
  --min-pixels 16384 \
  --max-pixels 458752 \
  --workers 4 \
  --save-steps 1000 \
  --save-total-limit 10 \
  --logging-steps 10 \
  --deepspeed none \
  --attention sdpa \
  --no-enable-thinking \
  --execute
```

#新训练
```bash
python tools/launch_training.py \
  --model "/home/featurize/work/liantong/Models/Qwen3.5-9B" \
  --data-root "/home/featurize/data_new_3" \
  --tasks detection \
  --prompt-version categories \
  --init-adapter "outputs/qwen35-lora-langlast16-visionlast8-aligner-data_new_3-8epochs/checkpoint-17472" \
  --output-dir "outputs/qwen35-lora-langlast16-visionlast8-aligner-data_new_3-8epochs_add6ep" \
  --nproc 1 \
  --port 29542 \
  --epochs 6 \
  --batch-size 4 \
  --gradient-accumulation-steps 4 \
  --learning-rate 1e-5 \
  --lora-r 64 \
  --lora-alpha 128 \
  --lora-dropout 0.05 \
  --model-max-length 8192 \
  --min-pixels 16384 \
  --max-pixels 458752 \
  --workers 4 \
  --save-steps 1000 \
  --save-total-limit 4 \
  --logging-steps 10 \
  --deepspeed none \
  --attention sdpa \
  --no-enable-thinking \
  --execute
```


没有增加val过程。比较实验请保持数据、学习率、有效batch、轮数等一致，只改变范围。测试集含数据筛选/裁剪，指标解释见data_new_3文档。

## 2. 全部语言层、冻结视觉（对照）

复制上述完整命令，只替换以下三行；这是替换片段，不能单独运行：

```bash
  --output-dir "outputs/qwen35-lora-langall-visionnone-data_new_3" \
  --language-layers all \
  --vision-last-n-layers 0 \
```

## 3. 语言最后16层 + 视觉最后8层

删除第一组命令的language-layers行，替换为下面的范围和输出目录；其余参数不变：

```bash
  --output-dir "outputs/qwen35-lora-langlast16-visionlast8-data_new_3" \
  --lora-last-n-layers 16 \
  --vision-last-n-layers 8 \
```

## 4. 按明确编号选择

以下示例语言0–7、24–31层，视觉0–3层；范围包含两端。删除原language-layers和vision-last-n-layers行后替换：

```bash
  --output-dir "outputs/qwen35-lora-custom-layers-data_new_3" \
  --language-layers "0-7,24-31" \
  --vision-layers "0-3" \
```

## 5. 仅视觉LoRA，或增加连接模块LoRA

只训练视觉最后4层（语言基座及其适配分支不参与训练）：

```bash
  --output-dir "outputs/qwen35-lora-visionlast4-only-data_new_3" \
  --language-layers none \
  --vision-last-n-layers 4 \
```

对任一配置额外加入以下一行，即在merger上也添加LoRA；这不是全参数训练merger：

```bash
  --lora-aligner \
```

只训练merger时，设language-layers none、vision-last-n-layers 0，并加lora-aligner。启用全部视觉blocks可用vision-layers all（移除vision-last-n-layers行）。

## 6. 多卡

若希望4卡有效batch仍为16，将完整命令中的对应参数替换为：

```bash
  --nproc 4 \
  --batch-size 1 \
  --gradient-accumulation-steps 4 \
```

有效batch=GPU数×每卡batch×累积步数。每张卡加载自己的模型副本，4卡显存不能当作单卡显存相加。

## 7. 测试新adapter（单卡）

下例checkpoint-500仅为路径示例，替换为实际保存的checkpoint；测试无需重复指定层数。

```bash
python evaluation/evaluate_lora.py \
  --model "/home/featurize/work/liantong/Models/Qwen3.5-9B" \
  --adapter "outputs/qwen35-lora-langlast0-visionlast27-aligner-data_new_4-4ep-clas_det/checkpoint-18396" \
  --data-root "/home/featurize/data_new_3" \
  --task "detection","classification" \
  --split test \
  --prompt-version categories \
  --output-dir "outputs/eval-langlast0-visionlast27-aligner-data_new_4-4ep-clas_det/checkpoint-18396" \
  --batch-size 16 \
  --merge-lora \
  --dtype bfloat16 \
  --attention sdpa \
  --min-pixels 16384 \
  --max-pixels 458752 \
  --no-enable-thinking \
  --detection-max-new-tokens 4096 \
  --classification-max-new-tokens 128 \
  --limit 0 \
  --execute
```

```bash
python evaluation/evaluate_lora.py \
  --model "/home/featurize/work/liantong/Models/Qwen3.5-9B" \
  --adapter "outputs/qwen35-lora-langlast0-visionlast27-aligner-data_new_3-10ep/checkpoint-21840" \
  --data-root "/home/featurize/data_new_3" \
  --task detection \
  --split test \
  --prompt-version categories \
  --output-dir "outputs/eval-langlast0-visionlast27-aligner-data_new_3-10ep/checkpoint-21840" \
  --batch-size 16 \
  --merge-lora \
  --dtype bfloat16 \
  --attention sdpa \
  --min-pixels 16384 \
  --max-pixels 458752 \
  --no-enable-thinking \
  --detection-max-new-tokens 4096 \
  --classification-max-new-tokens 128 \
  --limit 0 \
  --execute
```

#分类
``` bash
python evaluation/evaluate_lora.py \
  --model "/home/featurize/work/liantong/Models/Qwen3.5-9B" \
  --adapter "outputs/qwen35-lora-langlast0-visionlast13-aligner-data_new_3-8ep/checkpoint-17472" \
  --data-root "/home/featurize/data_new_3" \
  --task classification  \
  --split test \
  --prompt-version categories \
  --output-dir "outputs/eval-langlast0-visionlast13-aligner-data_new_3-8ep/checkpoint-17472-classification " \
  --batch-size 16 \
  --merge-lora \
  --dtype bfloat16 \
  --attention sdpa \
  --min-pixels 16384 \
  --max-pixels 458752 \
  --no-enable-thinking \
  --detection-max-new-tokens 4096 \
  --classification-max-new-tokens 128 \
  --limit 0 \
  --execute
```

#qwen
```bash
python evaluation/evaluate_lora.py \
  --model "/home/featurize/work/liantong/Models/Qwen3.5-9B" \
  --base-only \
  --data-root "/home/featurize/data_new_3" \
  --task detection \
  --split test \
  --prompt-version categories \
  --output-dir "outputs/eval-qwen35-base-detection-data_new_3" \
  --batch-size 8 \
  --dtype bfloat16 \
  --attention sdpa \
  --min-pixels 16384 \
  --max-pixels 458752 \
  --no-enable-thinking \
  --detection-max-new-tokens 4096 \
  --limit 0 \
  --execute
```


bdd100k
```bash
python evaluation/evaluate_lora.py \
  --model "/home/featurize/work/liantong/Models/Qwen3.5-9B" \
  --adapter "outputs/qwen35-lora-langlast0-visionlast27-aligner-data_new_3-10ep/checkpoint-21840" \
  --data-root "/home/featurize/data_pro" \
  --task detection \
  --split test \
  --prompt-version categories \
  --output-dir "outputs/eval-langlast0-visionlast27-aligner-checkpoint21840-bdd100k-test" \
  --batch-size 16 \
  --merge-lora \
  --dtype bfloat16 \
  --attention sdpa \
  --min-pixels 16384 \
  --max-pixels 458752 \
  --no-enable-thinking \
  --detection-max-new-tokens 4096 \
  --classification-max-new-tokens 128 \
  --limit 0 \
  --execute
```


## 8. 恢复训练的约束

中断恢复：使用原训练命令、相同层范围和原output-dir，额外添加resume。训练已完成再使用同样总轮数，不会自动追加轮数。

继承旧LoRA开启新阶段：使用新的output-dir，添加init-adapter，并移除language-layers、vision-layers、非零last-n参数和lora-aligner。这种方式只继续训练原adapter已经包含的模块，不扩大范围。

```bash
  --init-adapter "outputs/previous-run/checkpoint-500" \
```

要比较新增视觉LoRA与原方案，请新建适配器，不使用旧纯语言adapter的严格resume或init-adapter冒充扩大范围。
