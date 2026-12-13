# COCO 2017 独立图片检测

入口为 `evaluation/evaluate_coco.py`，所有推理、提示词、COCO 80 类 ID 映射、格式转换均在这一个 Python 文件内；不导入或修改原项目测试模块。沿用现有 Qwen3.5、PyTorch、Transformers、PEFT、Pillow 环境，不需要新增依赖。未执行模型测试或冒烟测试。

## 两卡批量推理

从服务器 `qwen_lora_project` 目录运行。以下模型和 adapter 路径沿用现有服务器；图片路径是示例，需替换成实际下载的 **test2017 图片目录**，不要填其上级 COCO 根目录。

```bash
torchrun --standalone --nnodes 1 --nproc_per_node 2 \
  evaluation/evaluate_coco.py \
  --model "/home/featurize/work/liantong/Models/Qwen3.5-9B" \
  --adapter "outputs/qwen35-lora-detection-10epochs/checkpoint-11410" \
  --images-dir "/home/featurize/data/coco2017/test2017" \
  --split test2017 \
  --output-dir "outputs/coco2017-test-qwen35-10epochs" \
  --batch-size 8 \
  --merge-lora \
  --attention sdpa \
  --min-pixels 16384 \
  --max-pixels 458752 \
  --no-enable-thinking \
  --max-new-tokens 4096 \
  --score-mode constant \
  --constant-score 1.0 \
  --max-dets 100 \
  --execute
```

4 卡改 `--nproc_per_node 4`。单卡改用 `python evaluation/evaluate_coco.py`，保留其余参数。每个进程只加载一次模型和 adapter；每卡独立批量处理分配到的图片，rank 0 在所有卡完成后合并结果。显存不足降低 batch-size。

测试原模型：删除 `--adapter` 和 `--merge-lora`，添加 `--base-only`。这里没有旧服务器路径字符串拦截；请自行确保使用训练 adapter 时对应的同一版原始基础模型，PEFT 的形状兼容不能证明权重版本一致。

不开启 execute 时仅检查图片清单，不加载模型、不写预测。`--limit N` 只处理全局前 N 张，生成 detections_preview.json，不能用来冒充完整提交。中断后保留原命令并加 `--resume`，需要同一输出目录、卡数、批量、参数、包版本、脚本和图片清单。残缺的 JSONL 最后一行会报错，不会静默丢弃。不要复用原项目评测输出目录。

## test-dev 子集

test2017 图片目录与 test-dev 子集不相同。仅凭图片不能确定 test-dev 成员；要提交 test-dev，请下载 COCO 官方图片信息包 `image_info_test2017.zip`，使用里面的 `image_info_test-dev2017.json`。它只包含图片信息，不需要真实框标注。

在上面命令中替换/添加：

```bash
  --split test-dev2017 \
  --image-info "/home/featurize/data/coco2017/annotations/image_info_test-dev2017.json" \
  --output-dir "outputs/coco2017-testdev-qwen35-10epochs" \
```

images-dir 仍指向 test2017 图片目录。脚本只选择清单中的图片。test-dev 模式要求 image-info，避免误把目录里的任意图片当作官方子集。

test2017 模式也建议指定 `image_info_test2017.json` 来核对完整图片清单。不提供时递归扫描 jpg/jpeg/png，并从标准数字文件名推导 image_id；无法自动证明图片下载完整。非数字文件名必须提供含 images 字段的官方信息文件。不要将 val2017 图片标为 test2017；测试验证图片使用 `--split val2017`，其输出可配合官方标注做本地 COCO 评估，但不属于隐藏测试集提交。

## 提示词与置信度

内置与原项目接近的英文检测提示词，完整列出 COCO 80 类，要求输出：

```json
[{"label":"person","bbox_2d":[100,200,400,800]}]
```

坐标是 0–1000 的整数 xyxy。脚本按实际原图宽高转换为 **像素 xywh**，例如宽 640、高 480 的图片会转换为：

```json
[{"image_id":123,"category_id":1,"bbox":[64.0,96.0,192.0,288.0],"score":1.0}]
```

category_id 使用官方不连续编号，不是简单的 1–80；例如 toothbrush 的 ID 是 90。

默认 constant 模式保留原 LoRA 的 label+bbox_2d 输出协议，统一填充 score=1.0。这满足结果字段格式，但不是模型真实置信度，分数并列会影响 AP 排序。不要把 1.0 解读成 100% 正确。

可选 `--score-mode model` 会改变提示词，要求每个对象额外生成 score 字段；这不是校准概率，现有 LoRA 也未必接受该输出协议，可能降低格式有效率。请固定评分模式后比较模型结果。默认不增加重复惩罚、不缩小图片、不从真实标注推断输出。

## 输出文件及无效结果

- `detections_test2017_qwen35_results.json` / `.zip`：完整推理后生成的 COCO bbox 结果，ZIP 根目录只有该 JSON。test-dev 模式文件名相应含 test-dev2017。
- `shards/predictions.rankN.jsonl`：逐图原始输出、思考文本、token 数、错误、尺寸及转换后的检测结果。空预测图片也有记录。
- `invalid_predictions.json`：输出格式、类别、坐标非法、思考未闭合或生成截断的图片清单。
- `summary.json`：图片数、检测数、错误及截断数量、评分方式。
- `run.json`：提示词、参数、图片清单摘要、代码/adapter 哈希及包版本，用于恢复检查。

只允许完整 JSON 或单个完整 JSON Markdown 代码块；不剪裁越界坐标、不交换反向坐标、不修补截断 JSON。一个答案含非法对象时整张图记为无效，提交结果中不给它添加检测框；合法空列表也不添加检测框，但二者在审计记录中分开统计。每图保留最多 max-dets 个框：按 score 降序，分数相同保持模型顺序，不做 NMS。

最终 JSON 只含官方字段 image_id、category_id、bbox、score，顶层为列表。脚本生成文件，不自动上传。提交前检查 summary.json 的无效率和截断率、确认选择了正确官方子集及完整图片；有文件并不等于官方平台一定接收。没有真实标注不会伪造本地 mAP。

本脚本沿用 tokenizer EOS 与模型 EOS 的并集，让 `<|im_end|>` 正常停止；图像参数通过 processor_kwargs 传入。thinking 默认关闭，可用 `--enable-thinking` 开启，不显式设置 max-new-tokens 时会改用 8192。

官方依据：[COCO bbox 结果格式](https://cocodataset.org/#format-results)、[2017 detection 说明](https://cocodataset.org/#detection-2017)。
