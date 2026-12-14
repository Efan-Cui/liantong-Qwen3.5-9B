# Qwen3.5 模型推理 API 接口及调用文档

模型路径、环境变量、并发和生成参数的完整对照表见[模型部署配置与推理参数配置说明](../配置文件/模型部署配置与推理参数配置说明.md)。

本文说明如何在昇腾服务器部署项目推理 API，以及如何通过 HTTP 上传本地图片/视频或引用服务器上的媒体文件进行推理。

## 1. 服务信息

| 项目 | 当前配置 |
|---|---|
| 推理后端 | 项目原生 Transformers + PyTorch + torch-npu + CANN |
| 模型 | Qwen3.5-9B 混合 INT4/INT8 量化模型 + 配套 LoRA |
| 容器监听地址 | `0.0.0.0:1201` |
| 外部访问地址 | `http://223.111.149.133:40012` |
| 文本输出 | UTF-8 纯文本模型回答 |
| 默认显存档位 | `32g`（面向 910B4 32 GiB，按 30 GiB 上限充分优化） |
| 上传接口 | `POST /infer/upload` |
| 服务器路径接口 | `POST /infer` |
| OpenAI 兼容接口 | `POST /v1/chat/completions`（支持 `stream: true` SSE 与 `video_url`） |

服务运行在昇腾 NPU 上。当前部署使用容器端口 `1201`，平台将其映射到外部 TCP 端口 `40012`。如果平台重新分配了映射端口或 IP，请相应替换调用地址。

## 2. 部署

### 2.1 环境要求

- 昇腾 910B，已安装匹配的驱动、固件及 CANN 9.2.1 Toolkit、910B 算子包和 NNAL。
- 项目虚拟环境 `qwen-infer`。
- 量化模型目录 `/data/quant/model/base`。
- LoRA 目录 `/data/quant/model/adapter`。
- 视频解码依赖 PyAV，已列入 `requirements-serve.txt`。

环境迁移和 CANN 安装细节见[昇腾评测环境说明](../环境说明/部署环境与依赖库配置说明.md)。

### 2.2 安装 API 依赖

```bash
cd /data/quant/qwen_lora_layers_project_quant
source scripts/activate_ascend_cann9.sh
python -m pip install -r requirements-serve.txt
```

### 2.3 启动服务

平台已映射 `container:1201 -> external:40012` 时，服务必须监听容器内的 `1201` 端口：

```bash
cd /data/quant/qwen_lora_layers_project_quant
bash scripts/serve_ascend.sh \
  --backend ascend \
  --memory-profile 32g \
  --model /data/quant/model/base \
  --adapter /data/quant/model/adapter \
  --device npu:0 \
  --port 1201
```

启动后服务会自动加载量化权重与 LoRA 并执行约 2 秒的 `bs=1` NPU Graph 预热，完成后日志显示 Uvicorn 监听 `0.0.0.0:1201`。如需在 64 GiB 910B2 上模拟 30 GiB 显存墙压测，可额外添加 `--memory-limit-gb 30.0`；若在 64 GiB 卡上需要更大并发，可改为 `--memory-profile 64g`。保持启动进程运行，停止该进程会使 API 不可用。若要更换服务地址，需同时调整平台端口映射和 `--port`。

## 3. 接口一：从调用方上传图片或视频

调用方通过 multipart 上传本地文件，不需要先把文件复制到服务器。默认开启按天归档（`--archive-dir /data/quant/serve_data`）：上传的图片/视频原件与问答日志会自动按北京时间分天归档保存（可加 `--no-archive` 关闭）。

### 请求

```text
POST http://223.111.149.133:40012/infer/upload
Content-Type: multipart/form-data
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---:|---|
| `file` | 文件 | 是 | 一张 JPG/JPEG、PNG、WEBP 图片，或一个 MP4/MOV/MKV/AVI/WEBM 视频 |
| `prompt` | 字符串 | 是 | 发给模型的问题或任务说明 |
| `max_tokens` | 整数 | 否 | 单次最大生成 token 数（默认 512，不能超过服务上限） |

图片最大 18 MiB，视频最大 256 MiB。单次请求上传一个媒体文件。视频（MP4/MOV/MKV/AVI/WEBM）采用关键帧跳帧快速解码，按时间顺序抽取最多 32 帧供模型理解。

### Linux：上传本地图片或视频

在 Linux Bash 中执行。`@./photo.jpg` 或 `@./video.mp4` 指向运行命令这台电脑上的文件：

```bash
curl -fsS http://223.111.149.133:40012/infer/upload \
  -F 'file=@./photo.jpg' \
  -F 'prompt=请描述图片中的主要物体和场景。'

curl -fsS http://223.111.149.133:40012/infer/upload \
  -F 'file=@./video.mp4' \
  -F 'prompt=Describe what is happening in this video in detail.'
```

### Windows PowerShell：上传本地图片或视频

在 PowerShell 中使用 `curl.exe`，并把本机路径放在 `file=@` 后。下面使用单行命令，避免把 Bash 的 `\` 换行符复制到 PowerShell。

API 返回 UTF-8 文本。若 PowerShell 终端显示中文乱码，先切换终端编码：

```powershell
chcp 65001 > $null
$utf8 = [System.Text.UTF8Encoding]::new()
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$OutputEncoding = $utf8
```

```powershell
curl.exe -fsS "http://223.111.149.133:40012/infer/upload" -F "file=@C:/Users/你的用户名/Desktop/photo.jpg" -F "prompt=请描述图片中的主要物体和场景。"

curl.exe -fsS "http://223.111.149.133:40012/infer/upload" -F "file=@C:/Users/你的用户名/Desktop/video.mp4" -F "prompt=Describe what is happening in this video in detail."
```

也可以用 PowerShell 反引号续行。反引号必须是该行最后一个字符：

```powershell
curl.exe -fsS "http://223.111.149.133:40012/infer/upload" `
  -F "file=@C:/Users/你的用户名/Desktop/photo.jpg" `
  -F "prompt=请描述图片中的主要物体和场景。"
```

### Python 调用

```python
import requests

api_url = "http://223.111.149.133:40012/infer/upload"
with open("./video.mp4", "rb") as video:
    response = requests.post(
        api_url,
        files={"file": ("video.mp4", video, "video/mp4")},
        data={"prompt": "Describe what is happening in this video in detail."},
        timeout=300,
    )
response.raise_for_status()
print(response.text)
```

### Linux：并发上传多个本地图片/视频

每个 `curl` 命令末尾加 `&` 即可并行上传，最后用 `wait` 等待全部请求完成。将文件名和 prompt 改成实际内容，可继续添加上传命令。

```bash
curl -fsS http://223.111.149.133:40012/infer/upload \
  -F 'file=@./video1.mp4' \
  -F 'prompt=Describe what is happening in this video in detail.' &

curl -fsS http://223.111.149.133:40012/infer/upload \
  -F 'file=@./photo.jpg' \
  -F 'prompt=请描述图片中的主要物体和场景。' &

curl -fsS http://223.111.149.133:40012/infer/upload \
  -F 'file=@./video2.mp4' \
  -F 'prompt=Summarize the main events in this video.' &

wait
```

### Windows PowerShell 7：并发上传多个本地图片/视频

PowerShell 7 支持 `ForEach-Object -Parallel`。每个文件作为独立 API 请求并发上传。并行任务中用 `curl.exe -o` 保存原始响应，再由 PowerShell 按 UTF-8 读取，避免中文回答乱码。将示例路径和 prompt 换成自己的内容：

```powershell
@(
  @{ Path = "C:/Users/你的用户名/Desktop/photo1.jpg"; Prompt = "请描述图片中的主要物体和场景。" }
  @{ Path = "C:/Users/你的用户名/Desktop/photo2.png"; Prompt = "请描述图片中的主要物体和场景。" }
  @{ Path = "C:/Users/你的用户名/Desktop/video1.mp4"; Prompt = "Describe what is happening in this video." }
) | ForEach-Object -Parallel {
  $answerFile = "$($_.Path).answer.txt"
  curl.exe -fsS "http://223.111.149.133:40012/infer/upload" `
    -F "file=@$($_.Path)" `
    -F "prompt=$($_.Prompt)" `
    -o $answerFile
  Get-Content -Raw -Encoding UTF8 $answerFile
}
```

此语法适用于 PowerShell 7，不适用于 Windows PowerShell 5.1。

并发请求的回答按完成时间返回，不保证与输入文件顺序一致。PowerShell 示例将每个回答保存为对应图片或视频旁边的 `.answer.txt` 文件，可按文件名核对。Linux Bash 的并发命令也可能交错显示回答，建议将每个 `curl` 输出分别重定向到对应文件，例如在命令末尾添加 `> ./answers/photo.answer.txt`。

每个文件对应一个上传请求。服务默认采用 32 GiB（910B4）安全显存档位（`--memory-profile 32g`），图片单批上限为 64、视频单批上限为 16，并叠加动态总 token 预算（65,536）与 Vision 分块微批保护；同一 batch 内先完成的短请求会自动提前返回。超过上限的请求会排队处理，队列满时返回 `429`。

模型回答基于上传媒体本身。如果上传的是聊天界面、代码窗口或网页截图，模型可能会描述截图里可见的文字，也可能误读界面文字。需要聚焦特定内容时，在 prompt 中明确范围，例如“只描述图片里的角色和背景，不要转述界面文字或聊天内容”。

### 响应

成功时 HTTP 状态为 `200`，响应正文是模型回答的 UTF-8 纯文本，不包含包装 JSON：

```text
The video shows a series of views inside a historical tomb...
```

## 4. 接口二：使用服务器已有的媒体文件

如果文件已经位于推理服务器，可发送文件路径，不必上传。请求的路径由**服务器**解析，与调用方电脑上的文件路径无关。

### 请求参数

```text
POST http://223.111.149.133:40012/infer
Content-Type: application/json
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---:|---|
| `prompt` | 字符串 | 是 | 发给模型的问题或任务说明 |
| `image_path` | 字符串 | 二选一 | 服务器上的图片路径 |
| `video_path` | 字符串 | 二选一 | 服务器上的视频路径（MP4/MOV/MKV/AVI/WEBM） |
| `max_tokens` | 整数 | 否 | 单次最大生成 token 数（默认 512，不能超过服务上限） |

只填写 `image_path` 或 `video_path` 中的一个。默认允许访问的媒体根目录为 `/data/quant/data`，因此媒体文件必须位于该目录内。

### 示例

```bash
curl -fsS http://223.111.149.133:40012/infer \
  -H 'Content-Type: application/json' \
  -d '{
    "video_path": "/data/quant/data/video/N1cdUjctpG8.mp4",
    "prompt": "Describe what is happening in this video in detail."
  }'
```

## 5. 接口三：OpenAI 兼容接口（支持 SSE 流式与 `video_url`）

`POST /v1/chat/completions` 支持标准 OpenAI Chat Completions 协议：
- 支持纯文本、base64 `image_url`、`video_url`（支持 `data:video/mp4;base64,...` 或服务器 `--media-root` 内的本地路径）；
- 支持 `stream: true` 标准 SSE 流式输出（实测纯文本 TTFT 约 `0.155 s`）。

### 流式输出示例（SSE）

```bash
curl -N http://223.111.149.133:40012/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.5-9b-quant",
    "messages": [{"role": "user", "content": "请用两句话简要说明工业安全巡检的重点。"}],
    "max_tokens": 128,
    "stream": true
  }'
```

### 视频理解示例（`video_url`）

```bash
curl -fsS http://223.111.149.133:40012/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.5-9b-quant",
    "messages": [{"role": "user", "content": [
      {"type": "video_url", "video_url": {"url": "/data/quant/data/video/N1cdUjctpG8.mp4"}},
      {"type": "text", "text": "Summarize this video in one sentence."}
    ]}],
    "max_tokens": 64
  }'
```

## 6. 错误响应

`/infer` 和 `/infer/upload` 成功响应只包含纯文本回答；请求失败时返回 HTTP 错误码和 JSON `detail` 信息，例如：

```json
{"detail":"Upload a JPG, PNG, WEBP, or MP4/MOV/MKV/AVI/WEBM file"}
```

常见状态码：

| HTTP 状态 | 含义 |
|---:|---|
| `400` | 参数不完整、媒体格式不支持、文件无法解码或服务器路径无效 |
| `413` | 上传文件超过大小限制 |
| `429` | 排队请求已达上限，请按 `Retry-After` 稍后重试 |
| `500` | 服务器无法暂存上传文件 |
| `503` | 推理后端暂时不可用 |
| `504` | 单次请求超过服务端超时上限 |

## 7. 并发和监控

面向 32 GiB 昇腾 910B4（按 30 GiB 上限充分榨干显存与算力），服务默认启用 `--memory-profile 32g`（全场景分桶 NPU Graph `1..64`、无零分片 LoRA、Vision 分块微批、关键帧跳帧视频解码、在途预处理感知聚合、批内早停与 OOM 自动拆批）。在 910B2 上通过 `--memory-limit-gb 30.0` 硬锁 30.0 GiB 显存墙实测结果如下：

| 负载 | 配置上限 | 实测峰值 HBM | 实测耗时 / 吞吐与结果 |
|---|---|---:|---|
| 单视频串行（86.3s 720p） | 1 | `13.95 GiB` | 平均 `13.97 s` / `29.71 tok/s`（较优化前提速 **3.06×**） |
| 16 路并发图片 | 图片单批 64 | `15.59 GiB` | 全部成功，P50 `9.10 s` / 总吞吐 `163.77 tok/s`（P50 提速 **3.10×**） |
| 32 路并发图片 | 图片单批 64 | `19.75 GiB` | 全部成功，P50 `14.64 s` / 总吞吐 `162.22 tok/s`（P50 提速 **5.10×**，吞吐 **+117.3%**） |
| 64 路并发图片 | 图片单批 64 | `27.88 GiB` | 64/64 全部成功，P50 `26.93 s` / 总吞吐 **`186.64 tok/s`**（AICore 峰值 `73%`） |
| 16 路并发视频 | 视频单批 16 | **`29.33 GiB`** | 16/16 全部成功，总耗时 `54.15 s` / 总吞吐 **`111.80 tok/s`**（AICore 峰值 `76%`） |
| 16 路长短图文混排 | 8 短图 + 4 长图 + 4 视频 | `20.66 GiB` | 全部成功，短图提前返回仅 **`2.12 s`**（提速 **13.7×**），总耗时 `30.02 s` |

图片和视频请求会分开组成 batch。超过单批上限的请求会等待后续 batch。上述并发数是项目测试素材和当前模型参数下的实测值。

服务进程的终端按事件输出北京时间，日志分为**单条请求日志**（每条请求返回时立即打印）和**整批汇总日志**（`event: "batch_summary"`，每批在 NPU 推理结束时打印）；请求出错时输出 HTTP 状态码与错误信息。`/health` 和 `/metrics` 查询不写服务访问日志。

### 7.1 单条请求日志参数说明

单条成功请求示例：

```json
{"endpoint": "/infer/upload", "status": 200, "filename": "2.png", "prompt": "请描述图片中的主要物体和场景。", "total_seconds": 9.32, "ttft_seconds": 0.74, "output_tokens": 249, "avg_tps": 29.0, "concurrent": 4, "batch_size": 2}
```

| 参数名 | 说明 |
|---|---|
| `endpoint` | 调用的接口路径（`/infer/upload`、`/infer` 或 `/v1/chat/completions`） |
| `status` | HTTP 响应状态码（`200` 表示成功） |
| `filename` / `media_path` | 上传的文件名（`/infer/upload`）或服务器媒体文件路径（`/infer`） |
| `prompt` | 本次传入的提示词 |
| `total_seconds` | **端到端总耗时（秒）**：从收到 HTTP 请求（含排队、解码与推理）到返回结果的总时间 |
| `ttft_seconds` | **首 token 延迟（秒）**：从收到请求到模型生成第 1 个 token 的时间（含排队、解码与 Prefill） |
| `output_tokens` | 本请求生成的 token 数量（受 `max_tokens` 上限约束，默认最高 512） |
| `avg_tps` | **单请求生成速度（tokens/秒）**：`output_tokens ÷ (总耗时 − 首 token 耗时)`，反映单个请求的流畅度 |
| `concurrent` | 请求进入服务时系统内正在处理或排队的总并发请求数 |
| `batch_size` | 本次 NPU 合并在一起并行推理的请求数量 |

### 7.2 整批汇总日志参数说明（`batch_summary`）

每个 batch 在 NPU 执行完毕后自动输出一行整批真实吞吐汇总，示例：

```json
{"event": "batch_summary", "media_type": "image_or_text", "batch_size": 2, "batch_output_tokens": 761, "batch_seconds": 17.57, "batch_tps": 43.3, "batch_qps": 0.11}
```

| 参数名 | 说明 |
|---|---|
| `event` | 固定为 `batch_summary`，用于区分单条请求日志 |
| `media_type` | 该批次的媒体类型：`image_or_text`（图片/纯文本）或 `video`（视频） |
| `batch_size` | 本批 NPU 同时并行处理的请求总数 |
| `batch_output_tokens` | **整批总输出 token 数**：批内所有请求的 `output_tokens` 之和 |
| `batch_seconds` | **整批 NPU 推理总耗时（秒）**：从本批进入 NPU 开始推理到整批结束的秒数 |
| `batch_tps` | **整批真实 Token 吞吐量（tokens/秒）**：`batch_output_tokens ÷ batch_seconds` |
| `batch_qps` | **整批真实请求吞吐量（请求/秒）**：`batch_size ÷ batch_seconds` |

> 使用建议：评估**单个用户响应速度**看单条日志的 `total_seconds`、`ttft_seconds` 和 `avg_tps`；评估**NPU 并发总吞吐**直接看 `batch_summary` 的 `batch_tps` 和 `batch_qps`。

`/metrics` 提供请求数、TTFT/E2E 延迟直方图（P50/P95）、生成 token 总数、排队/处理中请求数、batch 分布、NPU Graph 统计、OOM 自愈次数及后台采样的 NPU HBM/AICore/温度/功耗指标。可配合 `bash scripts/monitor_inference.sh --url http://127.0.0.1:1201 --pretty --alert-hbm-mb 27648` 进行结构化实时监控与阈值告警。

### 7.3 服务端路径总览（模型、归档与监控）

| 类别 | 默认路径 / 接口 | 说明 |
|---|---|---|
| **量化基座模型路径** | `/data/quant/model/base` | Qwen3.5-9B 混合 INT4/INT8（`compressed-tensors`）量化基座权重，可通过 `--model` 修改 |
| **LoRA 适配器路径** | `/data/quant/model/adapter` | 配套 FP16 LoRA 权重（`checkpoint-18396`），可通过 `--adapter` 修改 |
| **服务器媒体根目录** | `/data/quant/data` | `POST /infer` 允许读取的服务器本地媒体目录，可通过 `--media-root` 修改 |
| **按天归档根目录** | `/data/quant/serve_data` | 服务与监控脚本默认按北京时间（`YYYY-MM-DD`）自动归档，可通过 `--archive-dir` 修改或 `--no-archive` 关闭 |
| **问答日志路径** | `/data/quant/serve_data/YYYY-MM-DD/qa_log.jsonl` | 逐条记录时间、`request_id`、提示词、完整回答、耗时、单条 `avg_tps` 及归档媒体路径 |
| **整批吞吐日志路径** | `/data/quant/serve_data/YYYY-MM-DD/batch_summary.jsonl` | 逐批记录 `batch_size`、`batch_output_tokens`、`batch_tps`、`batch_qps` |
| **上传媒体归档目录** | `/data/quant/serve_data/YYYY-MM-DD/media/` | 保存通过 `/infer/upload`（及 `/v1/chat/completions` base64）上传的原始图片/视频 |
| **监控落盘日志路径** | `/data/quant/serve_data/YYYY-MM-DD/monitor.jsonl` | 运行 `scripts/monitor_inference.sh` 且未指定 `--log-file` 时自动按天写入的结构化监控与告警日志（指定 `--log-file` 则写入自定义路径） |
| **实时监控拉取接口** | `GET http://127.0.0.1:1201/metrics`（外部 `40012/metrics`） | 进程内存中实时暴露的 Prometheus 指标（含 QPS/延迟直方图/NPU HBM/AICore/温度/功耗） |
| **30 GiB 压测结果目录** | `/data/quant/qwen_lora_layers_project_quant/outputs/` | 存放 `serve_bench_32g_baseline.json`、`serve_bench_30g_highload.json` 等压测报告 |

#### 归档目录结构示意

```text
/data/quant/serve_data/
└── YYYY-MM-DD/                       # 按北京时间自动分天创建（例如 2026-12-11）
    ├── qa_log.jsonl                  # 每次问答完整记录（含 prompt、完整 answer、耗时、avg_tps、archived_media）
    ├── batch_summary.jsonl           # 每批 NPU 真实总吞吐汇总（batch_tps、batch_qps）
    ├── monitor.jsonl                 # monitor_inference.sh 按天写入的结构化监控与告警记录
    └── media/                        # 上传的图片与视频原件
        ├── 120630_a1b2c3d4_2.png     # 命名规则：HHMMSS_<request_id>_<原文件名>，防重名覆盖
        └── 120630_e5f6g7h8_1.mp4
```

运行监控脚本（终端实时展示 + 自动按天写入 `/data/quant/serve_data/YYYY-MM-DD/monitor.jsonl`）：

```bash
bash scripts/monitor_inference.sh   --url http://127.0.0.1:1201   --interval 15   --pretty   --alert-hbm-mb 27648
```
