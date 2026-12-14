# Qwen3.5 推理 API 与监控（面向昇腾 910B4 32GB 优化版）

服务采用项目原生昇腾推理后端（`ascend`），直接集成混合 INT4/INT8 权重加载、无零分片融合 LoRA、Triton GDN、视觉分块微批、全场景分桶 `AscendDecodeGraphs` 与动态显存预算调度。

## 1. 推理框架选型说明（vLLM-Ascend / MindIE vs 原生昇腾引擎）

当前交付模型包含两类通用推理框架难以直接兼容的结构特征：
- **自定义 5 组 `compressed-tensors` 混合精度**：Visual INT8 per-channel（143 层）、`embed_tokens` INT4 g64、LM INT4 g64（215 层）、`lm_head` INT4 g32、MTP INT4 g128（体积压缩 **70.03%**）；
- **全模块外挂 FP16 LoRA（`r=64`, 392 MB）**：同时覆盖 27 层 ViT、Vision Merger、24 层 GDN `linear_attn`、8 层 `self_attn` 与 32 层 MLP。

`vLLM-Ascend` 与 `MindIE-LLM` 主推华为 ModelSlim 导出格式（如 W8A8/W4A8），不支持直接加载 `embed_tokens`/`lm_head` INT4 打包权重及 Vision+GDN 动态 LoRA；若改用 W8A8 则压缩率仅约 50%（不满足 `>70%` 验收指标）。因此，**短期主交付继续深化当前原生昇腾引擎（零精度回退、保留已验收 70.03% 压缩率）**；若未来允许离线合并 LoRA 并基于 ModelSlim W4A8 重新量化回归验收，再单独评估切换至 `vLLM-Ascend`。

## 2. 安装与启动

先按[昇腾环境说明](../环境说明/部署环境与依赖库配置说明.md)准备 CANN 9.2.1 与虚拟环境。安装服务依赖：

```bash
source scripts/activate_ascend_cann9.sh
python -m pip install -r requirements-serve.txt
```

### 32GB（910B4）满血推荐启动（默认档位，目标峰值 ≤ 30 GiB）

默认即启用 `--memory-profile 32g`（单批图片上限 64、视频上限 16、离散 NPU Graph 分桶 `1,2,4,8,16,32,48,64`、Graph 缓存上限 `11.0 GiB`、Vision 分块微批 `16384` tokens、单批总 token 预算 `65536`、在途预处理感知聚合、启动 `bs=1` 预热、OOM 二分拆批自愈）：

```bash
bash scripts/serve_ascend.sh --backend ascend \
  --memory-profile 32g \
  --model /data/quant/model/base --adapter /data/quant/model/adapter \
  --device npu:0 --port 1201
```

在 64 GiB 910B2 上模拟 30 GiB 显存墙压测：

```bash
bash scripts/serve_ascend.sh --backend ascend \
  --memory-profile 32g --memory-limit-gb 30.0 \
  --device npu:0 --port 1201
```

若部署于 64 GiB 910B2 并希望进一步放宽批量上限，可传 `--memory-profile 64g`（图片上限 96、视频上限 32、Graph 缓存上限 `20 GiB`）。

## 3. 核心优化与显存护栏

| 优化模块 | 关键机制 | 效果 |
|---|---|---|
| **无零分片融合 LoRA** | `quant_deploy/optimization/ascend_linear.py` 消除 `block_diag` 50%–75% 零元素膨胀（MLP 走单次 `torch.bmm`，Attn/GDN 走紧凑分片乘） | 静态 HBM 由 7.19 GiB 降至 6.99 GiB，减少 Decode 带宽浪费 |
| **全场景分桶 NPU Graph** | 解除仅 `bs=1` 且仅图片限制；图片、视频、纯文本及任意并发均向上对齐离散桶走 `AscendDecodeGraphs` + FIA GQA | 单视频提速 **3.11×**，32 路并发 P50 提速 **3.28×** |
| **Vision 单次同步 + 分块削峰** | 27 层 ViT 共享 1 次 `cu_seqlens` D2H 同步；超长多图/多视频自动按 `8192` patches 分块编码 | 避免大并发多图/视频打爆 32GB 显存 |
| **跳帧视频解码 + 双缓冲流水线** | `quant_deploy/inference/video.py` 启用多线程 + 关键帧 Seek 跳帧采样；`apply_chat_template` 前移至并发 CPU 线程池与 NPU 重叠 | 86s 720p MP4 解码 `4.38s → 1.21s`（**3.6×**） |
| **批内早停提前释放** | 同一 batch 内短回答命中 EOS 立即异步返回，无需等最长请求结束 | 16 路混排中 2-token 短问答 `29.10s → 3.20s`（**9.1×**） |
| **32GB 预算封批 + OOM 自愈** | 按 `prompt_tokens + max_tokens` 动态封批；队列满返回 `429`；极端 OOM 自动清缓存并二分拆批重试 | 28.8 GiB 硬限墙下全套压测 **0 OOM**，峰值仅 **20.95 GiB** |

## 4. 30 GiB 硬限实测对比（910B2 锁定 30.0 GiB 显存墙）

使用 `scripts/benchmark_serve_32g.py --high-load --test-sse` 在相同测试图片（Data5 `test`）与 86.3s 720p 视频（`N1cdUjctpG8.mp4`）上实测对比（基线存 `outputs/serve_bench_32g_baseline.json`，30 GiB 满血版存 `outputs/serve_bench_30g_highload.json`）：

| 压测场景 | 优化前基线 | 优化后（30.0 GiB 硬限满血版） | 提升幅度 | 峰值 HBM / AICore（avg / peak） |
|---|---|---|---|---|
| 视频 CPU 解码（2,590 帧采 32 帧） | `4.383 s` | `1.438 s`（热态 `1.207 s`） | **3.05× ~ 3.63×** | CPU 侧 |
| 单图串行 × 5 | `5.560 s` / `32.19 tok/s` | `5.548 s` / `32.26 tok/s` | 保持最优 | `13.95 GiB` / `55.2% / 58%` |
| 单视频串行 × 3 | `42.730 s` / `10.06 tok/s` | **`13.968 s` / `29.71 tok/s`** | **耗时 −67.3%（3.06×）** | `13.95 GiB` / `51.0% / 62%` |
| 16 路并发图片 | `28.220 s` / P50 `28.21 s` / `90.33 tok/s` | **`17.915 s` / P50 `9.10 s` / `163.77 tok/s`** | **P50 −67.7%（3.10×），吞吐 +81.3%** | `15.59 GiB` / `47.2% / 64%` |
| 32 路并发图片 | `74.688 s` / P50 `74.68 s` / `74.66 tok/s` | **`32.943 s` / P50 `14.64 s` / `162.22 tok/s`** | **耗时 −55.9%，P50 −80.4%（5.10×），吞吐 +117.3%** | `19.75 GiB` / `49.1% / 68%` |
| 64 路并发图片（新增极限档） | 未测（单批 64 易超时） | **`54.565 s` / P50 `26.93 s` / `186.64 tok/s`** | **64/64 全部成功，0 OOM** | `27.88 GiB` / `48.8% / 73%` |
| 8 路并发视频 | `47.320 s` / `57.48 tok/s` | **`42.026 s` / `71.65 tok/s`** | **吞吐 +24.7%** | `21.17 GiB` / `41.2% / 65%` |
| 16 路并发视频（新增极限档） | 未测 | **`54.150 s` / `111.80 tok/s`** | **16/16 全部成功，0 OOM（相对基线 8 路吞吐近 2×）** | **`29.33 GiB`** / `38.0% / 76%` |
| 16 路长短混排（8 短图 + 4 长图 + 4 视频） | 总 `72.29 s`；短图 `29.10 s`；长图 `29.09 s`；视频 `72.29 s` | **总 `30.02 s`；短图 `2.12 s`；长图 `10.93 s`；视频 `28.60 s`** | **短图 −92.7%（13.7×），总耗时 −58.5%** | `20.66 GiB` / `48.3% / 64%` |

## 5. API 调用

### 文件路径与上传接口（保持向后兼容）

- `POST /infer`：接收 JSON `prompt` + `image_path` 或 `video_path`（可选 `max_tokens`），返回纯文本回答；支持 `.mp4/.mov/.mkv/.avi/.webm`。
- `POST /infer/upload`：multipart 上传 `file` + `prompt`（可选 `max_tokens`）；图片直接内存解码零落盘，视频支持上述主流容器。

### OpenAI 兼容接口（支持 SSE 流式与 `video_url`）

`POST /v1/chat/completions` 支持：
- 文本、`image_url`（base64 data URL）、`video_url`（base64 data URL 或受控 `--media-root` 内路径）；
- `stream: true` 标准 OpenAI SSE 流式输出（实测纯文本 TTFT `0.155 s`）。

```bash
curl -N http://127.0.0.1:1201/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.5-9b-quant",
    "messages": [{"role": "user", "content": "请简要说明工业安全巡检要点。"}],
    "max_tokens": 128,
    "stream": true
  }'
```

视频 OpenAI 调用示例：

```bash
curl -fsS http://127.0.0.1:1201/v1/chat/completions \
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

## 6. 监控与告警

### Prometheus 指标（`GET /metrics`）

除请求总数、耗时、进行中请求与 batch 分布外，新增：
- 延迟直方图：`inference_ttft_seconds_bucket`、`inference_e2e_seconds_bucket`（可直接计算 P50/P95/P99）；
- 引擎与保护指标：`inference_tokens_generated_total`、`inference_queue_depth`、`inference_decode_graph_captures_total`、`inference_decode_graph_replays_total`、`inference_oom_retries_total`；
- NPU 硬件指标（后台 5s 采样）：`npu_hbm_used_bytes`、`npu_hbm_total_bytes`、`npu_aicore_utilization_percent`、`npu_temperature_celsius`、`npu_power_watts`、`npu_torch_allocated_bytes`、`npu_torch_reserved_bytes`。

### 结构化运行监控与告警脚本

终端实时看板模式（适合运维值守，按 32GB 卡设 27 GiB 告警红线）：

```bash
bash scripts/monitor_inference.sh \
  --url http://127.0.0.1:1201 \
  --interval 10 \
  --pretty \
  --alert-hbm-mb 27648 \
  --alert-temp-c 80 \
  --archive-dir /data/quant/serve_data
```

单次巡检（适合 cron / 探活脚本，严重告警返回非零退出码）：

```bash
bash scripts/monitor_inference.sh --url http://127.0.0.1:1201 --once --pretty
```

## 7. 自动化测试与压测复现

```bash
source scripts/activate_ascend_cann9.sh
# 1. 无 NPU 单元测试（19 项，涵盖分桶、32GB 预算封批、OOM 拆批、429、SSE、监控解析与告警）
python -m unittest tests.test_inference_api tests.test_output_parsing -v

# 2. 32GB 硬限全场景压测
python scripts/benchmark_serve_32g.py \
  --url http://127.0.0.1:1201 \
  --output outputs/serve_bench_32g_optimized.json \
  --test-sse
```

## 8. 问答日志、监控与上传媒体按天归档

默认开启 `--archive-dir /data/quant/serve_data`（可用 `--no-archive` 关闭），自动按北京时间分天存储：
- `/data/quant/serve_data/YYYY-MM-DD/qa_log.jsonl`：每条请求的完整问答内容、耗时、吞吐与媒体归档路径；
- `/data/quant/serve_data/YYYY-MM-DD/batch_summary.jsonl`：每个 batch 的真实总吞吐汇总；
- `/data/quant/serve_data/YYYY-MM-DD/media/`：上传的图片/视频原件（含 `chat/completions` base64 媒体），按 `HHMMSS_<request_id>_<文件名>` 命名防覆盖；
- `/data/quant/serve_data/YYYY-MM-DD/monitor.jsonl`：`monitor_inference.sh` 未指定 `--log-file` 时自动按天写入的结构化监控与告警日志。
