# CosyVoice WSL/NixOS Runbook

这份 runbook 记录当前这台 `WSL + NixOS` 机器上，已经实际跑通的两条 CosyVoice3 推理链路：

- local: `AutoModel` 本地 Python 推理
- triton: `Triton + TensorRT-LLM` 服务化推理

重点不是介绍官方功能，而是固定当前仓库里的实际可用配置、调用方式，以及这次为跑通环境做过的关键修复。

## 1. Local

### 1.1 入口

- 脚本: `mulan_cosyvoice3_test.py`
- 模型调用: `cosyvoice.cli.cosyvoice.AutoModel`
- 默认参考音频: `asset/mulan_narration.wav`
- 默认参考文本: `asset/mulan_narration.txt`

### 1.2 环境前提

- 使用 `nix develop` 进入开发环境
- `flake.nix` 的 `shellHook` 会自动：
  - 追加 `/usr/lib/wsl/lib` 到 `LD_LIBRARY_PATH`
  - 创建并激活 `.venv`
  - 设置 Hugging Face / ModelScope 缓存目录
- 当前已验证可工作的组合：
  - `torch` 走 CUDA
  - `onnxruntime` 走 CPU
  - `fp16=False`

如果 `torch.cuda.is_available()` 为 `False`，优先检查 `flake.nix` 里 dev shell 是否把 `/usr/lib/wsl/lib` 带回来了。

### 1.3 调用方式

进入环境：

```bash
cd /home/limon/projects/cosy_test/CosyVoice
env XDG_CACHE_HOME=/tmp/nix-cache nix develop
```

`zero_shot`：

```bash
python mulan_cosyvoice3_test.py \
  --mode zero_shot \
  --text "木兰从军的故事跨越千年，直到今天依然能打动人心。" \
  --output-dir output \
  --output-prefix test
```

`instruct2`：

```bash
python mulan_cosyvoice3_test.py \
  --mode instruct2 \
  --text "我无法喜欢上入学典礼，会这么想的一年级学生应该也不少吧。" \
  --instruct-style "用缓和，适当顿挫的方式说话" \
  --output-dir output \
  --output-prefix test
```

`both`：

```bash
python mulan_cosyvoice3_test.py \
  --mode both \
  --text "你的测试文本" \
  --instruct-style "用缓和，适当顿挫的方式说话" \
  --output-dir output \
  --output-prefix test
```

### 1.4 当前行为说明

- `zero_shot` 会把参考文本拼成：
  - `You are a helpful assistant.<|endofprompt|>{prompt_text}`
- `instruct2` 会把风格提示词拼成：
  - `You are a helpful assistant. {style} <|endofprompt|>`
- 脚本会在本地缺模型时自动下载：
  - `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`
- 本地链路本身会做句级拆分，所以长文本通常会被拆成多段输出

### 1.5 当前性能结论

这台机器上，本地链路最稳的选择是：

- CUDA PyTorch
- CPU onnxruntime
- `fp16=False`

已测到的量级：

- 短文本 `RTF` 约 `1.1 ~ 1.3`
- 长文本 `RTF` 约 `1.16`

## 2. Triton

### 2.1 入口

- 启动脚本: `runtime/triton_trtllm/run_cosyvoice3.sh`
- 客户端: `runtime/triton_trtllm/client_grpc.py`
- 模板仓库: `runtime/triton_trtllm/model_repo_cosyvoice3`
- 实际运行时仓库:
  - `runtime/triton_trtllm/model_repo_cosyvoice3_copy`

### 2.2 环境前提

- Docker 可用
- WSL GPU 透传可用
- 建议 WSL 内存至少 `16GB`
- 容器内要带：
  - `HF_ENDPOINT=https://hf-mirror.com`
  - `/usr/lib/wsl/lib`
  - `PYTHONPATH=/workspace/CosyVoice:/workspace/CosyVoice/third_party/Matcha-TTS`

当前验证过的端口：

- HTTP: `18000`
- gRPC: `18001`
- Metrics: `18002`

### 2.3 启动方式

下面这条命令会进入 stage `2-3`：

- 生成 Triton model repo
- 启动 `trtllm-serve`
- 启动 `tritonserver`

```bash
sudo docker run -d --name cosyvoice-trtllm \
  --device nvidia.com/gpu=all \
  --security-opt=label=disable \
  --net host \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e PYTHONPATH=/workspace/CosyVoice:/workspace/CosyVoice/third_party/Matcha-TTS \
  -e LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/tensorrt/targets/x86_64-linux-gnu/lib \
  -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro \
  -v /home/limon/projects/cosy_test/CosyVoice:/workspace/CosyVoice \
  --shm-size=2g \
  soar97/triton-cosyvoice:25.06 \
  bash -lc 'cd /workspace/CosyVoice/runtime/triton_trtllm && bash run_cosyvoice3.sh 2 3'
```

就绪检查：

```bash
curl -fsS http://127.0.0.1:18000/v2/health/ready
```

### 2.4 调用方式

流式推理：

```bash
sudo docker exec cosyvoice-trtllm bash -lc '
cd /workspace/CosyVoice &&
python3 runtime/triton_trtllm/client_grpc.py \
  --server-addr 127.0.0.1 \
  --server-port 18001 \
  --mode streaming \
  --model-name cosyvoice3 \
  --manifest-path /workspace/CosyVoice/benchmarks/long_manifest.txt \
  --huggingface-dataset "" \
  --num-tasks 1 \
  --log-dir /workspace/CosyVoice/output/bench_triton_long_fix
'
```

如果要切成非流式，可以在启动服务前覆盖环境变量：

```bash
DECOUPLED_MODE=False CLIENT_MODE=offline
```

但当前机器上，`offline` 没有改善长文本尾部质量，且明显更慢，所以默认仍保留 `streaming`。

### 2.5 当前默认配置

`run_cosyvoice3.sh` 里当前默认值：

- `BLS_INSTANCE_NUM=2`
- `LLM_MAX_TOKENS=1200`
- `DECOUPLED_MODE=True`
- `CLIENT_MODE=streaming`

这些值是为了适配当前 `RTX 4070 SUPER 12GB + WSL` 的资源条件，不是通用最优值。

### 2.6 当前性能结论

当前机器上，Triton 路线的结论是：

- 短文本比 local 快一点
- 长文本比 local 明显更快
- 2 路并发时优势不明显，基本打平

已测到的量级：

- 长文本单条:
  - streaming 修复后 `RTF ≈ 0.40`
  - offline `RTF ≈ 0.85`
- 3 条文本顺序:
  - `RTF ≈ 0.42`
- 2 路并发:
  - `RTF ≈ 1.05`

## 3. 主要修复

### 3.1 Local dev shell 看不到 CUDA

现象：

- 装了 CUDA 版 PyTorch
- 但 `torch.cuda.is_available()` 仍然是 `False`

根因：

- `nix develop` 里的 `LD_LIBRARY_PATH` 覆盖掉了 WSL 的 CUDA 库路径

修复：

- 在 `flake.nix` 的 `shellHook` 里把 `/usr/lib/wsl/lib` 补回去

结果：

- 本地 `AutoModel` 路线可以直接吃 GPU

### 3.2 Triton Python backend 在 WSL 上触发 CUDA IPC 问题

现象：

- 服务能启动
- 但真实请求阶段会在 Python backend 之间的张量传递上失败

根因：

- WSL 下 Triton Python backend 的 CUDA IPC / shared memory 路径不稳定

修复：

- backend 之间的 BLS 张量交换统一改走 CPU
- 只保留各子模型内部计算走 CUDA

涉及模块：

- `audio_tokenizer`
- `speaker_embedding`
- `vocoder`
- `cosyvoice3`
- `token2wav`

结果：

- Triton 在 WSL 上可以稳定完成真实推理，不只是 `READY`

### 3.3 fresh container 缺 Python 依赖

现象：

- 新容器一启动就缺 `x_transformers` 等依赖

修复：

- `run_cosyvoice3.sh` 增加 `ensure_python_runtime_deps()`
- 启动时只补缺失依赖，不再整包重装

### 3.4 `audio_tokenizer` 原始实现不兼容

现象：

- 原模板里的 `s3tokenizer.load_model()` 路线在当前环境下不稳定

修复：

- 改成走仓库已有的 ONNX 提取逻辑

结果：

- `audio_tokenizer` 可以稳定 `READY`

### 3.5 Triton 长文本被截断到 30 秒

现象：

- 长文本输出正好 `30.0s`
- 末尾缺句
- 结尾容易出现异常尾音

根因：

- `cosyvoice3` BLS 里 LLM 请求硬编码了 `max_tokens=750`
- CosyVoice3 token frame rate 是 `25`
- 所以理论上限就是 `750 / 25 = 30s`

修复：

- 把硬编码改成可配置的 `llm_max_tokens`
- 当前默认提到 `1200`

结果：

- 长文本不再固定截断到 `30.0s`

### 3.6 Triton 小并发没有拉开

现象：

- `2` 路并发时 Triton 没有明显领先 local

观察：

- 主要瓶颈在 `vocoder`
- 其次是 `token2wav`

修复和缓解：

- 把 `BLS_INSTANCE_NUM` 默认从 `10` 收到 `2`
- 避免上游一次性把单实例下游冲垮

## 4. 当前已知限制

- Triton 长文本在整段流式生成时，尾部仍可能劣化
- 把 Triton 切到 `offline` 没有改善这个问题，只会明显变慢
- local 长文本之所以更稳，一个重要原因是它本来就会分段
- 如果后续继续追长文本质量，最值得做的是：
  - 先按句分段
  - 再逐段走 Triton streaming
  - 最后拼接音频

## 5. 相关提交

- `5203e9e` `fix: expose WSL CUDA libs in dev shell`
- `b8a21ad` `fix: make cosyvoice3 triton backend work on wsl`
- `cd11d25` `bench: add cosyvoice3 local and triton comparison harness`
- `8a2fbe4` `fix: tune cosyvoice3 triton long-text handling`
