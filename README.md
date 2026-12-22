# Colab Qwen4-35B-A3B-FP8 一键部署与保活管理工具

面向 **Google Colab G4（RTX PRO 6000 Blackwell 96GB / 176GB RAM）**、**A100 80GB** 与 **H100 80GB** 高显存算力定制的 `Qwen/Qwen4-35B-A3B-FP8` 一键部署、Google Drive 持久化恢复与算力保活止损工具链。

## 核心特性

- **满血长上下文与加速栈**：原生 **1M 上下文（1,048,576）**、自适应 **FP8 KV Cache**（G4 可选 `nvfp4`）、**QSA 稀疏注意力 Indexer**、原生 **MTP=3 推测解码**、Prefix Caching，以及 `qwen4` 原生 Tool Call 与 Reasoning 解析。
- **按 GPU 架构自动调优与显存硬保护**：远端启动时自动探测显存与 Compute Capability（SM），`< 70,000 MiB` 直接拦截防静默 OOM：

  | GPU 规格 | 显存 / 内存 | 架构 (SM) | KV Cache (`auto`) | QSA Indexer (`auto`) | `GPU_MEM_UTIL` (`auto`) | JIT 缓存归档 |
  | --- | --- | --- | --- | --- | --- | --- |
  | `G4:std` | 96GB / 176GB | Blackwell (`sm120`) | `fp8`（可选 `nvfp4`） | `fp8` | `0.92` | `jit-cache-sm120.tar.zst` |
  | `H100:std` | 80GB | Hopper (`sm90`) | `fp8` | `fp8` | `0.90` | `jit-cache-sm90.tar.zst` |
  | `A100:hm` | 80GB / 167GB | Ampere (`sm80`) | `fp8` | `auto` (bf16) | `0.90` | `jit-cache-sm80.tar.zst` |

- **OpenAI + Anthropic 双协议原生支持**：同时暴露 OpenAI `/v1` 与 Anthropic `/v1/messages`，可直接对接 Claude Code、Cursor、Continue 及任意 OpenAI SDK 客户端。
- **双引擎高稳定 GPU 申请**：支持 **Colab Public API `v1beta`（200s 异步 LRO）** 与 **加固隧道 API**，内置预检、复用、孤儿对账与防风控熔断，并支持浏览器连卡后一键 `takeover`。
- **零本地磁盘占用**：`vLLM` 虚拟环境、按 SM 架构隔离的 JIT 缓存以及无软链接实体权重全部持久化在云端（默认 Google Drive），二次冷启动 8 并发拷贝回本地 NVMe SSD，零重装、零重下。
- **四重保活与预算止损**：后台 Watchdog 提供 Kernel 心跳保活、严格三态检测、空闲自动停表与每日最长开机硬上限，防止过夜误烧 Compute Units。

## 仓库结构

```text
.
├── colabctl.sh          # 本地总控 CLI（申请/接管、Drive 挂载、SSH 复用隧道、保活守护、止损回收）
├── colab_alloc.py       # 高稳定 GPU 分配、三态对账与释放引擎（Public API v1beta + 加固隧道双引擎）
├── remote/
│   ├── bootstrap.sh     # 远端初始化（GPU/SM 探测、venv/JIT/权重恢复、vLLM 拉起、Cloudflare 隧道、自动快照）
│   └── snapshot.sh      # 远端快照脚本（flock 互斥锁保护，回写 venv、SM 专属 JIT 缓存与模型权重）
├── bench.py             # 本地流式吞吐与 TTFT 基准测速脚本（代码 + 中文双场景）
└── config.env.example   # 配置模板（复制为 config.env 后使用，config.env 已在 .gitignore 中排除）
```

## 前置准备

0. **平台要求**：本地控制机需 **macOS / Linux + `bash` + `uv`**（`google-colab-cli` 经 `uv tool install` 安装；脚本依赖 `COLAB_PY` 指向 uv 工具目录中的 Python）。原生 Windows 不受支持（可在 WSL2 内使用）；远端均为 Colab Linux 环境，不受本地平台影响。
1. **Colab 算力前提**：Google 账号具备可用 Compute Units 余额（足以运行 G4 / A100-80GB / H100），且已在浏览器打开过一次 [Google Colab](https://colab.research.google.com/) 同意服务条款（ToS）。
2. **安装并登录 `google-colab-cli`**：
   ```bash
   uv tool install google-colab-cli
   colab whoami
   ```
3. **准备 SSH 密钥（必须为 `ed25519` 或 `ecdsa`）**：Colab SSH 不接受 `ssh-rsa` 密钥，默认读取 `~/.ssh/id_ed25519`：
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519
   ```
4. **初始化本地配置并体检**：
   ```bash
   cp config.env.example config.env
   ./colabctl.sh check
   ```

## 高稳定 GPU 申请（Public API `v1beta` 与加固隧道双引擎）

`./colabctl.sh up` 通过独立引擎 `colab_alloc.py` 完成 GPU 申请，彻底解决旧版 `colab new` 在高阶卡冷启动时频繁撞上 ~30s `HTTP 503` 网关超时和盲目重试触发风控的问题。

### 方式一：启用 Colab Public API `v1beta`（强烈推荐，避开 ~30s 503）

Colab Public API（`colaboratory.googleapis.com`）采用异步长操作（LRO：`POST /v1beta/runtimes` + `GET /v1/operations/{id}:wait` 轮询等待，服务端截止时间约 200s），可避开旧隧道接口 `/tun/m/assign` 的 ~30s GFE 同步超时。只需绑定任意一个**免费 GCP 项目（无需绑定结算账号/信用卡）**。

#### 网页端 2 步启用

1. 打开 [Google Cloud Console](https://console.cloud.google.com/)，选择已有项目或新建一个免费项目，记录其 **Project ID**（`<YOUR_PROJECT_ID>`，无需开启 Billing）。
2. 打开 [Colaboratory API 控制台页面](https://console.cloud.google.com/apis/library/colaboratory.googleapis.com)，确认顶部选中了该项目，点击 **Enable（启用）**。

#### 或使用 `gcloud` 命令行启用

```bash
# 如尚无免费 GCP 项目，先创建一个（无需绑卡）
gcloud projects create <YOUR_PROJECT_ID>

# 为该项目启用 Colab Public API（仅需执行一次）
gcloud services enable colaboratory.googleapis.com --project=<YOUR_PROJECT_ID>
```

#### 写入配置生效

在本地 `config.env` 中填写该项目 ID：

```bash
COLAB_QUOTA_PROJECT="<YOUR_PROJECT_ID>"
```

配置完成后：
- `./colabctl.sh up` 会自动先通过 `GET /v1beta/runtimespecs` 核对账号的规格资格，再走 LRO 异步申请；
- `./colabctl.sh down` 会优先调用 `DELETE /v1beta/runtimes/...` 释放实例；
- 若所填项目尚未启用 API（返回 `HTTP 403 SERVICE_DISABLED`），脚本会打印准确的启用命令并自动无损回落到加固隧道引擎。

### 方式二：加固隧道引擎（不配置 `COLAB_QUOTA_PROJECT` 时默认启用）

未填写 `COLAB_QUOTA_PROJECT` 时，自动走加固后的 `/tun/m/assign` 引擎，具备以下防护机制：

- **余额与资格预检**：发分配请求前先查 `/tun/m/ccu-info`，过滤账号无资格或余额不足的付费规格。
- **单形状规范化**：`G4`、`H100` 为单形状卡，仅支持 `:std`；若误写为 `:hm` 会自动规范为 `:std`，避免触发 `HTTP 400`。
- **已有实例安全复用**：若服务端已存在匹配 `GPU_FALLBACK_ORDER` 的在线实例且 `REUSE_EXISTING_ASSIGNMENT="1"`（未传 `--force-new`），直接绑定复用，绝不重复计费，也绝不劫持不匹配的在线会话。
- **瞬时超时孤儿对账**：遭遇 `503` 或 `ReadTimeout` 时，延迟后通过同 `nbh` GET 及新增端点白名单比对，安全回收后台已异步创建成功的实例。
- **合规硬熔断与退避保护**：显式解析 `p=true`（需浏览器 reCAPTCHA 人机校验）、`outcome=1/2/5`（规格拒配 / 配额耗尽 / DENYLISTED 限制）、`HTTP 412`（并发实例数达上限）及 `401/403` 并立即终止（包括 `--wait` 模式），绝不死循环刷接口；单次命令受 `MAX_ASSIGN_POSTS="12"` 硬上限约束，`--wait` 模式采用 `90s -> 180s -> 300s` 加 `0~30s` 随机抖动退避。

### 方式三：Web UI 兜底一键接管（`takeover`）

当账号首次需要在浏览器确认 ToS、触发 reCAPTCHA（`p=true`）或高阶卡区域瞬时拥堵时，可直接在 [Colab 网页端](https://colab.research.google.com/) 连接 G4 / A100-80GB / H100，再执行：

```bash
./colabctl.sh takeover
```

`takeover` 会将浏览器实例绑定到本地别名、挂载 Google Drive、从缓存拉起 vLLM 并启动本地 SSH 复用隧道与后台 Watchdog，全程**绝不调用 `colab new`**。

## 完整命令速查

| 命令 | 说明 |
| --- | --- |
| `./colabctl.sh check` | 只读体检脚本语法、生效配置、SSH 密钥类型、本地端口占用及 Colab 余额与在线会话 |
| `./colabctl.sh up [--wait] [--force-new] [--no-watchdog]` | 按 `GPU_FALLBACK_ORDER` 稳健申请（或复用）GPU、挂载 Drive、启动 vLLM 并打通端口与守护；`--wait` 启用带抖动退避重试，`--force-new` 跳过复用强制新建，`--no-watchdog` 不启动后台守护 |
| `./colabctl.sh takeover [endpoint] [--no-watchdog]` | 一键接管浏览器已连接的 GPU 实例、恢复环境并启动服务与保活（多实例时指定 `endpoint`） |
| `./colabctl.sh attach [endpoint]` | 仅将服务端已有在线实例绑定到本地会话别名（保留已有 `kernel_id`，不干扰现有内核） |
| `./colabctl.sh status` | 查看 Colab 会话/余额、绑定端点与所有权、本地隧道与 Watchdog 状态、已运行时间、最近心跳、`/v1/models` 健康及远端 GPU 与公网地址 |
| `./colabctl.sh url` | 快速打印本地与 Cloudflare 公网的 OpenAI / Anthropic 接入地址 |
| `./colabctl.sh bench` | 调用 `bench.py` 对本地 `http://127.0.0.1:${LOCAL_PORT}/v1` 执行代码与中文双场景流式 TTFT 及 tok/s 测速 |
| `./colabctl.sh logs [N]` | 查看远端 `/tmp/vllm.log` 最近 `N` 行日志（默认 `80`） |
| `./colabctl.sh recover` | 执行断线自愈：三态检查远端状态，按需重连 SSH 隧道、重跑远端 bootstrap 或（仅对托管实例）重建会话 |
| `./colabctl.sh snapshot` | 手动触发远端 `snapshot.sh`，将当前 `/content/venv`、当前 SM 架构 JIT 缓存与无软链权重同步回持久化后端 |
| `./colabctl.sh down` | 停止 Watchdog 与本地 SSH 隧道，释放远端 Colab 实例并清空本地状态，立刻停表止损 |
| `./colabctl.sh watchdog-start` / `watchdog-stop` | 单独启动或停止后台保活守护进程 |
| `./colabctl.sh ssh` | 进入当前 Colab 实例的交互式 SSH Shell |

## API 接入指南

vLLM 同时原生提供 **OpenAI 兼容接口** 与 **Anthropic Messages 接口**。建议在开启公网暴露前先在 `config.env` 中设置强随机 `VLLM_API_KEY="your-strong-api-key"`。

### OpenAI 兼容协议（Chat Completions / Responses）

- **Base URL**：本地 `http://127.0.0.1:8000/v1`，或公网 `https://qwen4.example.com/v1`
- **Model**：`qwen4-35b-a3b`
- **认证头**：`Authorization: Bearer your-strong-api-key`

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-strong-api-key" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Hello, Qwen4!"}],
    "max_tokens": 256
  }'
```

### Anthropic Messages 协议（支持 Claude Code）

- **Base URL**：本地 `http://127.0.0.1:8000`，或公网 `https://qwen4.example.com`（**注意：不要带 `/v1` 后缀**）
- **Model**：`qwen4-35b-a3b`
- **鉴权环境变量**：启用 `VLLM_API_KEY` 时请使用 `ANTHROPIC_AUTH_TOKEN`（发送 `Authorization: Bearer` 头）

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_AUTH_TOKEN="your-strong-api-key"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
claude
```

### Cloudflare Named Tunnel 固定自定义域名

若你的域名已托管在 Cloudflare，可免费绑定永久固定公网域名，每次 Colab 重启后客户端无需更换地址，且避开临时 `trycloudflare.com` 的随机域名 DNS 传播延迟：

1. 登录 [Cloudflare Zero Trust Dashboard](https://one.dash.cloudflare.com/)，进入 **Networks -> Tunnels -> Create a tunnel**，类型选择 **Cloudflared**，命名如 `colab-qwen4`。
2. 在 **Install and run a connector** 页面，复制命令中 `--token` 后面的长令牌字符串（`eyJ...`）。
3. 切到 **Public Hostname -> Add a public hostname**：
   - **Subdomain / Domain**：例如 `qwen4` + `example.com`（最终域名 `https://qwen4.example.com`）
   - **Service Type**：`HTTP`，**URL**：`127.0.0.1:8000`
4. 在本地 `config.env` 中填入以下配置（远端通过环境变量 `TUNNEL_TOKEN` 启动，不会暴露在 `ps` 进程列表中）：
   ```bash
   VLLM_API_KEY="your-strong-api-key"
   ENABLE_CLOUDFLARED="1"
   CLOUDFLARE_TUNNEL_TOKEN="<YOUR_CLOUDFLARE_TUNNEL_TOKEN>"
   CLOUDFLARE_PUBLIC_URL="https://qwen4.example.com"
   ```

若将 `ENABLE_CLOUDFLARED="1"` 且 `CLOUDFLARE_TUNNEL_TOKEN` 留空，则自动回落为临时 Quick Tunnel（`https://<random>.trycloudflare.com`），运行 `./colabctl.sh url` 即可查看地址。

## Google Drive 开机自启动与免重下机制

默认持久化后端为 `PERSIST_BACKEND="gdrive-mount"`（目录 `/content/drive/MyDrive/qwen4`），全程在云端完成，不占用本机磁盘。

### 首次冷启动与自动快照

1. 挂载 Google Drive 到 `/content/drive`，通过 `uv` 在 `/content/venv` 独立环境安装 `vllm` nightly 与 `hf_xet`。
2. 启用 `HF_XET_HIGH_PERFORMANCE=1` 通过 `huggingface_hub.snapshot_download` 拉取**无软链接实体文件**到 `/content/models/Qwen_Qwen4-35B-A3B-FP8`（彻底规避 Google Drive FUSE 不支持 POSIX symlink 导致的 `safetensors` 损坏）。
3. vLLM 启动通过 `/health` 检查后，若 `AUTO_SNAPSHOT_ON_FIRST_RUN="1"`，自动在后台执行 `remote/snapshot.sh`（使用 `flock` 互斥锁防止并发写坏归档），将以下三类产物回写到 Google Drive：
   - `env/vllm-g4.tar.zst`（预安装虚拟环境，已存在时默认跳过重打；需强制更新时可设 `FORCE_VENV_SNAPSHOT=1`）
   - `env/jit-cache-sm{120,90,80}.tar.zst`（按 GPU SM 架构严格隔离的 FlashInfer / vLLM JIT 编译缓存）
   - `models/Qwen_Qwen4-35B-A3B-FP8/`（无软链接实体权重 + `.download_complete` 完成标记）

### 二次重启高速恢复

后续每次重建 Colab 实例时，**零 `uv/pip` 重装、零 Hugging Face 重下、零首次 JIT 编译**：
- 直接从 Drive 解压预编译 `vllm-g4.tar.zst`（并自动校验 `torch.cuda.is_available()` 兼容性，不兼容时才干净重建）与当前 GPU 对应的 `jit-cache-sm*.tar.zst`。
- 模型权重恢复到 Colab 本地高速 NVMe SSD 时采用三步并行策略：
  1. 先用 `rsync` 同步目录结构与配置小文件（排除 `*.safetensors` 与 `.download_complete`）；
  2. 对大体积 `.safetensors` 分片执行 **8 并发拷贝（`xargs -P 8`）**，通过 `cp -pf` 保留源文件 mtime，先写入 `.part` 临时文件再原子改名，且按文件字节数跳过已完整的分片；
  3. 末轮以 **`rsync --size-only`** 做完整性核验，避免 FUSE 文件系统 mtime 微小偏移导致重复拷贝几十 GB 分片。

### 首次 Drive 挂载双路径授权

当新实例尚未完成 Google Drive OAuth 凭据下发时，`colabctl.sh` 会自动做 `dryrun=true` 预检并提供两条授权路径：

- **方式 A（推荐，Takeover 场景零 HTTP 400）**：在已打开的 Colab 网页端左侧「文件」栏点击「挂载云端硬盘」，或在任意单元格运行 `from google.colab import drive; drive.mount('/content/drive')`，看到 `Mounted at /content/drive` 后回到终端按 Enter 继续。
- **方式 B（命令行 OAuth 凭据下发）**：复制终端给出的授权 URL 在**无痕/隐私窗口**打开（避免浏览器多账号 `authuser=0` 串号），登录与 `colab whoami` 一致的 Google 账号并勾选全部 Google Drive 权限复选框（granular consent），待浏览器回调页完全加载后再回到终端按 Enter；脚本会使用全新 XSRF token 提交 `dryrun=false` 完成凭据下发与挂载。

### 其他可选持久化后端

除 `gdrive-mount` 外，还可在 `config.env` 中切换：
- `gdrive-rclone`：通过本地 `rclone.conf` 上传到远端实现 8 并发无交互同步；
- `gcs`：配合 GCP 同区 Bucket 与 Service Account JSON，走 GCP 内网高速恢复；
- `hf-xet`：不做云端回存，每次启动直接走 Hugging Face Xet 高速拉取。

## 保活守护与算力预算保护

`up` 和 `takeover` 默认在本地后台启动 Watchdog（日志位于 `.state/watchdog.log`），通过四重机制平衡「持续在线」与「防止误烧 Compute Units」：

1. **Kernel 心跳保活（`KEEPALIVE_INTERVAL_MIN="10"`）**：每 10 分钟通过 `colab exec` 在远端 Jupyter Kernel 内巡检 `127.0.0.1:${REMOTE_PORT}/health`，产生真实的 Kernel 活跃事件（防止仅靠 SSH/HTTP 后台进程被 Colab 误判空闲回收），自动跨越 3600s Runtime Proxy Token 刷新，并顺带检查 `cloudflared` 存活状态、异常退出时自动拉起。
2. **严格三态检测与所有权隔离（`PRESENT / ABSENT / UNKNOWN`）**：由 `colab_alloc.py check-state` 融合 Public API 与 Tunnel 状态并回写服务端真实规格。网络抖动或鉴权瞬时失败返回 `UNKNOWN` 时只记录跳过，绝不误判宕机或新建重复 VM；通过 `takeover` / `attach` 接管的会话标记为 `ownership=attached`，默认 `ALLOW_REBUILD_ATTACHED="0"`，即使远端被回收（`ABSENT`）也绝不自动新建计费实例，而是干净退出 Watchdog。
3. **基于 Prometheus `/metrics` 的空闲自动止损（`IDLE_TIMEOUT_MIN="60"`）**：每 `WATCHDOG_INTERVAL_SEC`（默认 30s）轮询 vLLM `/metrics` 的在途请求数与累计 token 计数，连续无推理流量达到阈值即自动调用 `down` 停表；设为 `0` 可关闭空闲关机，在每日时长上限内持续保活；指标解析异常时标记 `UNKNOWN` 并跳过本轮判断防误杀。
4. **单次最长运行硬上限（`MAX_UPTIME_HOURS="8"`）**：按 endpoint 独立记录 `started_at`（切换新实例自动清零，绝不继承旧 VM 时间戳），达到上限强制执行 `down` 停表防过夜烧点（参考 G4 约 12.35 CU/hr，22 个工作日 × 8 小时约 2,174 CU）。

## 核心配置项速查表

完整注释见 [`config.env.example`](config.env.example)。下表列出所有关键变量及其默认值：

| 分组 | 变量名 | 默认值 | 说明 |
| --- | --- | --- | --- |
| 会话与算力 | `SESSION_NAME` | `qwen4-g4` | 本地 `google-colab-cli` 会话别名 |
| 会话与算力 | `GPU_FALLBACK_ORDER` | `G4:std,A100:hm,H100:std` | 按优先级尝试的高显存 GPU 规格链表（`G4`/`H100` 仅支持 `:std`） |
| 会话与算力 | `COLAB_QUOTA_PROJECT` | `""` | 免费 GCP 项目 ID；填写后启用 Public API `v1beta` 200s 异步 LRO |
| 会话与算力 | `COLAB_REQUEST_TIMEOUT` | `180` | 单次分配请求 HTTP 超时（秒） |
| 会话与算力 | `COLAB_ASSIGN_RETRIES` | `0` | 单规格内层重试次数（推荐保持 `0` 防高频触发风控） |
| 会话与算力 | `MAX_WAIT_ATTEMPTS` | `5` | `up --wait` 最大带抖动退避轮次 |
| 会话与算力 | `MAX_ASSIGN_POSTS` | `12` | 单次 `up` 允许发送的分配 POST 硬上限 |
| 会话与算力 | `REUSE_EXISTING_ASSIGNMENT` | `1` | 服务端已有匹配在线实例时是否直接安全复用（`up --force-new` 可覆盖） |
| 模型与推理 | `MODEL_ID` | `Qwen/Qwen4-35B-A3B-FP8` | Hugging Face 模型仓库 ID |
| 模型与推理 | `SERVED_MODEL_NAME` | `qwen4-35b-a3b` | 对外暴露的 API 模型名 |
| 模型与推理 | `MAX_MODEL_LEN` | `1048576` | 上下文窗口长度（默认原生 1M） |
| 模型与推理 | `KV_CACHE_DTYPE` | `auto` | KV Cache 精度（`auto` 解析为 `fp8`；G4 可显式设 `nvfp4`） |
| 模型与推理 | `INDEXER_KV_DTYPE` | `auto` | QSA Indexer 精度（`auto`：G4/H100 用 `fp8`，A100 用 `auto`/bf16） |
| 模型与推理 | `MTP_TOKENS` | `3` | 原生 MTP 推测解码草拟 token 数（`0` 为关闭） |
| 模型与推理 | `GPU_MEM_UTIL` | `auto` | 显存利用率（`auto`：G4 96GB 用 `0.92`，A100/H100 80GB 用 `0.90`） |
| 模型与推理 | `VLLM_EXTRA_ARGS` | `""` | 追加传给 `vllm serve` 的额外参数 |
| 模型与推理 | `VLLM_API_KEY` | `""` | vLLM Bearer API Key（开启公网隧道时强烈建议配置） |
| 端口与隧道 | `REMOTE_PORT` / `LOCAL_PORT` | `8000` / `8000` | 远端 vLLM 端口与本地 SSH 转发端口 |
| 端口与隧道 | `SSH_KEY_PATH` | `$HOME/.ssh/id_ed25519` | 本地 SSH 私钥路径（仅支持 `ed25519`/`ecdsa`） |
| 端口与隧道 | `ENABLE_CLOUDFLARED` | `0`（模板与脚本统一默认） | 是否在远端启动 Cloudflare Tunnel；置 `1` 时必须同时配置非空 `VLLM_API_KEY`，否则本地与远端均拒绝启动公网隧道 |
| 端口与隧道 | `ALLOW_UNAUTHENTICATED_TUNNEL` | `0` | 仅在已有外部鉴权（如 Cloudflare Access）时置 `1`，显式放行无 `VLLM_API_KEY` 的公网隧道 |
| 端口与隧道 | `CLOUDFLARE_TUNNEL_TOKEN` | `""` | Cloudflare Zero Trust Named Tunnel 令牌（留空则用临时域名） |
| 端口与隧道 | `CLOUDFLARE_PUBLIC_URL` | `""` | 固定自定义域名（如 `https://qwen4.example.com`，不含末尾斜杠） |
| 保活与预算 | `IDLE_TIMEOUT_MIN` | `60` | 连续无推理请求自动停表分钟数（`0` 表示关闭空闲停表） |
| 保活与预算 | `MAX_UPTIME_HOURS` | `8` | 单次开机最长时长硬上限（小时） |
| 保活与预算 | `KEEPALIVE_INTERVAL_MIN` | `10` | Kernel 心跳保活周期（分钟） |
| 保活与预算 | `WATCHDOG_INTERVAL_SEC` | `30` | Watchdog 巡检周期（秒） |
| 保活与预算 | `ALLOW_REBUILD_ATTACHED` | `0` | 接管的网页实例被回收后是否允许自动重建（默认 `0` 禁止） |
| 持久化 | `PERSIST_BACKEND` | `gdrive-mount` | 持久化后端：`gdrive-mount` / `gdrive-rclone` / `gcs` / `hf-xet` |
| 持久化 | `AUTO_SNAPSHOT_ON_FIRST_RUN` | `1` | 首次建环境/下权重/编新 SM JIT 后是否后台自动快照回写 |
| 持久化 | `GDRIVE_MOUNT_DIR` | `/content/drive/MyDrive/qwen4` | Google Drive 挂载缓存目录 |
| 持久化 | `RCLONE_REMOTE` / `RCLONE_CONF` | `gdrive:qwen4` / `~/.config/rclone/rclone.conf` | `gdrive-rclone` 后端配置 |
| 持久化 | `GCS_BUCKET` / `GCS_SA_KEY` | `""` / `""` | `gcs` 后端 Bucket 与 Service Account JSON 路径 |
| 持久化 | `HF_TOKEN` | `""` | 可选 Hugging Face 访问令牌 |

## 常见问题排查（Troubleshooting）

- **1. `./colabctl.sh up` 遇到 ~30s `HTTP 503` 超时**
  - 原因：未配置 `COLAB_QUOTA_PROJECT`，走旧版 `/tun/m/assign` 撞上 GFE ~30s 同步超时，或账号尚未在浏览器接受 Colab ToS。
  - 解决：按上文在免费 GCP 项目启用 `colaboratory.googleapis.com` 并填入 `COLAB_QUOTA_PROJECT` 切换 Public API LRO；或先在浏览器连上目标 GPU，再执行 `./colabctl.sh takeover`。
- **2. Public API 返回 `HTTP 403`（`SERVICE_DISABLED` / `ACCESS_NOT_CONFIGURED`）**
  - 原因：填写的 `COLAB_QUOTA_PROJECT` 尚未启用 `colaboratory.googleapis.com`，或当前登录账号不是该项目成员。
  - 解决：执行 `gcloud services enable colaboratory.googleapis.com --project=<YOUR_PROJECT_ID>`（无需绑卡），并确认 `colab whoami` 账号拥有该项目权限。
- **3. 分配中止并提示 `RECAPTCHA_REQUIRED` (`p=true`)、`HTTP 412` 或 `OUTCOME_DENYLISTED`**
  - `p=true`：Colab 要求浏览器人机验证，无头 CLI 无法过验证码；请直接去 Colab 网页端连接 GPU 后运行 `./colabctl.sh takeover`。
  - `HTTP 412`：账号并发实例数已达上限；运行 `colab sessions` 查看占用槽位，用 `./colabctl.sh takeover` 复用或 `colab stop -s <endpoint>` 释放后再试。
  - `outcome=5 (DENYLISTED)`：立即停止一切自动分配脚本，切勿继续重试，通过 Colab 网页端 `Help -> Send feedback` 申诉。
- **4. 首次 Google Drive 挂载提示 `HTTP 400` 或凭据下发失败**
  - 原因：浏览器同时登录了多个 Google 账号（`authuser=0` 与 `colab whoami` 不一致）、OAuth 页面漏勾 Drive 细粒度权限、或回调页未加载完就按了 Enter。
  - 解决：优先用**方式 A**（在 Colab 网页端直接点「挂载云端硬盘」后回终端按 Enter）；若用**方式 B**，务必在无痕窗口仅登录目标账号并勾选全部权限。
- **5. 远端启动报错 `only has ... MiB VRAM (< 70GB)`**
  - 原因：连到了显存低于 70GB 的卡（如 `A100:std` 40GB 或 L4/T4），无法承载 60GB FP8 权重与 1M 上下文。
  - 解决：确认 `GPU_FALLBACK_ORDER` 使用 `G4:std`、`A100:hm`（80GB）或 `H100:std`，不要使用 `A100:std`。
- **6. SSH 连接失败或报 `HTTP 429` 槽位冲突**
  - 原因：使用了 Colab 不支持的 `ssh-rsa` 密钥，或之前残留的 SSH 会话占用了槽位。
  - 解决：运行 `./colabctl.sh check` 确认密钥类型为 `ssh-ed25519` 或 `ecdsa-sha2-*`；`colabctl.sh` 已内置 SSH ControlMaster 复用并在检测到 `HTTP 429` 时自动 `--force` 重试一次。
- **7. Claude Code / Anthropic 客户端报 `404 Not Found`**
  - 原因：`ANTHROPIC_BASE_URL` 末尾多写了 `/v1`（导致实际请求路径变成 `/v1/v1/messages`）。
  - 解决：将 `ANTHROPIC_BASE_URL` 改为 `http://127.0.0.1:8000` 或 `https://qwen4.example.com`（去掉末尾 `/v1`）。

## 使用须知与免责声明

- **适用场景**：本工具面向个人付费 Google Colab（Pro+ / Ultra / 按量 Compute Units）账号的研究与开发用途；不适用于团队共享算力平台或生产环境托管。
- **合规义务**：使用者必须自行遵守 [Google Colab 服务条款](https://colab.research.google.com/terms/) 与 Colab 付费服务附加条款；因违反条款产生的账号限制、配额清零或封禁后果由使用者自行承担。
- **已知风险**：Kernel 心跳保活（防止空闲回收）、Cloudflare 公网隧道（将 Colab GPU 上的推理服务暴露为公网 API）以及遗留 `/tun/m/*` 内部接口均非 Google 官方支持的使用方式，存在上游随时变更失效与触发风控的可能，风险自担；建议配置 `COLAB_QUOTA_PROJECT` 走官方 Public API `v1beta` 模式。公网隧道启用前必须设置强随机 `VLLM_API_KEY`，切勿在无鉴权状态下暴露服务。
- **费用提示**：GPU 会话按 Compute Units 持续计费，请合理设置 `IDLE_TIMEOUT_MIN` 与 `MAX_UPTIME_HOURS` 止损参数，并在离开前确认 `./colabctl.sh down` 已停止实例。
- **免责声明**：本软件按「现状」提供，不附带任何明示或暗示的担保；本项目为独立社区工具，与 Google 无任何关联，未获 Google 明示或暗示认可。
- **模型许可**：`Qwen/Qwen4-35B-A3B-FP8` 模型权重不受本仓库许可约束，须遵守 Qwen 官方 Hugging Face 模型卡的许可条款。

## 开源协议与致谢

- 本项目代码以 [MIT-NC（MIT Non-Commercial License）](LICENSE) 开源，**仅限非商业用途**；任何商业使用（含托管商业服务）需事先获得版权持有人书面许可。
- 致谢：[googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli)（Apache-2.0）——本项目复用其 CLI 与 OAuth 凭据体系；本仓库未包含其源码，`colab_alloc.py` 中对其开放协议常量的交叉验证参考亦遵循 Apache-2.0 署名惯例。
