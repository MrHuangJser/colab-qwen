# Colab Qwen4-35B-A3B-FP8 一键部署与保活管理工具

针对 **Google Colab G4（RTX PRO 6000 Blackwell 96GB / 176GB RAM）**、**A100 80GB** 及 **H100 80GB** 定制的 `Qwen/Qwen4-35B-A3B-FP8`（原生 **1M 上下文** + FP8 KV Cache + MTP 推测解码）一键部署、Google Drive 持久化恢复与保活守护工具。

所有模型权重与预编译运行时环境均持久化在你的 **Google Drive（`/content/drive/MyDrive/qwen4`）**，不占用本地磁盘空间。

## 前置准备

1. 安装并登录官方 [google-colab-cli](https://github.com/googlecolab/google-colab-cli)：
   ```bash
   uv tool install google-colab-cli
   colab whoami
   ```
2. 本机具备 `ed25519` 或 `ecdsa` SSH 密钥（默认 `~/.ssh/id_ed25519`，Colab SSH 不接受 `ssh-rsa`）。
3. 复制配置模板并按需修改（`config.env` 已加入 `.gitignore`，不会提交到 Git）：
   ```bash
   cp config.env.example config.env
   ```

## 快速使用

```bash
# 0. 只读体检脚本、配置、SSH 密钥、端口及 Colab 状态
./colabctl.sh check

# 1. 【推荐】在 Colab 网页端连上 G4 / A100 后，一键接管、从 Drive 恢复并启动保活守护
./colabctl.sh takeover

# 1b. 或尝试纯 CLI 自动分配（仅考虑 G4 及以上：G4:std -> A100:hm -> H100:std；加 --wait 启用指数退避）
./colabctl.sh up --wait

# 2. 查看状态 / 快速打印本地与公网接入地址
./colabctl.sh status
./colabctl.sh url

# 3. 测速（代码 & 中文流式 TTFT 与 tok/s）
./colabctl.sh bench

# 4. 用完一键关机停表
./colabctl.sh down
```

## API 接入说明

服务同时原生支持 **OpenAI 兼容协议** 与 **Anthropic Messages 协议**（`/v1/messages`）：

- **OpenAI Chat / Responses 协议**：
  - Base URL：`http://127.0.0.1:8000/v1`（开启 `ENABLE_CLOUDFLARED="1"` 时也可使用公网 `https://<domain>.trycloudflare.com/v1`）
  - Model：`qwen4-35b-a3b`
  - Header：`Authorization: Bearer <VLLM_API_KEY>`
- **Anthropic Messages 协议（如 Claude Code）**：
  - Base URL：`http://127.0.0.1:8000` 或 `https://<domain>.trycloudflare.com`（**不要带 `/v1`**）
  - Model：`qwen4-35b-a3b`
  - 启用 `VLLM_API_KEY` 时，请配置 `ANTHROPIC_AUTH_TOKEN="<VLLM_API_KEY>"`（发送 `Authorization: Bearer` 鉴权头）。

> **安全建议**：若在 `config.env` 中开启 `ENABLE_CLOUDFLARED="1"` 暴露公网地址，强烈建议同时配置强随机 `VLLM_API_KEY`。

## 固定自定义公网域名（Cloudflare Named Tunnel）

若你的域名已托管在 Cloudflare，可免费绑定永久固定域名（例如 `https://qwen4.yourdomain.com`），每次 Colab 重启后地址永不变更且无随机域名 DNS 延迟：

1. 登录 [Cloudflare Zero Trust Dashboard](https://one.dash.cloudflare.com/) → **Networks → Tunnels** → **Create a tunnel** → 选择 **Cloudflared**，命名如 `colab-qwen4`。
2. 在 **Install and run a connector** 步骤，复制命令中 `--token` 后面的长字符串（`eyJ...`）。
3. 切到 **Public Hostname** 标签 → **Add a public hostname**：
   - Subdomain / Domain：例如 `qwen4` + `yourdomain.com`
   - Service Type：`HTTP`，URL：`127.0.0.1:8000`
4. 将以下两行填入本地 `config.env`（已加入 `.gitignore`，远端通过环境变量 `TUNNEL_TOKEN` 启动，不暴露在 `ps` 中）：
   ```bash
   ENABLE_CLOUDFLARED="1"
   CLOUDFLARE_TUNNEL_TOKEN="eyJ..."
   CLOUDFLARE_PUBLIC_URL="https://qwen4.yourdomain.com"
   ```

## Google Drive 持久化与免重下机制

- **默认模式（`PERSIST_BACKEND="gdrive-mount"`）**：
  1. 首次启动在 Colab 内挂载 Google Drive（`/content/drive/MyDrive/qwen4`），通过 `uv` 独立虚拟环境安装 `vllm` nightly 并使用 `HF_XET_HIGH_PERFORMANCE=1` 拉取无软链接实体权重（避开 Google Drive FUSE 不支持 POSIX symlink 导致的 `safetensors` 损坏）。
  2. 服务就绪后，自动在后台将 `/content/venv`（`vllm-g4.tar.zst`）、按 GPU 架构隔离的 JIT 缓存（`jit-cache-sm120.tar.zst` / `jit-cache-sm80.tar.zst`）与无软链模型权重同步回 Google Drive。
  3. 后续重建直接解压预编译 `venv` + JIT 缓存，并通过 **4 并发拷贝** 将权重恢复到 Colab 本地高速 NVMe SSD 后拉起，**零 `pip/uv` 重装、零 Hugging Face 重下**。
- **可选后端**：亦支持 `gdrive-rclone`（无弹窗全自动同步）、`gcs`（GCP 同区 Bucket 内网高速恢复）和 `hf-xet`。

## 保活与算力预算保护

- 后台 Watchdog 具备四重保护：
  - **Kernel 心跳保活（`KEEPALIVE_INTERVAL_MIN="10"`）**：每 10 分钟通过 `colab exec` 巡检并自动跨过 3600s Runtime Proxy Token 刷新；
  - **严格三态检测（`PRESENT / ABSENT / UNKNOWN`）**：瞬时网络抖动或鉴权刷新失败绝不误判停机或新建重复实例，`takeover` 接管的实例默认绝不自动调用 `colab new`；
  - **空闲自动止损（`IDLE_TIMEOUT_MIN`）**：可按需设置连续无请求自动关机分钟数，或设为 `0` 在每日预算上限内持续保活；
  - **每日时长硬上限（`MAX_UPTIME_HOURS="8"`）**：按 endpoint 独立计时，单次运行满 8 小时自动 `colab stop` 停表防过夜烧点（参考 G4 约 12.35 CU/hr，22 个工作日 × 8 小时约 2,174 CU）。
