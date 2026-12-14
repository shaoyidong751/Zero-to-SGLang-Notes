# Part 0 操作手册：部署你的第一个 SGLang 服务

> 对应课程原文：`zero-to-sglang/course-material/ch/part0/Part0-部署你的第一个SGLang服务.md`
> 本手册记录的是本机**实际跑通过**的环境与命令，不是照抄教程。

---

## 0. 一句话流程

Windows PowerShell 进 WSL → 激活 venv → 启动 `sglang serve` → 另开终端 curl 发请求 → 用完停服务。

---

## 1. 环境档案（本机实测）

| 项 | 值 |
|---|---|
| 宿主 GPU | NVIDIA RTX A5000 24 GB（24564 MiB） |
| 驱动 | 582.99，`nvidia-smi` 显示 CUDA Version **13.0** → 走 CUDA 13 安装分支 |
| 宿主系统 | Windows 10 (19044)，**不支持 Windows 原生装 SGLang**，必须走 WSL2 |
| WSL 发行版 | `ZeroToSGLang`（Ubuntu 24.04 LTS），虚拟磁盘 `F:\WSL\ZeroToSGLang\ext4.vhdx`，78 G（根分区 /dev/sde，当前可用 51 G） |
| WSL 用户 | `dong`（uid 1001，sudo 组，home `/home/dong`）；发行版默认用户仍是 root，**用 dong 身份操作** |
| Python | venv `~/sglang-env`（Python 3.12.3），需手动 activate |
| 包管理 | **uv 0.13.15**（`/home/dong/.local/bin/uv`），不用 conda |
| 关键版本 | sglang **1.0.0**、torch **2.14.1+cu130**、triton 3.8.0、transformers 5.19.0、openai 2.8.0、flashinfer-python 0.7.4、xgrammar 0.2.7 |
| 模型 | `Qwen/Qwen3-0.6B`（课程指定），缓存在 `~/hf-cache/hub/models--Qwen--Qwen3-0.6B` |
| 服务地址 | `127.0.0.1:30000`（仅本机可访问），日志 `~/sglang.log` |

---

## 2. 进入环境

**在 Windows PowerShell / CMD：**

```powershell
wsl -d ZeroToSGLang -u dong
```

**在 WSL 内（bash）：**

```bash
source ~/sglang-env/bin/activate
```

> Git Bash 里调 WSL 需关掉路径转换，否则参数被改写：
> `MSYS_NO_PATHCONV=1 wsl.exe -d ZeroToSGLang -- bash -lc '...'`
> `uv` 只在**登录 shell**（`su - dong`）里进 PATH；`su dong -c '...'` 调不到 uv。

**自检（两条命令应分别打印 CUDA 13.0 与 sglang 版本）：**

```bash
nvidia-smi
python3 -c "import sglang, torch; print(sglang.__version__, torch.__version__, torch.cuda.is_available())"
```

---

## 3. 启动服务

模型权重已缓存，**重启直接命中本地快照，不会重新下载**。

```bash
source ~/sglang-env/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=~/hf-cache

sglang serve --model-path Qwen/Qwen3-0.6B --host 127.0.0.1 --port 30000 \
  2>&1 | tee ~/sglang.log
```

- 官方入口已改为 `sglang serve`；`python -m sglang.launch_server` 仍可用但会告警弃用。
- `HF_ENDPOINT` / `HF_HOME` 目前**只在启动服务的这个终端里 export 过**，`~/.bashrc` 里没有固化 —— 换终端启动前必须重新 export，否则会去连 huggingface.co 卡住。

**启动成功的标志**（日志里出现即就绪）：

```
The server is fired up and ready to roll!
Uvicorn running on http://127.0.0.1:30000
```

启动耗时参考（本机）：权重加载 10.56 s（1.18 GB）→ KV Cache 分配 138396 tokens（K/V 各 7.39 GB）→ 显存池剩 6.37 GB → prefill CUDA graph capture（50 个 batch shape，1–2 分钟，纯本地编译不联网）。

> **关键**：服务占着**前台**终端时，同一个窗口敲命令会被 stdin 吞掉，看起来像"连不上"。**所有 curl 请求都要另开一个 WSL 终端。**

---

## 4. 发请求（另开一个 WSL 终端）

### 4.1 健康检查

```bash
curl -s --max-time 60 http://127.0.0.1:30000/health
```

返回 200 空 body 即存活。

### 4.2 OpenAI 兼容接口（课程推荐方式）

```bash
curl -s --max-time 60 http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "用一句话介绍一下你自己。"}],
    "max_tokens": 512
  }'
```

### 4.3 原生接口 `/generate`

```bash
curl -s --max-time 60 http://127.0.0.1:30000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "用一句话介绍一下你自己。",
    "sampling_params": {"max_new_tokens": 256}
  }'
```

> `/generate` 不套 chat template，模型会把输入当"文档开头"续写，输出像乱码属正常，不是环境问题。

### 4.4 Python 客户端（`~/test_openai.py`，已跑通）

```python
import openai

client = openai.Client(base_url="http://127.0.0.1:30000/v1", api_key="None")

response = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "列举 3 个国家和它们的首都。"}],
    max_tokens=512,
)
print(response.choices[0].message.content)
```

实测输出：`当然可以！以下是三个国家及其首都：1. 俄罗斯 - 阿尔法（Anfa）…`

**关闭思考模式**（Qwen3 默认先吐一段 `<think>...</think>`，不是 bug）：

```python
response = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "列举 3 个国家和它们的首都。"}],
    max_tokens=512,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
```

或在请求 prompt 里加 `/no_think`，或启动服务时加 `--reasoning-parser qwen3`。

> 本机默认启动没带 reasoning parser，`reasoning_content` 返回 null，思考内容混在 `message.content` 里，属正常现象。

---

## 5. 停服务 / 常用运维命令

```bash
# 看端口是否在监听
ss -ltnp | grep 30000

# 看实时日志
tail -f ~/sglang.log

# 停服务（前台 Ctrl+C；后台则 kill 主进程）
pkill -f "sglang serve"
```

```bash
# 看显存占用
nvidia-smi

# 看服务进程树
ps -eo pid,ppid,args | grep "[s]glang"
```

---

## 6. 已踩过的坑（照抄可以直接解）

### 6.1 Triton 编译失败：`fatal error: Python.h: No such file or directory`

**症状**：启动时子进程 SIGQUIT 崩溃，日志里有 `Triton is not supported on current platform, roll back to CPU`。

**根因**：`~/sglang-env` 指向系统 `/usr/bin/python3.12`，Ubuntu 默认不装 Python 开发头文件，Triton 编 C 扩展失败。

**解法**：

```bash
sudo apt install -y python3.12-dev   # 头文件落到 /usr/include/python3.12
rm -rf ~/.triton/cache               # 清掉编译失败的旧缓存
```

修完那句 UserWarning 一并消失。

### 6.2 uv 下载大包超时

uv 默认 30 s HTTP 超时不够下 torch/sglang 大包。已在 `~/.bashrc` 固化：

```bash
export UV_HTTP_TIMEOUT=300
```

### 6.3 直连 pypi.org 会超时（国内无代理）

实际使用的安装命令（清华 PyPI + pytorch cu130 源）：

```bash
UV_HTTP_TIMEOUT=300 uv pip install --prerelease=allow \
  --index-strategy unsafe-best-match \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple/ \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  sglang
```

> 换过 SJTU 的 pytorch-wheels 镜像，但 uv 缓存按 URL 记账，换源会让已下内容作废，最终沿用上面的组合。

### 6.4 curl 没输出 / 像是连不上

- curl **必须带 `--max-time 60`**，否则服务端迟迟不返回时只能 Ctrl+C 且看不到任何已收内容。
- 不要在跑服务的那个终端敲 curl。

### 6.5 max_tokens 被思考内容吃掉

Qwen3 思考模式会消耗 token 预算，`max_tokens: 64` 会直接 `finish_reason: length`。给到 512 或关闭思考。

### 6.6 日志里的无害告警

| 日志 | 说明 |
|---|---|
| `Parameter lm_head.weight not found in params_dict` | Qwen3 tie-embedding 常见提示，无害 |
| `Error querying CC state: Not Supported` | 已知无害告警 |
| `Attention backend not specified. Use flashinfer backend by default.` | 正常默认行为 |

---

## 7. 与课程原文的差异（为什么这么改）

| 课程原文 | 本机实际操作 | 原因 |
|---|---|---|
| `conda create -n sglang` | `uv venv ~/sglang-env` | 本机用 uv 管理环境，不用 conda |
| `pip install uv; uv pip install --prerelease=allow sglang` | 加 `--index-url` 清华 + `--extra-index-url` cu130 + `UV_HTTP_TIMEOUT=300` | 国内直连 pypi 超时；本机驱动已是 CUDA 13.0 |
| `python3 -m sglang.launch_server ...` | `sglang serve ...` | 官方入口已迁移 |
| `--host 0.0.0.0` | `--host 127.0.0.1` | 只在本机访问，不对外暴露端口 |
| 前台起服务 | `2>&1 \| tee ~/sglang.log` | 保留日志便于回查 |

模型选择 `Qwen/Qwen3-0.6B` 与教程一致。

---

## 8. 验收结果（2026-12-14 晚已全部通过）

- [x] `nvidia-smi` 正常，CUDA 13.0，RTX A5000
- [x] `sglang 1.0.0` + `torch 2.14.1+cu130`，`torch.cuda.is_available() == True`
- [x] `sglang serve` 起服务，日志出现 `The server is fired up and ready to roll!`
- [x] `GET /health` → 200
- [x] `POST /generate` → 200，e2e 延迟约 0.75 s
- [x] `POST /v1/chat/completions` → 200
- [x] Python openai 客户端调用成功（见 [images/Snipaste_2026-12-15_00-02-46.png](images/Snipaste_2026-12-15_00-02-46.png)）
