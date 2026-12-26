# Qwen4-35B-A3B 部署方案（RTX A5000 单卡 / SGLang）

> 目标：在单张 RTX A5000 (24 GB, sm86) 上用 SGLang 服务 Qwen4-35B-A3B，量化后单卡部署。
> 状态：**方案已定，尚未执行**（2026-12-26）。
> 对应课程：`part3/第2章_量化与低精度推理`、`part2/第7章 PagedKVCache与显存管理`、`part2/第10章 投机解码`、`hackathon/compute.md`（赛题推荐模型正是 Qwen4-35B）。
> 证据来源：sglang **v1.0.1** 源码（已克隆到 `F:\coding\sglang-src`）与官方文档 `docs.sglang.io`（Paged Experts / Qwen4-35B-A3B cookbook）。

---

## 0. 一句话方案

装 **sglang 1.0.1**（PyPI wheel，不编译源码），用 **ModelScope 的 `RadixArk/Qwen4-35B-A3B-NVFP4`**（44 GiB）作为权重，靠 **Paged Experts** 把 256 个路由专家分页：GPU 只留 K 个常驻槽位，其余从 pinned 主机内存按需换入；PLE n-gram 表整体卸载到主机 pinned 内存。全程**纯配置，不改 SGLang 源码**。

---

## 1. 硬约束与门禁

### 1.1 本机档案（实测）

| 项 | 值 |
|---|---|
| GPU | NVIDIA RTX A5000 24 GB，`torch.cuda.get_device_capability(0) = (8, 6)` → **sm86（Ampere）** |
| 驱动 | 582.99 / CUDA 13.0 |
| WSL | `ZeroToSGLang`（Ubuntu 24.04），用户 `dong`，虚拟磁盘 `F:\WSL\ZeroToSGLang\ext4.vhdx` |
| 现状 | venv `~/sglang-env`（sglang 1.0.0 + torch 2.14.1+cu130），服务跑在 `127.0.0.1:30000` |
| 网络 | Windows 的 git 可通 GitHub，**WSL 内完全不通**；ModelScope / hf-mirror / 清华源可达 |

### 1.2 sm86 上的硬门禁（全部来自 1.0.1 源码）

| 开关 | sm86 状态 | 出处 |
|---|---|---|
| `--qsa-indexer-dtype fp8_e4m3` | ❌ 需 SM90/100/120 | `srt/arg_groups/model_overrides/qwen4_exp.py:100` 直接 raise |
| `--kv-cache-dtype fp4_e2m1_block16` | ❌ 需 Blackwell | 同上 |
| `--enable-unified-memory` | ❌ Qwen4 不支持 | 同上 |
| fused shared experts | ❌ 分页专家下会被启动拒绝 → 必须 `--disable-shared-experts-fusion` | 官方 Paged Experts 文档 |
| TP / EP / PP / DP | ❌ 必须全为 1（单卡限制） | 同上 |
| `--ple-offload-backend file` | ❌ 需 pageable memory access（GB10/HMM），A5000 只支持 `pinned` | `srt/arg_groups/fields/exec_.py:1313` |
| GDN 线性注意力后端 | ✅ 默认就是 `triton`（FlashInfer GDN 仅 SM100+ 自动选） | `srt/arg_groups/attention_hook.py:320` |
| `--moe-runner-backend marlin` | ✅ 合法取值 | `srt/arg_groups/choices.py:212` |
| `--qsa-indexer-dtype bfloat16` | ✅ 合法取值 | `srt/arg_groups/fields/model.py:319` |

> 与课程结论一致：Part3 第 2 章指出 FP8 Tensor Core 只在 Ada/Hopper/Blackwell 存在，Ampere 上唯一现实路径是 W4A16 类量化。Qwen4 的 NVFP4 导出在 Marlin 上正是以 **W4A16** 运行，sm86 可用。

### 1.3 为什么不需要改源码

`Qwen4MoeForConditionalGeneration` 在 1.0.1 已有架构别名映射（`srt/configs/qwen4_exp.py:199`），模型实现、Paged Experts、Qwen4 参数覆盖层全部就绪；官方 Qwen4 day-0 PR（`sgl-project/sglang#55182`）已并入 v1.0.1。要「改」的地方在课程侧的 mini-sglang 实现练习，不在 SGLang 生产代码。

---

## 2. 权重与显存账

### 2.1 模型真实维度（`RadixArk/Qwen4-35B-A3B-NVFP4/config.json` 实测）

| 项 | 值 |
|---|---|
| 层数 | 40（3:1 GDN / 全注意力交替 → 10 层有 KV cache） |
| 路由专家 | 256 个 / 层，top-8，另有 shared expert |
| `hidden_size` / `moe_intermediate_size` | 2048 / 512 |
| `head_dim` / `num_key_value_heads` | 256 / 2 |
| `vocab_size` | 248320 |
| `ngram_vocab_size_base`（PLE） | 10,000,000 |
| MTP | `mtp_num_hidden_layers = 1`（checkpoint 内置） |

### 2.2 权重拆解（NVFP4 导出共 44 GiB）

```
每专家每层参数 = 3 × hidden × moe_inter = 3 × 2048 × 512 = 3.15 M
routed experts 总参数 = 3.15 M × 256 × 40 = 32.2 B
NVFP4 字节 = 4bit 权重 + 每 16 个 1 个 fp8 scale = 0.5625 B/参数
```

| 组成 | 计算 | 大小 | 去向 |
|---|---|---|---|
| PLE n-gram 表 | 1e7 × 2048 × 1 B (FP8 E4M3) | **19.1 GiB** | 主机 pinned 内存 |
| routed experts | 32.2 B × 0.5625 B | **16.9 GiB** | GPU 常驻 K 槽 + 主机 pinned 全量 |
| 其余（embed 0.95 + lm_head 0.95 + 注意力/共享专家/norm + MTP 头） | — | **≈ 8 GiB** | GPU 固定占用 |

**关键单价**：每「常驻槽」（1 个专家 × 40 层）= `16.9 GiB / 256` = **67.5 MiB**。

### 2.3 GPU 显存账（24 GiB）

| 项 | K=64 | K=96 | K=128 |
|---|---|---|---|
| 固定权重 | 8.0 | 8.0 | 8.0 |
| 专家槽（K × 67.5 MiB） | 4.2 | 6.3 | 8.4 |
| KV（16K 上下文，20 KiB/token） | 0.32 | 0.32 | 0.32 |
| 激活 + CUDA graph + workspace | ~2.5 | ~2.5 | ~2.5 |
| **合计** | **15.0** | **17.1** | **19.2** |

KV/token = `2(K,V) × kv_heads(2) × head_dim(256) × 2 B × 全注意力层数(10)` = 20 KiB。

### 2.4 主机内存账（WSL）

```
pin（页锁定）需求 = PLE 19.1 + 专家全量 16.9 = 36 GiB
WSL2 下 pin 上限 ≈ 内存设置的一半  →  memory 必须 ≥ 72 GB
```

| 内存设置 | pin 上限 | 结论 |
|---|---|---|
| 64 GB | 32 GiB | ❌ < 36 GiB，启动失败 |
| **80 GB** | 40 GiB | ✅ 够用（本次采用） |
| 96 GB | 48 GiB | ✅ 冗余保险 |

`memory=` 是**上限不是预留**：稳态实际占用约 44–50 GiB；空闲后可在 `/etc/wsl.conf` 加 `autoMemoryReclaim=gradual` 归还 Windows，或 `wsl --shutdown` 彻底释放。

### 2.5 磁盘账

```
权重 44 GiB（必须放 WSL 内，不能放 /mnt：mmap + pin 会拖垮性能）
+ 可选 expert cache 约 17 GiB（本方案不开 Disk Tier）
→ WSL 根分区从 78 G 扩到 200 GB
```

---

## 3. 执行步骤

### P0 扩容（Windows 管理员 PowerShell）

```powershell
wsl --shutdown
wsl --manage ZeroToSGLang --resize 200GB
```

> 若你的 WSL 版本不支持 `--manage --resize`，沿用之前扩 `F:\WSL\ZeroToSGLang\ext4.vhdx` 的方式；**vhdx 只增不缩，不要动内部数据**。

WSL 内 `/etc/wsl.conf`：

```ini
[wsl2]
memory=80GB
swap=16GB
autoMemoryReclaim=gradual
```

改完再 `wsl --shutdown` 生效。校验：`df -h /` ≥ 190 GiB，`free -g` 总量 80。

### P1 环境（不破坏现有 1.0.0 环境）

```bash
cd ~ && uv venv --python 3.12 ~/sglang-env-101 && source ~/sglang-env-101/bin/activate
export UV_HTTP_TIMEOUT=300
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
uv pip install sglang==1.0.1
```

依赖版本矩阵（清华源已核实全部可下）：

| 组件 | 版本 | 说明 |
|---|---|---|
| sglang | 1.0.1 | 硬依赖 `torch==2.15.0`（现有 2.14.1+cu130 会被替换） |
| torch | 2.15.0 | cp312 manylinux x86_64 |
| sglang-kernel | 0.4.12 | cp311-abi3 |
| flashinfer-python | 0.7.7 `[cu13]` | sm86 上可能首次 JIT 编译，慢但可用 |
| triton | 3.9.0 | 随 torch |

校验：`sglang --version` → 1.0.1；`python -c "import torch;print(torch.__version__)"` → 2.15.0。

### P2 权重（ModelScope）

```bash
source ~/sglang-env-101/bin/activate && uv pip install modelscope
modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local_dir /home/dong/models/Qwen4-35B-A3B-NVFP4
```

- ModelScope 上 `nvidia/Qwen4-35B-A3B-NVFP4` **没有**，选 RadixArk 版；两份导出的张量布局相同，只差校准 scale。
- **`--quantization` 不要传**：两份 NVFP4 导出都会被自动解析成 `modelopt_mixed`。
- 校验：目录约 44 GiB，`config.json` 含 `num_experts: 256`，`quantization_config` 为 modelopt。

### P3 首启（先不带投机解码）

```bash
source ~/sglang-env-101/bin/activate && cd ~
sglang serve \
  --model-path /home/dong/models/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 30000 \
  --trust-remote-code --reasoning-parser auto --tool-call-parser auto \
  --enable-paged-experts --paged-experts-num-resident auto \
  --moe-runner-backend marlin \
  --ple-offload-embedding \
  --qsa-indexer-dtype bfloat16 \
  --disable-shared-experts-fusion \
  --mem-fraction-static 0.90 \
  --context-length 16384 --max-total-tokens 16384 \
  --max-running-requests 1 --cuda-graph-max-bs-decode 4 \
  2>&1 | tee ~/sglang-qwen4.log
```

**参数决策表**

| 参数 | 取值 | 理由 |
|---|---|---|
| `--enable-paged-experts` | 开 | 专家放不下，必须分页 |
| `--paged-experts-num-resident` | `auto`（P4 改显式 64/96/128） | auto 先给 KV 再给专家 |
| `--moe-runner-backend` | `marlin` | ModelOpt NVFP4 只支持 Marlin（W4A16，sm86 可跑） |
| `--ple-offload-embedding` | 显式开 | PLE 19 GiB 进不了显存；NVFP4 下默认不自动开 |
| `--ple-offload-backend` | `pinned`（默认） | `file` 后端 A5000 不支持 |
| `--qsa-indexer-dtype` | `bfloat16` | `fp8_e4m3` 需 SM90+ |
| `--disable-shared-experts-fusion` | 开 | 分页专家下否则启动被拒 |
| `--max-total-tokens` / `--context-length` | 16384 | **必须设**：否则 auto 按模型原生 1,048,576 tokens 留 KV，K 会塌到 top_k=8 |
| `--max-running-requests` | 1 | hybrid 模型的 mamba state pool 按请求数分配 |
| `--cuda-graph-max-bs-decode` | 4 | 图批上限 = `K // (top_k × rows)`，K=96/top_k=8 → 12，取 4 保守 |
| `--mem-fraction-static` | 0.90 | 静态预算 21.6 GiB，留 ~2.5 GiB 给激活与 Graph |
| `--paged-experts-enable-disk` | 不开 | 16.9 GiB 专家全量已能全放 pinned；开 Disk Tier 反而引入 replay 与并发约束 |

### P4 验证与 K 值调优

```bash
curl -s http://127.0.0.1:30000/v1/models
curl -s http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' -d '{
 "model":"/home/dong/models/Qwen4-35B-A3B-NVFP4",
 "messages":[{"role":"user","content":"15% 的 240 是多少？"}],
 "reasoning_effort":"off","temperature":0.7,"top_p":0.8,"max_tokens":256}'
```

启动日志会打印：`Paged experts: K=xx of 256 experts per MoE layer resident (x GiB); KV cache ...` —— **记下这行**。
然后显式 `--paged-experts-num-resident 64 / 96 / 128` 各跑 10 个请求，记录 decode tok/s 与显存占用，选性价比最高的一档。

### P5 备选优化（第二轮再上）

- **MTP 投机解码**：`--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`；注意分页专家下投机解码**必须给显式 K**，且 MTP 头的专家也要进 pinned host。
- **FP8 KV Cache**：`--kv-cache-dtype fp8_e4m3`（KV 只占 0.32 GiB，收益小，可不做）。

---

## 4. Paged Experts 工作原理（读源码要点）

1. **加载期**：每层专家张量只建 **K 行**（不是 E=256 行）；权重加载被重定向成「等待视图」，从 mmap 的 checkpoint 直接读进 **pinned host store**（E 全量），checkpoint 不在显存旁留副本。
2. **运行期**：本步路由命中的不同专家切成 **wave**（每 wave ≤ K），已在槽内的优先，其余从 pinned host 拷进槽（LRU 淘汰）。
3. **融合**：每 wave 跑 MoE kernel（不做最终 top-k sum），各 wave 分片写入 merged buffer，最后统一 top-k 求和 → **与不分页结果一致**（非量化位级相同；Marlin 存在自身 batch 噪声）。
4. **Captured decode**：JIT kernel 在设备上做 LRU 决策并写 page-in plan，第二个 kernel 直接通过统一地址从 pinned host 读进槽位，图回放只搬运它自己决定的那批专家；pre-copy 会按下一层路由预测提前搬最多 3 个专家。
5. **K 的自动分配**：`--max-total-tokens` / `--context-length` / `--max-running-requests` 先决定 KV，静态预算的剩余部分才给专家槽。

---

## 5. 验收标准

| # | 标准 | 判定方式 |
|---|---|---|
| A1 | 服务启动成功，日志出现 K 值行 | 日志匹配 `Paged experts: K=` |
| A2 | 显存占用 ≤ 23 GiB，无 OOM | `nvidia-smi` |
| A3 | `/v1/models` 返回本地模型 | HTTP 200 |
| A4 | 中文问答正确，`reasoning_content` 与 `content` 可分离 | 人工 |
| A5 | K=64/96/128 三档 decode tok/s 有记录 | 数据表 |
| A6 | 停止后重启可复现（专家从 checkpoint 重载进 pinned） | 重启日志 |
| A7 | 现有 `~/sglang-env`（sglang 1.0.0）仍能跑 Qwen3-0.6B | 回归 |

---

## 6. 风险与回滚

| ID | 风险 | 触发信号 | 处置 |
|---|---|---|---|
| R1 | torch 2.15.0 与驱动 582.99 / CUDA 13.0 不匹配 | `import torch` 报 CUDA 错 | 新 venv 隔离，删掉即回滚 |
| R2 | flashinfer 在 sm86 JIT 编译失败 | 启动报 nvcc / 编译错 | 注意力与 GDN 退回 triton |
| R3 | Marlin 对 ModelOpt NVFP4 在 sm86 行为异常 | 数值异常 / kernel 报错 | 官方表明确 ModelOpt NVFP4 走 Marlin W4A16；若失败则本路线不通，回退 llama.cpp GGUF（社区 24 GB 方案） |
| R4 | WSL pin 上限不足 | 启动报无法 pin | memory 提到 96 GB |
| R5 | 44 GiB 下载中断 | 下载失败 | 断点续传；磁盘已扩到 200 GB |
| R6 | auto 下 K 塌到 top_k=8 | 日志 K=8 | 显式给 `--paged-experts-num-resident`，确认 `--max-total-tokens` 生效 |
| R7 | mamba state pool 挤爆显存 | 启动失败且提示 state | `--max-running-requests 1` + 调小 `--max-mamba-cache-size` |
| R8 | WSL 扩容失败 / vhdx 损坏 | 发行版起不来 | 扩容前先 `wsl --export` 备份 |

---

## 7. GitHub 源码与课程阅读清单

| 顺序 | 文件（`F:\coding\sglang-src`） | 读什么 |
|---|---|---|
| 1 | `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` | 全部硬件门禁与自动 override |
| 2 | `python/sglang/srt/layers/moe/paged_experts/sizing.py` | K 的计算公式、KV 优先顺序 |
| 3 | `python/sglang/srt/layers/moe/paged_experts/store.py`、`residency.py` | pinned host store 与 LRU 槽位 |
| 4 | `python/sglang/srt/layers/moe/paged_experts/formats.py` | ModelOpt NVFP4 / Marlin 的 scale 布局 |
| 5 | `python/sglang/srt/models/qwen4_exp.py`、`qwen4_exp_mtp.py` | 40 层 GDN/QSA 结构、MTP 头 |
| 6 | 待克隆 `sgl-project/mini-sglang` @ `9a91cfa` → `F:\coding\mini-sglang` | Part2 动手：PagedKVCache、RadixAttention、TP、投机解码 |

> 网络说明：WSL 内无 GitHub 通路，源码克隆在 Windows 侧完成；代码可放 `/mnt`，**只有权重必须留在 WSL 内**。

---

## 8. 疑问清单

| # | 问题 | 待定/已定 |
|---|---|---|
| 1 | `memory=80GB`（下限 72）还是直接 96 GB 一劳永逸？ | 已定 **80 GB** |
| 2 | `swap=16GB` 要不要设？pin 内存不可换出，但 44 GiB checkpoint 的 mmap page cache 走 swap 更稳 | 待定 |
| 3 | P0 扩容需 `wsl --shutdown`，当前跑着的 sglang 1.0.0 服务会中断，可否？ | 待确认 |
| 4 | 权重下完后是否先做一次「不带 paged experts 的失败尝试」记录报错日志，作为课程笔记素材？ | 待确认 |
| 5 | 跑通后，笔记三件套（讲义 / 实操 / 疑问清单）按哪几章写？ | 待确认 |

---

## 9. 执行记录（实测后回填）

| 日期 | 阶段 | 结果 | 卡点 |
|---|---|---|---|
| 2026-12-26 | 方案 | 完成 SDD：sglang 1.0.1 + Paged Experts + NVFP4 + PLE 卸载，判定纯配置可跑 | 待扩盘、装环境 |
