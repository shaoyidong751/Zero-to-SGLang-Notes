# 学习计划

起点：2026-12-14

| # | 任务 | 天数 | 截止时间 | 状态 |
|---|---|---|---|---|
| Task 1 | Deploy Your First SGLang Server（部署你的第一个 SGLang 服务） | 1 天 | 2026-12-15 03:00 | ✅ 已完成 |
| Task 2 | Introduction to inference（推理入门） | 2 天 | 2026-12-17 03:00 | 未开始 |
| Task 3 | Introduction to GPU（GPU 入门） | 3 天 | 2026-12-20 03:00 | 未开始 |
| Task 4 | mini-sglang：推理引擎长什么样 | 2 天 | 2026-12-22 03:00 | 未开始 |
| Task 5 | Inside SGLang: The Path of a Request（概念）· 代码走读 | 5 天 | 2026-12-27 03:00 | 未开始 |

## 对应课程章节

| # | 课程原文 |
|---|---|
| Task 1 | `course-material/ch/part0/Part0-部署你的第一个SGLang服务.md` |
| Task 2 | `course-material/ch/part1/第2章_推理入门.md` |
| Task 3 | `course-material/ch/part1/第3章_GPU入门.md` |
| Task 4 | `course-material/ch/part2/第1章_mini-sglang：推理引擎长什么样.md` |
| Task 5 | `course-material/ch/part2/第2章_一个请求的旅程.md` + `第2章_一个请求的旅程_代码.md` |

## 进度记录

| 日期 | 任务 | 做了什么 | 卡点 |
|---|---|---|---|
| 2026-12-14 ~ 12-15 | Task 1 | WSL 扩容至 80G、驱动升级到 R580；用 uv 建 `~/sglang-env`，装 sglang 1.0.0 + torch 2.14.1+cu130；`sglang serve` 跑起 Qwen3-0.6B（127.0.0.1:30000）；`/health`、`/generate`、`/v1/chat/completions` 与 Python openai 客户端全部验证通过。产出 [Part0-操作手册.md](Part0-操作手册.md)、[P0心得.md](P0心得.md) | Triton 编译缺 `Python.h`（装 `python3.12-dev` + 清 `~/.triton/cache` 解决）；uv 默认 30s 超时不够下大包（设 `UV_HTTP_TIMEOUT=300`）；直连 pypi 超时（改清华源 + cu130 extra index） |
