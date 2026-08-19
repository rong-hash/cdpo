# Verilog GitHub 爬虫

分三步, 每步产出 JSONL, 可独立运行、可断点续爬, 方便 scale up。

## 0. 爬取 Verilog 仓库列表

```bash
GITHUB_TOKEN=xxx python3 step0_search_repos.py \
    --output data/repos.jsonl --max-repos 100
```

- `--query` 可自定义 GitHub search 语法, 如 `"language:verilog stars:>50 pushed:>2024-01-01"`
- GitHub Search API 单查询上限 1000 条; 大规模爬取时按 stars/时间区间拆分 query 多次运行(输出自动去重、断点续爬)

## 1. 下载仓库中的 Verilog 文件

```bash
GITHUB_TOKEN=xxx python3 step1_download_files.py \
    --repos data/repos.jsonl --outdir data/raw \
    --max-repos 10 --max-files-per-repo 50
```

- 产出 `data/raw/files/` (文件本体) 和 `data/raw/files.jsonl` (元数据)
- `--offset N` 用于分片并行 (scale up)

## 2. 提取 module 级代码 + agent 判断能否独立运行

```bash
# 本地规则 + iverilog (若已安装) 兜底判断
python3 step2_extract_modules.py --files data/raw/files.jsonl \
    --output data/modules.jsonl --judge heuristic

# 接入外部 agent (通用接口, 换 agent 只改环境变量)
AGENT_CMD="kimi -p" python3 step2_extract_modules.py --judge cli-agent
```

- 以"单个文件内的全部 module"为候选单元 (单模块/多模块均可)
- 单份数据 module 数默认 ≤ 10, 超过则跳过 (可用 `--max-modules` 调整)
- `JudgeBase` 是通用接口: 实现 `judge(code) -> JudgeResult` 即可接入任意 agent
- 通过样本写入 `data/modules.jsonl`; 加 `--keep-failed` 可保留失败样本便于分析

## Scale up 建议

- step0: 按 stars/created 时间区间拆分 query, 绕过 1000 条上限
- step1: 用 `--offset` 分片, 多进程并行 (注意 GitHub API rate limit: 认证用户 5000 req/h)
- step2: 批量调用 agent 时建议并发 + 结果缓存
