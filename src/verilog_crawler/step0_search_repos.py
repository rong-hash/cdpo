#!/usr/bin/env python3
"""Step 0: 爬取 GitHub 上的 Verilog 仓库列表。

使用 GitHub Search API (language:verilog) 分页搜索仓库,
结果以 JSONL 形式落盘, 供 step1 消费。支持后续 scale up (断点续爬 / 调整查询条件)。

用法:
    GITHUB_TOKEN=xxx python3 step0_search_repos.py \
        --output data/repos.jsonl --max-repos 500

    # 其它查询条件示例
    GITHUB_TOKEN=xxx python3 step0_search_repos.py \
        --query "language:verilog stars:>50" --max-repos 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

SEARCH_URL = "https://api.github.com/search/repositories"
PER_PAGE = 100  # GitHub 上限


def search_repos(token: str, query: str, max_repos: int, out_path: Path) -> int:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    # 断点续爬: 已存在的 repo 跳过
    seen: set[str] = set()
    if out_path.exists():
        with out_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    seen.add(json.loads(line)["full_name"])
        print(f"[resume] 已有 {len(seen)} 条记录, 跳过重复仓库")

    written = 0
    with out_path.open("a") as out:
        page = 1
        while written < max_repos:
            params = {
                "q": query,
                "sort": "stars",
                "order": "desc",
                "per_page": PER_PAGE,
                "page": page,
            }
            for attempt in range(5):
                resp = requests.get(SEARCH_URL, headers=headers, params=params, timeout=30)
                if resp.status_code == 200:
                    break
                if resp.status_code == 403 and "rate limit" in resp.text.lower():
                    reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
                    wait = max(reset - int(time.time()), 5)
                    print(f"[rate-limit] 等待 {wait}s ...", flush=True)
                    time.sleep(wait)
                    continue
                print(f"[warn] page={page} 状态码 {resp.status_code}: {resp.text[:200]}")
                time.sleep(2**attempt)
            else:
                print(f"[error] page={page} 重试失败, 停止")
                break

            items = resp.json().get("items", [])
            if not items:
                print("[done] 没有更多结果")
                break

            for it in items:
                name = it["full_name"]
                if name in seen:
                    continue
                seen.add(name)
                record = {
                    "full_name": name,
                    "clone_url": it["clone_url"],
                    "default_branch": it["default_branch"],
                    "stars": it["stargazers_count"],
                    "language": it.get("language"),
                    "description": it.get("description"),
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
                if written >= max_repos:
                    break

            out.flush()
            print(f"[progress] page={page} 累计写入 {written}", flush=True)
            page += 1
            # GitHub Search API 只返回前 1000 条结果
            if page > 10:
                print("[note] GitHub Search API 单查询最多 1000 条, 已达上限;"
                      " scale up 时请加时间/stars 区间拆分 query")
                break

    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="data/repos.jsonl", help="输出 JSONL 路径")
    ap.add_argument("--query", default="language:verilog", help="GitHub search query")
    ap.add_argument("--max-repos", type=int, default=100, help="本次最多爬取的仓库数")
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("请设置 GITHUB_TOKEN 环境变量")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = search_repos(token, args.query, args.max_repos, out_path)
    print(f"[finish] 本次共写入 {n} 个仓库 -> {out_path}")


if __name__ == "__main__":
    main()
