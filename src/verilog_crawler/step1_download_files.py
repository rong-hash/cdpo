#!/usr/bin/env python3
"""Step 1: 从 step0 爬到的仓库中下载 Verilog 源文件。

对每个仓库调用 git trees API 递归列出文件树, 过滤 .v/.sv 文件,
通过 raw.githubusercontent.com 下载内容。产出:
  - <outdir>/files/<owner>__<repo>/<path>.v   文件本体
  - <outdir>/files.jsonl                       每行: {repo, path, local_path, size}

用法:
    GITHUB_TOKEN=xxx python3 step1_download_files.py \
        --repos data/repos.jsonl --outdir data/raw \
        --max-repos 10 --max-files-per-repo 50
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"
VERILOG_EXTS = (".v", ".sv")


class GitHubClient:
    def __init__(self, token: str):
        self.s = requests.Session()
        self.s.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })

    def get(self, url: str, **kwargs):
        for attempt in range(5):
            resp = self.s.get(url, timeout=30, **kwargs)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 403 and "rate limit" in resp.text.lower():
                reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
                wait = max(reset - int(time.time()), 5)
                print(f"[rate-limit] 等待 {wait}s ...", flush=True)
                time.sleep(wait)
                continue
            if resp.status_code in (404, 409):
                return None  # 仓库不存在/空仓库, 跳过
            print(f"[warn] {url} -> {resp.status_code}")
            time.sleep(2**attempt)
        return None


def download_repo_files(client: GitHubClient, repo: dict, outdir: Path,
                        max_files: int) -> list[dict]:
    full_name = repo["full_name"]
    branch = repo.get("default_branch") or "master"

    tree_resp = client.get(f"{API}/repos/{full_name}/git/trees/{branch}?recursive=1")
    if tree_resp is None:
        print(f"[skip] {full_name}: 无法获取文件树")
        return []

    paths = [
        t["path"] for t in tree_resp.json().get("tree", [])
        if t.get("type") == "blob" and t["path"].lower().endswith(VERILOG_EXTS)
    ]
    # 排除常见第三方/生成目录, 减少噪声
    skip_dirs = ("test/", "tests/", "tb/", "bench/", "vendor/", "third_party/", "ip/")
    src_paths = [p for p in paths if not any(s in p.lower() for s in skip_dirs)] or paths
    src_paths = src_paths[:max_files]

    repo_dir = outdir / "files" / full_name.replace("/", "__")
    records = []
    for rel in src_paths:
        raw_url = f"{RAW}/{full_name}/{branch}/{rel}"
        resp = client.get(raw_url)
        if resp is None:
            continue
        local = repo_dir / rel
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(resp.content)
        records.append({
            "repo": full_name,
            "path": rel,
            "local_path": str(local),
            "size": len(resp.content),
        })
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", default="data/repos.jsonl", help="step0 输出的仓库 JSONL")
    ap.add_argument("--outdir", default="data/raw", help="输出目录")
    ap.add_argument("--max-repos", type=int, default=10, help="最多处理多少个仓库")
    ap.add_argument("--max-files-per-repo", type=int, default=50, help="每个仓库最多下载多少个文件")
    ap.add_argument("--offset", type=int, default=0, help="从第 N 个仓库开始 (scale up 分片用)")
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("请设置 GITHUB_TOKEN 环境变量")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with open(args.repos) as f:
        repos = [json.loads(l) for l in f if l.strip()]
    repos = repos[args.offset: args.offset + args.max_repos]
    print(f"待处理仓库: {len(repos)} 个")

    client = GitHubClient(token)
    total = 0
    with (outdir / "files.jsonl").open("a") as out:
        for i, repo in enumerate(repos, 1):
            records = download_repo_files(client, repo, outdir, args.max_files_per_repo)
            for r in records:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            total += len(records)
            print(f"[{i}/{len(repos)}] {repo['full_name']}: {len(records)} 个文件", flush=True)

    print(f"[finish] 共下载 {total} 个文件 -> {outdir}")


if __name__ == "__main__":
    main()
