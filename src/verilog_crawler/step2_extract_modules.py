#!/usr/bin/env python3
"""Step 2: 提取 module 级别的 Verilog, 并用 agent 判断其能否独立运行。

流程:
  1. 读取 step1 产出的 files.jsonl, 用正则从每个文件中抽取 module...endmodule 块
     (单模块、多模块文件均可, 以"文件内全部 module"为一个候选单元)。
  2. 将候选单元交给可插拔的 AgentJudge 判断"能否独立编译运行"
     (无外部 `include、无未定义的子模块引用等)。
  3. 通过的样本写入 modules.jsonl。

Agent 接口 (JudgeBase) 是通用的: 任何实现了 judge(code) -> JudgeResult
的对象都可以接入。内置两种实现:
  - HeuristicJudge: 本地规则 + (可选) iverilog 语法检查, 零依赖, 用于 smoke / 兜底。
  - CLIAgentJudge: 调用外部 agent CLI (如 kimi/claude), 通过环境变量配置:
        AGENT_CMD   例: "kimi -p" 或 "claude -p"  (代码经 stdin 传入)
    解析输出中的 PASS / FAIL 判定。scale up 时换更强的 agent 只需改环境变量。

用法:
    python3 step2_extract_modules.py --files data/raw/files.jsonl \
        --output data/modules.jsonl --judge heuristic

    # 用外部 agent 判断
    AGENT_CMD="kimi -p" python3 step2_extract_modules.py --judge cli-agent
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Verilog module 抽取
# ---------------------------------------------------------------------------

# 粗略剥离注释, 避免注释里的 "module" 干扰匹配
_LINE_COMMENT = re.compile(r"//[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_MODULE_BLOCK = re.compile(r"\bmodule\b.*?\bendmodule\b", re.DOTALL)
_MODULE_NAME = re.compile(r"\bmodule\s+([A-Za-z_]\w*)")


def strip_comments(code: str) -> str:
    code = _BLOCK_COMMENT.sub("", code)
    code = _LINE_COMMENT.sub("", code)
    return code


def _blank_comments(code: str) -> str:
    """将注释替换为等长空白(保留换行), 使位置与原文一一对应。"""

    def blank(m: re.Match) -> str:
        return "".join("\n" if c == "\n" else " " for c in m.group(0))

    code = _BLOCK_COMMENT.sub(blank, code)
    code = _LINE_COMMENT.sub(blank, code)
    return code


def extract_modules(code: str) -> list[str]:
    """从 Verilog 源码中抽取所有 module...endmodule 块(保留原文及块内注释)。

    先在"注释置空"的副本上匹配位置(避免注释里的 module/endmodule 干扰),
    再回原文按位置切片。
    """
    blanked = _blank_comments(code)
    return [code[m.start():m.end()] for m in _MODULE_BLOCK.finditer(blanked)]


# 文件级的编译指令 (`define / `timescale / `default_nettype),
# module 块内的宏可能依赖它们, 抽取时需一并带上
_TOP_DIRECTIVE = re.compile(
    r"^[ \t]*(`(?:define|timescale|default_nettype)\b[^\n]*)", re.MULTILINE
)


def extract_top_directives(code: str) -> list[str]:
    """抽取位于 module 块之外的文件级编译指令。"""
    blanked = _blank_comments(code)
    spans = [(m.start(), m.end()) for m in _MODULE_BLOCK.finditer(blanked)]

    def in_module(pos: int) -> bool:
        return any(s <= pos < e for s, e in spans)

    return [m.group(1) for m in _TOP_DIRECTIVE.finditer(blanked) if not in_module(m.start())]


def module_names(code: str) -> list[str]:
    return _MODULE_NAME.findall(strip_comments(code))


# ---------------------------------------------------------------------------
# Agent 判断接口
# ---------------------------------------------------------------------------


@dataclass
class JudgeResult:
    passed: bool
    reason: str = ""
    judge: str = ""


class JudgeBase:
    """通用 agent 判断接口。子类实现 judge() 即可接入任意 agent。"""

    name = "base"

    def judge(self, code: str) -> JudgeResult:  # pragma: no cover - interface
        raise NotImplementedError


class HeuristicJudge(JudgeBase):
    """本地规则判断, 用于 smoke test 和兜底:

    - 拒绝 `include 外部文件
    - 拒绝引用本片段中未定义的子模块
    - 若环境中有 iverilog, 追加一次真实编译检查
    """

    name = "heuristic"

    _PRIMITIVES = {"and", "or", "not", "buf", "nand", "nor", "xor", "xnor"}
    _KEYWORDS = {
        "module", "endmodule", "input", "output", "inout", "wire", "reg", "logic",
        "always", "always_ff", "always_comb", "assign", "begin", "end", "if", "else",
        "case", "endcase", "initial", "function", "endfunction", "task", "endtask",
        "parameter", "localparam", "generate", "endgenerate", "genvar", "integer",
        "posedge", "negedge", "signed", "unsigned", "typedef", "enum", "struct",
        "for", "while", "repeat", "forever", "assert", "casex", "casez", "return",
        # SystemVerilog formal / 断言相关
        "restrict", "assume", "cover", "property", "endproperty", "sequence", "endsequence", "expect",
    }
    # 形如 "foo u0 (...)" / "foo #(...) u0 (...)" 的模块例化。
    # 模块名与例化名之间必须有空白, 否则 "for ("/"while (" 这类语句会被误切为例化
    _INSTANTIATION = re.compile(
        r"^\s*([A-Za-z_]\w+)(?:\s*#\s*\(.*?\))?\s+([A-Za-z_]\w*)\s*\(",
        re.MULTILINE | re.DOTALL,
    )

    def __init__(self, use_iverilog: bool = True):
        self.iverilog = shutil.which("iverilog") if use_iverilog else None

    def judge(self, code: str) -> JudgeResult:
        clean = strip_comments(code)

        if re.search(r"`include", clean):
            return JudgeResult(False, "包含 `include 外部文件", self.name)

        defined = set(module_names(code))
        undefined = set()
        for mod, _inst in self._INSTANTIATION.findall(clean):
            if mod in self._KEYWORDS or mod in self._PRIMITIVES:
                continue
            if mod not in defined:
                undefined.add(mod)
        if undefined:
            return JudgeResult(False, f"引用未定义子模块: {sorted(undefined)}", self.name)

        if self.iverilog:
            try:
                proc = subprocess.run(
                    [self.iverilog, "-tnull", "/dev/stdin"],
                    input=code.encode(), capture_output=True, timeout=30,
                )
                if proc.returncode != 0:
                    return JudgeResult(False, f"iverilog 编译失败: {proc.stderr.decode()[:200]}", self.name)
            except (subprocess.TimeoutExpired, OSError):
                pass  # 编译器异常不否决, 交给规则判断

        return JudgeResult(True, "无外部依赖" + (", iverilog 编译通过" if self.iverilog else ""), self.name)


class CLIAgentJudge(JudgeBase):
    """通过外部 agent CLI 判断。配置环境变量 AGENT_CMD, 例如:

        AGENT_CMD="kimi -p"        # prompt 经 stdin 传入
        AGENT_CMD="claude -p"

    agent 需按要求输出以 PASS 或 FAIL 开头的判定行。
    """

    name = "cli-agent"

    PROMPT = """你是 Verilog 代码审查专家。判断下面这段 Verilog 代码能否【独立编译运行】:
即不依赖任何外部文件(无 `include)、不引用任何未在其中定义的子模块、语法完整。

只输出两行:
第一行: PASS 或 FAIL
第二行: 一句话原因

```verilog
{code}
```
"""

    def __init__(self, timeout: int = 120):
        cmd = os.environ.get("AGENT_CMD")
        if not cmd:
            raise RuntimeError("使用 cli-agent 需设置 AGENT_CMD 环境变量, 如 AGENT_CMD='kimi -p'")
        self.cmd = shlex.split(cmd)
        self.timeout = timeout

    def judge(self, code: str) -> JudgeResult:
        try:
            proc = subprocess.run(
                self.cmd,
                input=self.PROMPT.format(code=code).encode(),
                capture_output=True, timeout=self.timeout,
            )
            out = proc.stdout.decode(errors="replace")
        except (subprocess.TimeoutExpired, OSError) as e:
            return JudgeResult(False, f"agent 调用失败: {e}", self.name)

        for line in out.splitlines():
            verdict = line.strip().upper()
            if verdict.startswith("PASS"):
                return JudgeResult(True, line.strip(), self.name)
            if verdict.startswith("FAIL"):
                reason = line.strip()
                rest = out.splitlines()[1] if len(out.splitlines()) > 1 else ""
                return JudgeResult(False, f"{reason} {rest}".strip(), self.name)
        return JudgeResult(False, f"agent 输出无法解析: {out[:200]}", self.name)


JUDGES = {"heuristic": HeuristicJudge, "cli-agent": CLIAgentJudge}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", default="data/raw/files.jsonl", help="step1 输出的文件清单 JSONL")
    ap.add_argument("--output", default="data/modules.jsonl", help="通过样本的输出 JSONL")
    ap.add_argument("--judge", choices=list(JUDGES), default="heuristic", help="判断后端")
    ap.add_argument("--max-files", type=int, default=0, help="最多处理多少个文件 (0=全部)")
    ap.add_argument("--max-modules", type=int, default=10, help="单份数据最多包含的 module 数, 超过则跳过")
    ap.add_argument("--keep-failed", action="store_true", help="同时输出失败样本到 <output>.failed.jsonl")
    args = ap.parse_args()

    judge: JudgeBase = JUDGES[args.judge]()
    print(f"使用判断后端: {judge.name}")

    with open(args.files) as f:
        file_records = [json.loads(l) for l in f if l.strip()]
    if args.max_files:
        file_records = file_records[: args.max_files]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path = out_path.with_suffix(".failed.jsonl")

    n_pass = n_fail = n_skip = 0
    with out_path.open("w") as out, failed_path.open("w") as fout:
        for rec in file_records:
            try:
                code = Path(rec["local_path"]).read_text(errors="replace")
            except OSError:
                continue
            modules = extract_modules(code)
            if not modules:
                continue
            if len(modules) > args.max_modules:
                n_skip += 1
                if args.keep_failed:
                    fout.write(json.dumps({
                        "repo": rec["repo"],
                        "source_path": rec["path"],
                        "passed": False,
                        "reason": f"module 数 {len(modules)} 超过上限 {args.max_modules}",
                        "judge": "pre-filter",
                    }, ensure_ascii=False) + "\n")
                continue
            unit = "\n\n".join(extract_top_directives(code) + modules)
            result = judge.judge(unit)
            sample = {
                "repo": rec["repo"],
                "source_path": rec["path"],
                "module_names": module_names(unit),
                "code": unit,
                "passed": result.passed,
                "reason": result.reason,
                "judge": result.judge,
            }
            if result.passed:
                out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                n_pass += 1
            else:
                n_fail += 1
                if args.keep_failed:
                    fout.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"[finish] 通过 {n_pass} / 失败 {n_fail} / 跳过(module超限) {n_skip} -> {out_path}")


if __name__ == "__main__":
    main()
