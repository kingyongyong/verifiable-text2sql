"""由原始报告与本地 --sqlite-dq 重评报告合成新口径报告。

--sqlite-dq 只改变静态检查：原判 col_not_exist、新口径下检查通过的样本才需要
重新执行。其余样本的判定与新口径无关，但本地重评时可能因机器较慢而超时
（detail 为 "interrupted"），与原服务器上的结果不同。为避免把机器速度差异混入
口径变化，这里以原始报告为准，只替换“原为 col_not_exist、重评后不再是”且
未超时的样本，再用 eval_harness.aggregate 重算汇总。

用法: python merge_dq_reports.py <原报告目录> <本地重评目录> <输出目录> TAG [TAG ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eval_harness as eh  # noqa: E402


def main():
    src, redo, dst = map(Path, sys.argv[1:4])
    dst.mkdir(parents=True, exist_ok=True)
    for tag in sys.argv[4:]:
        orig = json.loads((src / f"report_{tag}.detail.json").read_text(encoding="utf-8"))
        new = json.loads((redo / f"report_{tag}.detail.json").read_text(encoding="utf-8"))
        assert len(orig) == len(new) and all(
            a["question"] == b["question"] for a, b in zip(orig, new)), tag
        merged, took, skipped = [], 0, 0
        for a, b in zip(orig, new):
            if (a["category"] == "col_not_exist" and b["category"] != "col_not_exist"):
                if "interrupted" in str(b.get("detail", "")):
                    skipped += 1
                    merged.append(a)
                else:
                    took += 1
                    merged.append(b)
            else:
                merged.append(a)
        summary = eh.aggregate(merged, tag)
        (dst / f"report_{tag}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        (dst / f"report_{tag}.detail.json").write_text(
            json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{tag:22s} 采用重评 {took:4d} 条  超时保留原判 {skipped} 条")


if __name__ == "__main__":
    main()
