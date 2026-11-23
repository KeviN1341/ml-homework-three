"""导出不带答案的答题文件。原序与换序使用课程统一试卷，均只保留 id、stem、options。"""
import argparse
import json
import stat
from pathlib import Path

if __package__:
    from . import evaluate
else:  # 同时支持 python src/worksheets.py 和将 src 加入导入路径的运行入口。
    import evaluate


def _encode(rows):
    return "".join(
        json.dumps({"id": row["id"], "stem": row["stem"], "options": row["options"]},
                   ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


def _already_matches(path, content):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    # 不跟随已有文件链接，也不写回学生改过的文件。
    if not stat.S_ISREG(info.st_mode) or info.st_size != len(content) or path.read_bytes() != content:
        raise ValueError(f"{path} 已存在且不是本次导出的相同文件；请指定其他输出目录。")
    return True


def export_inputs(data_dir, split, output_dir):
    """返回 (original_path, shuffled_path)；只读取指定 split，不访问另一套试卷。"""
    if split not in ("validation", "test"):
        raise ValueError("split 只支持 validation 或 test")
    data_dir = Path(data_dir).resolve()
    folder = Path(output_dir).resolve()
    if folder == data_dir:
        raise ValueError("请为无标签试卷指定独立输出目录，不要直接写入题库目录。")

    rows = evaluate.questions(data_dir / f"{split}.jsonl")
    for key, row in rows.items():
        if not isinstance(row.get("stem"), str) or not row["stem"].strip():
            raise ValueError(f"题号 {key} 缺少非空题干 stem")
    paths = (folder / "original.jsonl", folder / "shuffled.jsonl")
    contents = (_encode(rows.values()),
                _encode(evaluate.shuffle_row(key, row, 42) for key, row in rows.items()))
    pairs = tuple(zip(paths, contents))
    folder.mkdir(parents=True, exist_ok=True)

    # 先同时检查两份，遇到冲突不落下一半新试卷。已经齐全时仅做只读核对。
    if all([_already_matches(path, blob) for path, blob in pairs]):
        return paths
    lock = folder / ".worksheet-export.lock"
    try:
        with lock.open("xb"):
            pass
    except FileExistsError as exc:
        raise ValueError(f"另一项导出正在使用 {folder}，请稍后重试或选择新目录。") from exc

    created = []
    try:
        missing = [(path, blob) for path, blob in pairs if not _already_matches(path, blob)]
        for path, blob in missing:
            with path.open("xb") as stream:
                created.append(path)
                stream.write(blob)
    except BaseException:
        # 只撤回本次独占创建的文件；已经匹配的原有文件不动。
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        lock.unlink()
    return paths


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        original, shuffled = export_inputs(args.data_dir, args.split, args.output_dir)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"导出失败：{exc}\n")
    print(f"原序：{original}\n换序：{shuffled}")
