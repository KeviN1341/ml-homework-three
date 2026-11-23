"""在同一对试卷上比较学生方法与同底座的原样预测。仅用标准库。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from . import evaluate
    from .model import DEFAULT_MODEL, OFFICIAL_REVISION
else:  # python src/improvement_eval.py ...
    import evaluate
    from model import DEFAULT_MODEL, OFFICIAL_REVISION

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def group_code(value):
    """跨系统可用的单段目录名；中文方法全称另存于 method_name。"""
    if (not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value)
            or re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", value)):
        raise ValueError("组号应以小写英文字母或数字开头，仅用小写字母、数字、下划线或短横线，例如 prompt_a。")
    return value


def _path(value):
    return (ROOT / Path(value).expanduser()).resolve()


def _line(value, label):
    if not isinstance(value, str) or not value.strip() or len(value.strip().splitlines()) != 1:
        raise ValueError(f"{label} 应为单行非空文本")
    return value.strip()


def model_identity(base_key, model_id, model_revision):
    """底座代号、可复现的模型 ID 和模型版本；展示名称不参与匹配。"""
    return group_code(base_key), _line(model_id, "模型 ID"), _line(model_revision, "模型版本")


def prediction_digest(values):
    """按题号与原始预测计算摘要，忽略行序、换行符和 JSON 排版。"""
    digest = hashlib.sha256()
    for ident in sorted(values, key=lambda k: (type(k).__name__, k)):
        digest.update(json.dumps([ident, values[ident]], ensure_ascii=True, separators=(",", ":")).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _check_split(split):
    if split not in {"validation", "test"}:
        raise ValueError("split 必须是 validation 或 test")


def _assert_identity(actual, expected, where):
    if actual != expected:
        raise ValueError(f"{where} 的底座代号/模型 ID/版本为 {actual}，应为 {expected}，不能混用。")


def _course_record(directory):
    """只认课程标记或旧版课程入口的记录结构，外部程序可以有自己的 run.json。"""
    path = directory / "run.json"
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8-sig")
        meta = json.loads(text)
    except UnicodeDecodeError:
        return None
    except json.JSONDecodeError as exc:
        if "tcm-course/run.py" in text:
            raise ValueError(f"课程运行记录不是有效的 JSON：{path}") from exc
        return None
    if not isinstance(meta, dict):
        return None
    if "producer" in meta:
        return meta if meta["producer"] == "tcm-course/run.py" else None
    legacy = {"role", "split", "shuffle_seed", "base_model", "revision"} <= meta.keys() and (
        meta["base_model"] == DEFAULT_MODEL or meta["revision"] == OFFICIAL_REVISION
        or {"versions", "device", "precision", "batch_size"} <= meta.keys())
    return meta if legacy else None


def run_identity(meta, role, split, log):
    """读取原生或已登记的外部运行身份；没有底座代号的旧记录只代表固定 Qwen。"""
    if meta.get("role") != role or meta.get("split") != split:
        raise ValueError(f"{log} 记录的是 role={meta.get('role')}、split={meta.get('split')}；"
                         f"此处需要 role={role}、split={split}。")
    if meta.get("shuffle_seed") != SEED:
        raise ValueError(f"{log} 的 shuffle_seed 不是课程固定值 {SEED}。")
    if "base_key" not in meta and (meta.get("base_model"), meta.get("revision")) != (DEFAULT_MODEL, OFFICIAL_REVISION):
        raise ValueError(f"{log} 缺少底座代号，且不是旧版的固定 Qwen 运行记录。")
    if "source" in meta and meta["source"] not in ("native", "external"):
        raise ValueError(f"{log} 的 source 应为 native 或 external。")
    if role == "reference" and any(meta.get(k) is not None for k in ("method_sha256", "adapter_sha256", "group")):
        raise ValueError(f"{log} 含有自选方法、组号或适配器记录，不能当作原样参考。")
    return model_identity(meta.get("base_key", "main"), meta.get("base_model"), meta.get("revision"))


def _known_comparison(directory):
    path = directory / "method.json"
    if not path.is_file():
        return False
    try:
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeDecodeError):
        return False
    return isinstance(meta, dict) and (meta.get("producer") == "tcm-course/compare" or
            {"method_name", "split", "shuffle_seed", "questions"} <= meta.keys())


def _check_course_pair(pair, role, split, group=None):
    """返回有课程来源的模型身份/组号；独立外部源需调用方声明模型身份。"""
    directories = {file.resolve().parent for file in pair}
    records = {p: _course_record(p) for p in directories}
    if any(_known_comparison(p) for p in directories):
        raise ValueError("这是课程 compare 的评分归档；请提供原始运行产生的两份预测，不能将评分副本重登记为模型输出。")
    if all(meta is None for meta in records.values()):
        return None, group
    if len(records) != 1:
        raise ValueError("课程入口生成的原序、换序预测必须来自同一次运行的同一目录。")
    directory, meta = next(iter(records.items()))
    log = directory / "run.json"
    identity = run_identity(meta, role, split, log)
    tag = "base" if role == "reference" else "improved"
    names = [f"{tag}_original.jsonl", f"{tag}_shuffled.jsonl"]
    if [file.name for file in pair] != names:
        raise ValueError(f"{log} 对应的原序与换序文件应依次是 {'、'.join(names)}。")
    if role == "reference":
        return identity, None
    recorded = group_code(meta["group"]) if "group" in meta else None
    if group is not None and recorded != group:
        raise ValueError(f"{log} 的实验组号是 {recorded or '未分组'}，不能改记为 {group}；"
                         "请使用原组号，或在 improve 时为新实验指定组号。")
    return identity, recorded


def _predictions(path, paper):
    if not path.is_file():
        raise FileNotFoundError(f"未找到预测文件：{path}")
    rows = evaluate.load_records(path)  # Also rejects duplicate IDs.
    missing, unknown = paper.keys() - rows.keys(), rows.keys() - paper.keys()
    if missing or unknown:
        def describe(keys):
            return f"{len(keys)} 个" + (f"（如 {', '.join(sorted(map(str, keys))[:3])}）" if keys else "")
        raise ValueError(f"{path} 与所选卷的题号不一致：缺少 {describe(missing)}，多出 {describe(unknown)}")
    result = []
    for ident in paper:
        choice = rows[ident].get("prediction")
        if not isinstance(choice, str):
            raise ValueError(f"{path} 题号 {ident} 缺少字符串 prediction（未作答请填空字符串）")
        # Preserve the student's answer exactly, including empty or invalid strings.
        result.append({"id": ident, "prediction": choice})
    return result


def _score(original_paper, shuffled_paper, ready, tag):
    metrics = ready / f"{tag}_metrics.json"
    cmd = [sys.executable, "-B", "-X", "utf8", str(Path(evaluate.__file__).resolve()),
           "score", "--test", str(original_paper), "--predictions", str(ready / f"{tag}_original.jsonl"),
           "--paired-test", str(shuffled_paper), "--paired-predictions", str(ready / f"{tag}_shuffled.jsonl"),
           "--output", str(metrics)]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, encoding="utf-8")
    if proc.returncode:
        raise ValueError(f"{tag} 评分失败：{proc.stderr.strip()}")
    return json.loads(metrics.read_text(encoding="utf-8"))


def _publish(ready, dest):
    # Claim a new directory atomically; never replace even an existing empty directory.
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.mkdir(exist_ok=False)
    created = []
    try:
        for source in ready.iterdir():
            target = dest / source.name
            with source.open("rb") as inp, target.open("xb") as out:
                created.append(target)
                shutil.copyfileobj(inp, out)
    except BaseException:
        for target in created:
            target.unlink(missing_ok=True)
        if not any(dest.iterdir()):
            dest.rmdir()
        raise


def _destination(output_dir, protected_dirs, sources):
    raw_dest = ROOT / Path(output_dir).expanduser()
    dest = raw_dest.resolve()
    if os.path.lexists(raw_dest) or dest.exists():
        raise ValueError(f"已有结果保留在 {dest}；请另选一个未使用的结果目录或实验组号。")
    for protected in (*protected_dirs, ROOT / "data", ROOT / "src", ROOT / "models", ROOT / "licenses"):
        if dest == protected or protected in dest.parents or dest in protected.parents:
            raise ValueError(f"结果目录不能与题库、程序、模型或参照目录重合或互相包含：{protected}")
    for file in sources:
        path = file.resolve()
        if dest == path or path in dest.parents or dest in path.parents:
            raise ValueError(f"结果目录不能与预测输入重合：{path}")
    return dest


def _same_file(a, b):
    return a.resolve() == b.resolve() or (a.is_file() and b.is_file() and a.samefile(b))


def _check_separate(pair):
    if _same_file(*pair):
        raise ValueError("原序和换序预测必须是两个不同文件")


def import_reference(original, shuffled, output_dir, *, data_dir, split, base_key, model_id, model_revision):
    """登记独立程序对两份无标签卷子的原样预测；不改写输入、不运行模型。"""
    _check_split(split)
    identity = model_identity(base_key, model_id, model_revision)
    data = _path(data_dir or "data")
    pair = (_path(original), _path(shuffled))
    _check_separate(pair)
    dest = _destination(output_dir, (data,), pair)
    recorded, _ = _check_course_pair(pair, "reference", split)
    if recorded is not None:
        _assert_identity(recorded, identity, "待登记的参考运行")
    paper = evaluate.questions(data / f"{split}.jsonl", need_answer=False)
    with tempfile.TemporaryDirectory(prefix="tcm-reference-") as temp:
        ready = Path(temp)
        for order, source in zip(("original", "shuffled"), pair):
            evaluate.export(ready / f"base_{order}.jsonl", [], _predictions(source, paper), jsonl=True)
        metadata = {"producer": "tcm-course/run.py", "role": "reference", "source": "external",
                    "base_key": identity[0], "base_model": identity[1], "revision": identity[2],
                    "split": split, "shuffle_seed": SEED}
        evaluate.export(ready / "run.json", [], metadata)
        _publish(ready, dest)
    return dest


def evaluate_method(*, original, shuffled, output_dir, method_name, reference_dir=None, data_dir=None,
                    split="validation", group=None, base_key="main", model_id=None, model_revision=None):
    """评分学生方法和同底座原样预测，返回新目录。外部方法必须声明模型 ID 和版本。"""
    _check_split(split)
    method_name = _line(method_name, "方法名称")
    base_key = group_code(base_key)
    if group is not None:
        group = group_code(group)
    data = _path(data_dir or "data")
    split_dir = ROOT / "results" / split
    default = split_dir / "references" / base_key
    if base_key == "main" and not default.exists() and (split_dir / "reference").is_dir():
        default = split_dir / "reference"  # 旧版的原生 Qwen 记录仍可比。
    reference = _path(reference_dir or default)
    sources = {"base": (reference / "base_original.jsonl", reference / "base_shuffled.jsonl"),
               "improved": (_path(original), _path(shuffled))}
    for pair in sources.values():
        _check_separate(pair)
    if any(_same_file(candidate, shared) for candidate in sources["improved"] for shared in sources["base"]):
        raise ValueError("学生方法请提供自己生成的预测文件，不能把底座参考文件直接用作方法输出。")
    dest = _destination(output_dir, (data, reference), (*sources["base"], *sources["improved"]))
    reference_id, _ = _check_course_pair(sources["base"], "reference", split)
    if reference_id is None:
        raise ValueError(f"{reference} 没有可识别的课程参考运行记录 run.json；请先生成或登记此底座的原样参考。")
    if reference_id[0] != base_key:
        raise ValueError(f"需要底座代号 {base_key}，但参考目录 {reference} 登记的是 {reference_id[0]}。")
    recorded, group = _check_course_pair(sources["improved"], "student", split, group)
    if (model_id is None) != (model_revision is None):
        raise ValueError("模型 ID 和版本需要同时指定。")
    declared = None if model_id is None else model_identity(base_key, model_id, model_revision)
    if recorded is None and declared is None:
        raise ValueError("外部方法没有课程运行记录，请用 --model、--revision 声明实际使用的底座模型和版本。")
    for identity in (recorded, declared):
        if identity is not None:
            _assert_identity(identity, reference_id, "学生方法")
    # Validation mode reads only validation.jsonl. Rebuild the paired paper per ID
    # from seed 42 instead of trusting a mutable shuffled file or touching another split.
    paper = evaluate.questions(data / f"{split}.jsonl")
    reports, reference_hashes = {}, {}
    with tempfile.TemporaryDirectory(prefix="tcm-score-") as temp:
        work = Path(temp)
        ready = work / "results"
        ready.mkdir()
        # Keep the actual shuffled grading key with the completed comparison, never in model inputs.
        p0, p1 = work / "original_questions.jsonl", ready / "scoring_key.jsonl"
        evaluate.export(p0, [], paper.values(), jsonl=True)
        evaluate.export(p1, [], (evaluate.shuffle_row(k, row, SEED) for k, row in paper.items()), jsonl=True)
        for tag, pair in sources.items():
            for order, source in zip(("original", "shuffled"), pair):
                rows = _predictions(source, paper)
                evaluate.export(ready / f"{tag}_{order}.jsonl", [], rows, jsonl=True)
                if tag == "base":
                    reference_hashes[order] = prediction_digest({r["id"]: r["prediction"] for r in rows})
            reports[tag] = _score(p0, p1, ready, tag)
        info = {"producer": "tcm-course/compare", "method_name": method_name, "split": split,
                "shuffle_seed": SEED, "questions": len(paper), "base_key": base_key,
                "base_model": reference_id[1], "revision": reference_id[2],
                "reference_prediction_sha256": reference_hashes}
        if group is not None:
            info["group"] = group
        evaluate.export(ready / "method.json", [], info)
        _publish(ready, dest)
    print(f"对照底座 [{base_key}]：{reference_id[1]} @ {reference_id[2]}")
    for tag, label in (("base", "此底座原样参考"), ("improved", method_name)):
        report = reports[tag]
        eligible = report["paired"]["eligible_comparison"]
        print(f"{label}：全卷原序 {report['full']['correct']}/{report['full']['total']}；"
              f"可换序 {eligible['total']} 题，原序答对 {eligible['original']['correct']}，"
              f"换序答对 {eligible['shuffled']['correct']}。")
    base = reports["base"]["paired"]["eligible_comparison"]
    candidate = reports["improved"]["paired"]["eligible_comparison"]
    if base["total"]:
        differences = [(label, 100 * (candidate[group][metric] - base[group][metric]))
                       for label, group, metric in (("原序准确率", "original", "accuracy"),
                                                    ("换序准确率", "shuffled", "accuracy"),
                                                    ("内容一致率", "semantic_consistency", "rate"))]
        print(f"同一批 {base['total']} 题，自选方法相对同底座原样参考的变化（百分点）："
              + "，".join(f"{label} {delta:+.2f}" for label, delta in differences) + "。")
    print(f"{'验证集' if split == 'validation' else '测试集'}结果目录：{dest}\n"
          "提交预测后的逐题分析可使用其中的 scoring_key.jsonl 核对换序答案。")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, help="学生方法的原序预测 JSONL")
    parser.add_argument("--shuffled", required=True, help="同一方法的换序预测 JSONL")
    parser.add_argument("--method-name", required=True, help="一句话的方法名称")
    parser.add_argument("--group", help="可选的实验组号，记录在 method.json 中")
    parser.add_argument("--base-key", default="main", help="底座代号，默认 main")
    parser.add_argument("--model", dest="model_id", help="外部方法实际使用的底座模型 ID")
    parser.add_argument("--revision", dest="model_revision", help="外部方法实际使用的模型版本")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--reference-dir", help="同底座参考目录，默认 results/<split>/references/<底座代号>")
    parser.add_argument("--results-dir", "--output-dir", dest="output_dir", required=True, help="全新结果目录")
    try:
        evaluate_method(**vars(parser.parse_args()))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"错误：{exc}\n")


if __name__ == "__main__":
    main()

