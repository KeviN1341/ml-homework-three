"""无需模型的课堂工具：看一道验证题、核对逐题预测的交付格式。"""
import json
import os
from pathlib import Path
import re

from . import evaluate
from .improvement_eval import (_assert_identity, _course_record, _known_comparison,
                               group_code, model_identity, prediction_digest, run_identity)
from .model import DEFAULT_MODEL, OFFICIAL_REVISION


def preview(validation, key):
    rows = evaluate.questions(validation)
    if key not in rows:
        raise ValueError(f"验证集中没有题号 {key}；可先用 python run.py preview 看默认示例。")
    row = rows[key]
    alt = evaluate.shuffle_row(key, row, 42)
    if alt["shuffle_status"] != "shuffled":
        raise ValueError(f"{key} 不适合换序；请从验证集另选一题，或使用默认示例。")
    print(f"验证集示例：{key}（{row['domain']}）\n题干：{row['stem']}")
    for title, question in (("原序", row), ("换序", alt)):
        print(f"\n{title}：")
        for letter in evaluate.available(question):
            print(f"  {letter}. {question['options'][letter]}")
    old, new = row["answer"], alt["answer"]
    print(f"\n题库的标准答案是“{row['options'][old]}”：原序 {old}，换序 {new}。"
          "\n这是验证题的换序演示，不是模型预测。下一步：python run.py baseline --split validation。")


def _read_predictions(path, questions):
    if not path.is_file():
        raise ValueError(f"文件不存在：{path}")
    rows = evaluate.load_records(path)  # 拒绝重复题号。
    details = []
    for desc, keys in (("缺少", questions.keys() - rows.keys()), ("多出", rows.keys() - questions.keys())):
        if keys:
            details.append(f"{desc} {len(keys)} 个题号（如 {', '.join(sorted(map(str, keys))[:3])}）")
    if details:
        raise ValueError("；".join(details))
    answers, invalid = {}, []
    for ident, record in rows.items():
        value = record.get("prediction")
        if not isinstance(value, str):
            raise ValueError(f"题号 {ident} 缺少字符串字段 prediction")
        answers[ident] = value
        # 选项不足的题允许留空；其余不符合单个有效字母的预测照原规则记错。
        if (value.strip() or len(evaluate.available(questions[ident])) >= 2) and (
                evaluate.prediction(questions[ident], record) is None):
            invalid.append(ident)
    return answers, invalid


def _method_identity(directory, split):
    with (directory / "method.json").open(encoding="utf-8-sig") as stream:
        meta = json.load(stream)
    if not isinstance(meta, dict) or meta.get("split") != split:
        raise ValueError(f"method.json 的 split 应为 {split}")
    name = meta.get("method_name")
    if not isinstance(name, str) or not name.strip() or len(name.strip().splitlines()) != 1:
        raise ValueError("method.json 缺少单行非空 method_name")
    if "shuffle_seed" in meta and meta["shuffle_seed"] != 42:
        raise ValueError("method.json 的 shuffle_seed 与课程固定种子 42 不一致")
    group = meta.get("group")
    if group is not None:
        group = group_code(group)
    fields = {"base_key", "base_model", "revision"}
    legacy = not fields.intersection(meta) and meta.get("producer") != "tcm-course/compare"
    if legacy:
        identity = ("main", DEFAULT_MODEL, OFFICIAL_REVISION)
    elif fields <= meta.keys():
        identity = model_identity(meta["base_key"], meta["base_model"], meta["revision"])
    else:
        raise ValueError("method.json 必须完整记录 base_key、base_model、revision")
    hashes = meta.get("reference_prediction_sha256")
    if hashes is not None and (not isinstance(hashes, dict) or set(hashes) != {"original", "shuffled"} or
            not all(isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes.values())):
        raise ValueError("method.json 中两份底座预测的 SHA-256 摘要不完整或无效")
    return name.strip(), group, identity, hashes, legacy


def verify(data, baseline_dir, comparison_dirs, *, split="validation", baseline_only=False,
           reference_dir=None, references_root=None):
    """每种底座只查一对原样预测；各方法必须与相同模型和版本的参考逐题匹配。"""
    if split not in ("validation", "test"):
        raise ValueError("划分只支持 validation 或 test。")
    paper = evaluate.questions(Path(data) / f"{split}.jsonl")
    alternate = {k: evaluate.shuffle_row(k, row, 42) for k, row in paper.items()}
    errors = 0

    def problem(message):
        nonlocal errors
        print(f"[待处理] {message}")
        errors += 1

    def read_pair(label, directory, prefix, *, compare_to=None):
        pair = []
        for i, (order, suffix, book) in enumerate((("原序", "original", paper), ("换序", "shuffled", alternate))):
            name = f"{prefix}_{suffix}.jsonl"
            try:
                values, invalid = _read_predictions(directory / name, book)
                if compare_to is None:
                    note = f"；{len(invalid)} 条无效预测按规则记错，如 {invalid[:3]}" if invalid else ""
                    print(f"[通过] {label}・{order}：{name}，{len(values)} 个题号齐全{note}")
                elif compare_to[i] is not None:
                    diffs = [k for k in book if values[k] != compare_to[i][k]]
                    if diffs:
                        raise ValueError(f"与此底座共同参考有 {len(diffs)} 个题号的预测不同，如 {diffs[:3]}")
                    print(f"[核对] {label}・{order}：与此底座共同参考逐题一致（副本不重复计数）")
                pair.append(values)
            except (OSError, ValueError) as exc:
                problem(f"{label}・{order}：{directory / name}：{exc}")
                pair.append(None)
        return pair

    read_pair("多数选项", Path(baseline_dir), "predictions")
    total = 2
    if not baseline_only:
        if isinstance(comparison_dirs, (str, os.PathLike)):
            comparison_dirs = [comparison_dirs]
        dirs = []
        for directory in comparison_dirs or ():
            directory = Path(directory).resolve()
            if directory in dirs:
                problem(f"重复传入同一 comparison 目录：{directory}；不能重复计数。")
            else:
                dirs.append(directory)
        if not dirs:
            problem("请提供至少一个 compare 结果目录。")
        groups, identities, aliases, methods = {}, {}, {}, {}
        reference_files = ("base_original.jsonl", "base_shuffled.jsonl")
        for directory in dirs:
            try:
                name, group, identity, hashes, legacy = _method_identity(directory, split)
                key, model, rev = identity
                if group is not None:
                    if group in groups:
                        raise ValueError(f"显式组代号「{group}」与 {groups[group]} 重复；不能重复计数")
                    groups[group] = directory
                if key in identities:
                    _assert_identity(identity, identities[key], f"底座代号 {key}")
                if (model, rev) in aliases and aliases[model, rev] != key:
                    raise ValueError(f"同一模型和版本已用代号 {aliases[model, rev]}，请复用同一底座代号而非 {key}。")
                identities[key], aliases[model, rev] = identity, key
            except (OSError, ValueError) as exc:
                problem(f"{directory / 'method.json'}：{exc}")
                continue
            present = [name for name in reference_files if os.path.lexists(directory / name)]
            if len(present) == 1:
                problem(f"{directory} 的底座副本只保留了 {present[0]}；两份应同时保留，或在已有同底座参考时同时省略。")
            methods.setdefault(key, []).append((directory, hashes, legacy, len(present) == 2))
            label = f"自选「{name}」〔{group or directory}〕，底座 {key}：{model} @ {rev}"
            print(f"[方法目录] {label}：{directory}")
            read_pair(label, directory, "improved")

        if reference_dir is not None and len(identities) > 1:
            problem("多个底座不能共用单个 --reference-dir；请按底座使用 references/<代号>/ 或各自完整的参考归档。")
        for key, members in methods.items():
            identity = identities[key]
            # 明确指定的路径须有效；标准目录和各组保留的副本若存在，也必须全部一致。
            paths = []
            if reference_dir is not None and len(identities) == 1:
                paths.append(Path(reference_dir).resolve())
            if references_root is not None:
                standard = Path(references_root) / key
                if os.path.lexists(standard):
                    paths.append(standard.resolve())
            paths.extend(d for d, _, _, archived in members if archived)
            paths = list(dict.fromkeys(paths))
            if not paths:
                problem(f"底座 {key} 缺少原序、换序两份共同参考；请保留 references/{key}/ 或在一组比较目录内保留两份 base 预测。")
                continue
            common = None
            anchored = False
            for directory in paths:
                try:
                    meta = _course_record(directory)
                    if meta is not None:
                        actual = run_identity(meta, "reference", split, directory / "run.json")
                        _assert_identity(actual, identity, str(directory))
                        anchored = True
                    elif os.path.lexists(directory / "run.json"):
                        raise ValueError("无法识别参考 run.json；请使用原样参考登记记录。")
                    elif _known_comparison(directory):
                        _, _, actual, _, _ = _method_identity(directory, split)
                        _assert_identity(actual, identity, str(directory))
                        anchored = True
                except (OSError, ValueError) as exc:
                    problem(f"{directory}：{exc}")
                pair = read_pair(f"底座 {key}（{identity[1]} @ {identity[2]}）", directory, "base", compare_to=common)
                if common is None:
                    common = pair
            if common is None or any(values is None for values in common):
                continue
            actual_hashes = {order: prediction_digest(values) for order, values in zip(("original", "shuffled"), common)}
            for directory, expected, _, _ in members:
                if expected is not None:
                    if expected != actual_hashes:
                        problem(f"{directory / 'method.json'} 的参考摘要与当前底座 {key} 的预测不相符。"
                                "请提交该方法评分时实际使用的两份参考。")
                    else:
                        anchored = True
            if not anchored and not all(legacy for _, _, legacy, _ in members):
                problem(f"底座 {key} 的参考缺少来源；请保留其 run.json 或 compare 生成的 method.json 与参考摘要。")
        total = 2 * (1 + len(identities) + len(dirs))
    if errors:
        print(f"请检查上面的目录和文件。字母基线与每个 compare 结果都应来自 {split} 划分。")
        return False
    print(f"{total} 份预测文件通过自查。这里只核对预测交付与各底座的共同参考，不代替评分和错题分析。")
    return True
