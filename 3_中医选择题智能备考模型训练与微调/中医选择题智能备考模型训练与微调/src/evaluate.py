"""中医选择题课程作业：打乱选项、训练集字母基线、严格单选评分。仅用标准库。"""

import argparse
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

LETTERS = "ABCDE"

# Conservative rules for choices whose meaning changes when positions move.
# Start-of-option anchoring avoids matching phrases such as “1年以上”.
ALL_ABOVE = re.compile(
    r"^(?:以上|上述|前述|上列)\s*(?:[都均皆全]|所有|任何|各项|各条|各类|各个|各组|"
    r"选项|答案|说法|观点|内容|这[些几]|[一二两三四五0-9]+[个项条种])"
)
LETTER_REFERENCE = re.compile(
    r"选项\s*[A-E](?![A-Za-z0-9])|(?<![A-Za-z0-9])[A-E]\s*项(?:[和与或及均都皆]|$)|"
    r"(?<![A-Za-z0-9])[A-E]\s*(?:[,、/&+]|和|与|及|或|至|到|[-~])\s*"
    r"(?:选项)?[A-E](?![A-Za-z0-9])|(?<![A-Za-z0-9])[A-E]{2,5}(?=[项都均皆]|正确|错误)"
)


def load_records(path):
    """按原顺序读取，拒绝丢失或重复的 ID，而不是悄悄覆盖。"""
    records = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number} JSON 格式错误：{exc}") from exc
            key = row.get("id") if isinstance(row, dict) else None
            if type(key) not in (str, int) or (isinstance(key, str) and not key.strip()):
                raise ValueError(f"{path}:{line_number} 缺少有效的 id（字符串或整数）")
            if key in records:
                raise ValueError(f"{path}:{line_number} 重复 id：{key}")
            records[key] = row
    return records


def questions(path, *, need_answer=True):
    rows = load_records(path)
    if not rows:
        raise ValueError(f"{path} 没有题目")
    for row in rows.values():
        choices = row.get("options")
        if not isinstance(choices, dict) or any(
            k not in LETTERS or len(k) != 1 or not isinstance(v, str)
            for k, v in choices.items()
        ):
            raise ValueError(f"{path} id={row['id']}：options 应是 A–E 到选项文本的字典")
        if need_answer and not isinstance(row.get("answer"), str):
            raise ValueError(f"{path} id={row['id']} 缺少字符串 answer")
    return rows


def available(row):
    return [c for c in LETTERS if row["options"].get(c, "").strip()]


def issue(row):
    active = available(row)
    if len(active) < 2:
        return "fewer_than_two_options"
    if row["answer"] not in active:
        return "gold_option_unavailable"
    return None


def shuffle_exclusion(row):
    if issue(row):
        return "unanswerable"
    texts = [unicodedata.normalize("NFKC", row["options"][c]).strip() for c in available(row)]
    stem = unicodedata.normalize("NFKC", str(row.get("stem", "")))
    if any(ALL_ABOVE.search(t) for t in texts) or any(LETTER_REFERENCE.search(t) for t in texts + [stem]):
        return "position_dependent"
    norm = [re.sub(r"\s+", "", t).rstrip("。；;，,、.") for t in texts]
    if len(norm) != len(set(norm)):
        return "duplicate_options"
    return None


def export(path, inputs, payload, *, jsonl=False):
    if path.resolve() in {p.resolve() for p in inputs if p is not None}:
        raise ValueError("输出文件不能与任何输入文件相同")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        if jsonl:
            for row in payload:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            f.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def shuffle_row(key, row, seed):
    active = available(row)
    mapping = {c: c for c in LETTERS}
    reason = shuffle_exclusion(row)
    if not reason:
        # Each shuffle depends only on seed + id, not row order or the correct answer.
        rng = random.Random(f"{seed}:{type(key).__name__}:{key}")
        dest = active.copy()
        while True:
            rng.shuffle(dest)
            if all(old != new for old, new in zip(active, dest)):
                break
        mapping.update(zip(active, dest))
    options = {mapping[c]: text for c, text in row["options"].items()}
    return {
        **row,
        "options": {c: options[c] for c in LETTERS if c in options},
        "answer": mapping.get(row["answer"], row["answer"]),
        "shuffle_old_to_new": mapping,
        "shuffle_status": "unchanged" if reason else "shuffled",
        "exclusion_reason": reason,
        "answerability_issue": issue(row),
    }


def shuffle_cmd(args):
    rows = [shuffle_row(key, row, args.seed) for key, row in questions(args.input).items()]
    excluded = Counter(row["exclusion_reason"] for row in rows if row["exclusion_reason"])
    export(args.output, [args.input], rows, jsonl=True)
    print(json.dumps({"rows": len(rows), "seed": args.seed, "shuffled": len(rows) - sum(excluded.values()),
                      "excluded": dict(excluded)}, ensure_ascii=False))


def baseline_cmd(args):
    train = questions(args.train)
    # Neither fitting nor inference uses test labels.
    freq = Counter(row["answer"] for row in train.values() if not issue(row))
    if not freq:
        raise ValueError("训练集中没有可判的标注题")
    ranking = sorted(LETTERS, key=lambda c: (-freq[c], c))
    test = questions(args.test, need_answer=False)
    predictions = []
    for key, row in test.items():
        offered = available(row)
        pred = next((c for c in ranking if c in offered), "") if len(offered) >= 2 else ""
        predictions.append({"id": key, "prediction": pred})
    export(args.output, [args.train, args.test], predictions, jsonl=True)
    print(json.dumps({"train_label_counts": {c: freq[c] for c in LETTERS},
                      "priority": ranking, "predictions": len(predictions)}, ensure_ascii=False))


def prediction(row, pred):
    # Ignore outer whitespace only. Extra letters, prose, lowercase, empty or unoffered
    # options do not count as a valid choice.
    raw = pred.get("prediction") if pred is not None else None
    letter = raw.strip() if isinstance(raw, str) else None
    return letter if letter in available(row) else None


def block(total=0, correct=0, valid=0, missing=0):
    return {"total": total, "correct": correct,
            "accuracy": correct / total if total else None,
            "format_valid": valid, "format_valid_rate": valid / total if total else None,
            "missing_predictions": missing}


def score_records(test, preds):
    unknown = [key for key in preds if key not in test]
    if unknown:
        raise ValueError(f"发现 {len(unknown)} 个非测试集预测 id，例如 {unknown[:5]}")
    full, usable = Counter(), Counter()
    domains, missing, reasons, letters = {}, [], Counter(), {}
    for key, row in test.items():
        reason = issue(row)
        tag = str(row.get("domain") or "未分类")
        sub_full, sub_usable = domains.setdefault(tag, (Counter(), Counter()))
        absent = key not in preds
        chosen = prediction(row, preds.get(key))
        letters[key] = chosen
        if absent:
            missing.append(key)
        tick = {"total": 1, "correct": int(reason is None and chosen == row["answer"]),
                "valid": int(chosen is not None), "missing": int(absent)}
        full.update(tick)
        sub_full.update(tick)
        if reason is None:
            usable.update(tick)
            sub_usable.update(tick)
        else:
            # Reasons are disjoint: fewer than two offered options takes precedence.
            reasons[reason] += 1
    report = {
        "full": block(**full),
        "answerable": block(**usable),
        "unanswerable_reasons": dict(reasons),
        "by_domain": {d: {"full": block(**f), "answerable": block(**u)}
                      for d, (f, u) in sorted(domains.items())},
        "missing_ids": missing,
    }
    return report, letters


def paired_check(key, row, alt):
    meta = alt.get("shuffle_old_to_new")
    if not isinstance(meta, dict) or sorted(meta) != list(LETTERS) or set(meta.values()) != set(LETTERS):
        raise ValueError(f"id={key} 没有完整的一对一 shuffle_old_to_new 映射")
    if any(row.get(k) != alt.get(k) for k in ("stem", "domain")):
        raise ValueError(f"id={key} 题干或学科发生变化，无法配对")
    if any(row["options"].get(old, "") != alt["options"].get(new, "")
           for old, new in meta.items()):
        raise ValueError(f"id={key} 选项内容与映射不符")
    if meta.get(row["answer"], row["answer"]) != alt["answer"] or issue(row) != issue(alt):
        raise ValueError(f"id={key} 打乱后的标签或可判状态与原题不符")
    reason = shuffle_exclusion(row)
    if alt.get("shuffle_status") != ("unchanged" if reason else "shuffled") or alt.get("exclusion_reason") != reason:
        raise ValueError(f"id={key} 打乱资格与实际题目不符")
    active = available(row)
    if any((new != old) != (not reason and old in active) for old, new in meta.items()):
        raise ValueError(f"id={key} 原样保留或非空选项换位条件不符")
    return meta, reason


def ratio(num, den):
    return num / den if den else None


def score_cmd(args):
    test = questions(args.test)
    preds = load_records(args.predictions)
    report, original = score_records(test, preds)
    inputs = [args.test, args.predictions]
    if (args.paired_test is None) != (args.paired_predictions is None):
        raise ValueError("--paired-test 和 --paired-predictions 需要一起使用")
    if args.paired_test is not None:
        inputs += [args.paired_test, args.paired_predictions]
        alt = questions(args.paired_test)
        if alt.keys() != test.keys():
            raise ValueError("原始题和打乱题的 id 集合不同，无法配对")
        alt_preds = load_records(args.paired_predictions)
        other, shuffled = score_records(alt, alt_preds)
        excluded = Counter()
        orig_count, alt_count = Counter(), Counter()
        valid_pairs, same = 0, 0
        for key, row in test.items():
            mapping, reason = paired_check(key, row, alt[key])
            if reason:
                excluded[reason] += 1
                continue
            for count, gold, guess, pred_rows in (
                (orig_count, row["answer"], original[key], preds),
                (alt_count, alt[key]["answer"], shuffled[key], alt_preds),
            ):
                count.update({"total": 1, "correct": int(guess == gold),
                              "valid": int(guess is not None), "missing": int(key not in pred_rows)})
            if original[key] is not None and shuffled[key] is not None:
                valid_pairs += 1
                same += int(mapping[original[key]] == shuffled[key])
        orig_block, alt_block = block(**orig_count), block(**alt_count)
        eligible = orig_block["total"]
        report["paired"] = {
            "shuffled": other,
            "all_rows_accuracy_delta_pp": {
                s: round(100 * (other[s]["accuracy"] - report[s]["accuracy"]), 6)
                if report[s]["total"] else None for s in ("full", "answerable")
            },
            "excluded": {"total": sum(excluded.values()), "by_reason": dict(excluded)},
            "eligible_comparison": {
                "total": eligible, "original": orig_block, "shuffled": alt_block,
                "accuracy_delta_pp": round(100 * (alt_block["accuracy"] - orig_block["accuracy"]), 6)
                if eligible else None,
                "semantic_consistency": {
                    "both_predictions_valid": valid_pairs, "same_original_option": same,
                    "rate": ratio(same, eligible), "rate_among_both_valid": ratio(same, valid_pairs),
                },
            },
        }
    if args.output:
        export(args.output, inputs, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    shuffle = commands.add_parser("shuffle", help="仅对可安全换序的题做可重复的无固定点置换")
    shuffle.add_argument("--input", type=Path, required=True)
    shuffle.add_argument("--seed", type=int, default=42)
    shuffle.add_argument("--output", type=Path, required=True)
    shuffle.set_defaults(run=shuffle_cmd)
    base = commands.add_parser("baseline", help="以训练集可判题的字母频率预测")
    base.add_argument("--train", type=Path, required=True)
    base.add_argument("--test", type=Path, required=True)
    base.add_argument("--output", type=Path, required=True)
    base.set_defaults(run=baseline_cmd)
    score = commands.add_parser("score", help="严格评分，可配对比较原始题与打乱题")
    score.add_argument("--test", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--paired-test", type=Path)
    score.add_argument("--paired-predictions", type=Path)
    score.add_argument("--output", type=Path, help="另存完整 JSON 报告")
    score.set_defaults(run=score_cmd)
    args = ap.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError) as exc:
        ap.exit(2, f"错误：{exc}\n")


if __name__ == "__main__":
    main()

