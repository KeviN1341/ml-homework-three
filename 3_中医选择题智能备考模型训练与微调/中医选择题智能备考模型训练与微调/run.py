"""中医选择题：自选模型，比较同一模型改进前后的作答。"""
import argparse
import contextlib
import hashlib
import io
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

from src import evaluate
from src.improvement_eval import _publish as publish_results
from src.improvement_eval import evaluate_method, group_code, import_reference, run_identity
from src.model import DEFAULT_MODEL
from src.student_tools import preview, verify
from src.worksheets import export_inputs

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def path(value):
    return (ROOT / Path(value).expanduser()).resolve()


def pins(with_lora=False):
    specs = {}
    files = ["requirements.txt"] + (["requirements-lora.txt"] if with_lora else [])
    for file in files:
        for line in (ROOT / file).read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#", 1)[0].strip()
            if line and not line.startswith("-r "):
                package, expected = line.split("==")
                specs[package] = expected
    return specs


def check_packages(with_lora=False):
    problems = []
    for package, expected in pins(with_lora).items():
        try:
            actual = version(package)
        except PackageNotFoundError:
            actual = "未安装"
        if actual.split("+", 1)[0] != expected:
            problems.append(f"{package}：{actual}（需要 {expected}）")
    if problems:
        file = "requirements-lora.txt" if with_lora else "requirements.txt"
        raise ValueError("课程环境未就绪：" + "；".join(problems) +
                         f"。先选择适合设备的 PyTorch，再运行 python -m pip install -r {file}。")


def check_runtime(args):
    check_packages(args.with_lora)
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if args.with_lora:
            from peft import LoraConfig
        name = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        selected = torch.device(name)
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("当前环境没有可用的 CUDA 设备")
        if torch.tensor([1., 2.], device=selected).square().sum().item() != 5:
            raise ValueError("设备计算返回了意外结果")
        label = torch.cuda.get_device_name(selected) if selected.type == "cuda" else str(selected)
    except (ImportError, OSError, RuntimeError, ValueError, AssertionError) as exc:
        raise ValueError(f"环境检查未通过：{exc}") from exc
    print("环境检查通过：" + "、".join(f"{k} {version(k)}" for k in pins(args.with_lora)) +
          f"；设备 {label}。此次检查未下载模型。")


def result_location(value, *, group=None):
    dest = path(value)
    if dest == ROOT or any(dest == ROOT / k or ROOT / k in dest.parents for k in ("data", "src", "licenses", "models")):
        raise ValueError("请把运行结果放在新的结果目录，不要写入题库、程序或模型目录。")
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        hint = "新实验请换一个 --group 组号。" if group else "如需另存，请用 --results-dir 指定新目录。"
        raise ValueError(f"结果目录已使用：{dest}。可复用已有结果；{hint}")
    return dest


def fresh_dir(value):
    dest = result_location(value)
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def input_pair(split):
    return export_inputs(DATA, split, ROOT / "results" / split / "inputs")


def method_folder(split_folder, group):
    return split_folder / "groups" / group_code(group) if group is not None else split_folder


def chosen_comparisons(folder, groups, directories):
    """显式列出的组/目录合并检查；未指定时发现本划分的默认结果和所有标准分组。"""
    if groups or directories:
        return [method_folder(folder, g) / "comparison" for g in groups or []] + [
            path(p) for p in directories or []]
    default = folder / "comparison"
    choices = [default] if default.exists() else []
    grouped = folder / "groups"
    if grouped.is_dir():
        choices.extend(p / "comparison" for p in sorted(grouped.iterdir()) if p.is_dir())
    return choices or [default]


def group_arg(value):
    try:
        return group_code(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def run_predict(args, original, prediction, *, second=None, method_file=None, adapter=None, limit=None, info_file=None):
    cmd = [sys.executable, "-B", "-X", "utf8", str(ROOT / "src/model.py"), "predict",
           "--model", str(args.model or DEFAULT_MODEL), "--device", args.device, "--precision", args.precision,
           "--batch-size", str(args.batch_size), "--max-length", str(getattr(args, "max_length", 1024)),
           "--input", str(original), "--output", str(prediction)]
    if args.revision:
        cmd += ["--revision", args.revision]
    if info_file:
        cmd += ["--model-info", str(info_file)]
    if second:
        cmd += ["--second-input", str(second[0]), "--second-output", str(second[1])]
    if method_file:
        cmd += ["--method-file", str(method_file)]
    if adapter:
        cmd += ["--adapter", str(adapter)]
    if limit:
        cmd += ["--limit", str(limit)]
    if args.offline:
        cmd += ["--offline"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1") if args.offline else None
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def file_digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(info):
    if not isinstance(info, dict) or any(not isinstance(info.get(k), str) or not info[k].strip()
                                         for k in ("base_model", "revision")):
        raise ValueError("运行记录缺少真实的基础模型名称或版本。")
    return info["base_model"].strip(), info["revision"].strip()


def check_identity(actual, expected, what):
    if expected is not None and identity(actual) != identity(expected):
        got, want = identity(actual), identity(expected)
        raise ValueError(f"{what}使用 {got[0]} @ {got[1]}，而参照是 {want[0]} @ {want[1]}。"
                         "请使用同一模型版本；若要比较另一种模型，请另取 --base。")


def read_reference(directory, split, base_key, *, required=True):
    record = directory / "run.json"
    if not record.is_file():
        if not required and not directory.exists():
            return None
        raise ValueError(f"没有找到此模型的参照记录：{record}。请先运行 reference --split {split} --base {base_key}。")
    info = json.loads(record.read_text(encoding="utf-8-sig"))
    if not isinstance(info, dict) or info.get("producer") != "tcm-course/run.py":
        raise ValueError(f"{record} 不是课程生成或登记的模型参照记录。")
    recorded_key, _, _ = run_identity(info, "reference", split, record)
    if recorded_key != base_key:
        raise ValueError(f"{record} 登记的是 {recorded_key}，与指定的模型代号 {base_key} 不匹配。")
    return info


def validation_reference(args):
    if args.split == "test":
        return read_reference(ROOT / "results" / "validation" / "references" / args.base,
                              "validation", args.base, required=False)
    return None


def runtime_settings(args, known=None):
    previous = known if known and known.get("source") == "native" else {}
    for key, default in (("device", "auto"), ("precision", "auto"), ("batch_size", 4), ("max_length", 1024)):
        if getattr(args, key, None) is None:
            setattr(args, key, previous.get(key) or default)
    args.offline = args.offline or bool(previous.get("offline"))


def predictions(args, folder):
    base = args.action == "reference"
    control = folder / "references" / args.base
    known = (validation_reference(args) if base else
             read_reference(path(args.reference_dir or control), args.split, args.base))
    adapter = path(args.adapter) if not base and args.adapter else None
    method_file = None if base else (path(args.method_file) if args.method_file else (None if adapter else ROOT / "method.py"))
    if method_file and not method_file.is_file():
        raise ValueError(f"找不到方法文件：{method_file}")
    if adapter and not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError(f"找不到可选适配器：{adapter}")
    if not args.model and known and known.get("source") == "external":
        raise ValueError("此参照来自外部程序。请同样导入预测，或显式指定兼容的 --model。")
    if not args.model and known and known.get("model_input_local") and not path(known["model_input"]).is_dir():
        raise ValueError("原来使用的本地权重目录不在此处；请用 --model 指定同一份模型的新位置。")
    args.model = args.model or (known and known.get("model_input")) or (known and known["base_model"]) or DEFAULT_MODEL
    if known and not path(args.model).is_dir():
        if known.get("model_input") == known["base_model"] and args.model != known["base_model"]:
            raise ValueError(f"此模型代号已用于 {known['base_model']}。同组请使用同一模型版本；另选模型请换 --base。")
        if args.model == known["base_model"]:
            if args.revision and re.fullmatch(r"[0-9a-fA-F]{40}", args.revision) and args.revision.lower() != known["revision"].lower():
                raise ValueError("所选提交号与参照不同；同组请使用同一模型版本。")
            args.revision = args.revision or known["revision"]
    group = None if base else args.group
    dest = result_location(args.results_dir or (control if base else method_folder(folder, group) / "method"), group=group)
    if dest.exists():
        raise ValueError(f"目录已存在：{dest}。请直接复用已有结果，或换一个未使用的目录。")
    previous_method = None
    if not base and args.split == "test":
        previous_file = method_folder(ROOT / "results" / "validation", group) / "method" / "run.json"
        if previous_file.is_file():
            previous_method = json.loads(previous_file.read_text(encoding="utf-8-sig"))
            if (not isinstance(previous_method, dict) or previous_method.get("role") != "student"
                    or previous_method.get("split") != "validation" or previous_method.get("base_key") != args.base
                    or previous_method.get("group") != group):
                raise ValueError("此正式组与同组号的验证记录不一致，请沿用定稿的模型和组号。")
            check_identity(previous_method, known, "验证实验")
            for key, file in (("method_sha256", method_file), ("adapter_sha256", adapter / "adapter_model.safetensors" if adapter else None)):
                if previous_method.get(key) != (file_digest(file) if file else None):
                    raise ValueError("当前方法文件或适配器与该组的验证记录不同；请指定已定稿的 --method-file 或 --adapter。")
    runtime_settings(args, previous_method or known)
    check_packages(with_lora=bool(adapter))
    original, shuffled = input_pair(args.split)
    tag = "base" if base else "improved"
    print(f"{args.split}：{args.base} 的{'原模型参照' if base else '自选方法'}独立回答两份无答案试卷。", flush=True)
    # 下载/运行失败或实际底座与参照不符时，不发布半套题卷。
    with tempfile.TemporaryDirectory(prefix="tcm-model-") as temp:
        scratch = Path(temp)
        ready = scratch / "results"
        ready.mkdir()
        actual_file = scratch / "model-source.json"
        run_predict(args, original, ready / f"{tag}_original.jsonl",
                    second=(shuffled, ready / f"{tag}_shuffled.jsonl"), method_file=method_file,
                    adapter=adapter, info_file=actual_file)
        actual = json.loads(actual_file.read_text(encoding="utf-8"))
        model_id, revision = identity(actual)
        check_identity(actual, known, "这次运行")
        metadata = {"producer": "tcm-course/run.py", "source": "native", "split": args.split,
                    "role": "reference" if base else "student", "base_key": args.base,
                    "base_model": model_id, "revision": revision, "model_input": str(args.model),
                    "model_input_local": path(args.model).is_dir(),
                    "backend": actual.get("backend"), "shuffle_seed": 42,
                    "device": args.device, "precision": args.precision, "batch_size": args.batch_size, "offline": args.offline,
                    "max_length": getattr(args, "max_length", 1024), "versions": {k: version(k) for k in pins(bool(adapter))}}
        if method_file:
            metadata.update(method_file=method_file.name, method_sha256=file_digest(method_file))
        if adapter:
            metadata.update(adapter_sha256=file_digest(adapter / "adapter_model.safetensors"))
        if group is not None:
            metadata["group"] = group
        (ready / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        publish_results(ready, dest)
    print(f"已保存 {model_id} @ {revision} 的两份预测和运行记录：{dest}")


def check_test_group(args, reference):
    if args.split != "test":
        return
    record = method_folder(ROOT / "results" / "validation", args.group) / "comparison" / "method.json"
    if record.is_file():
        selected = json.loads(record.read_text(encoding="utf-8-sig"))
        if not isinstance(selected, dict):
            raise ValueError(f"无法识别验证方案的记录：{record}")
        if selected.get("base_key") != args.base:
            raise ValueError(f"验证时此组使用模型代号 {selected.get('base_key')}，请沿用该代号。")
        check_identity(reference, selected, "正式组")


def smoke(args):
    runtime_settings(args)
    check_packages()
    method_file = path(args.method_file) if args.method_file else None
    if method_file and not method_file.is_file():
        raise ValueError(f"找不到方法文件：{method_file}")
    original, _ = input_pair("validation")
    parent = ROOT / "results/smoke"
    parent.mkdir(parents=True, exist_ok=True)
    for index in itertools.count(1):
        dest = parent / f"run-{index:03d}"
        try:
            dest.mkdir()
            break
        except FileExistsError:
            continue
    output = dest / "validation_predictions.jsonl"
    run_predict(args, original, output, method_file=method_file, limit=4)
    first = dict(itertools.islice(evaluate.questions(original, need_answer=False).items(), 4))
    actual = evaluate.load_records(output)
    if first.keys() != actual.keys() or any(evaluate.prediction(r, actual[k]) is None for k, r in first.items()):
        raise ValueError("试跑没有为四道验证题返回有效预测，请核对方法实现。")
    print(f"推理试跑通过：{len(first)} 道验证题，未训练模型。结果：{output}")


def baseline(args, folder):
    original, shuffled = input_pair(args.split)
    dest = fresh_dir(args.results_dir or folder / "baseline")
    first, second = dest / "predictions_original.jsonl", dest / "predictions_shuffled.jsonl"
    for questions, output in ((original, first), (shuffled, second)):
        evaluate.baseline_cmd(SimpleNamespace(train=DATA / "train.jsonl", test=questions, output=output))
    gold = DATA / (args.split + ".jsonl")
    with tempfile.TemporaryDirectory() as tmp:
        key = Path(tmp) / "key.jsonl"
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate.shuffle_cmd(SimpleNamespace(input=gold, output=key, seed=42))
            evaluate.score_cmd(SimpleNamespace(test=gold, predictions=first, paired_test=key,
                               paired_predictions=second, output=dest / "metrics.json"))
    report = json.loads((dest / "metrics.json").read_text(encoding="utf-8"))
    pair = report["paired"]["eligible_comparison"]
    print(f"{args.split} 字母基线：全卷 {report['full']['correct']}/{report['full']['total']}；"
          f"可判 {report['answerable']['total']} 题；换序对照 {pair['total']} 题。结果：{dest}")


def positive(raw):
    n = int(raw)
    if n <= 0:
        raise argparse.ArgumentTypeError("应为正整数")
    return n


def cli():
    ap = argparse.ArgumentParser(description="模型和方法自选；每个方案与同一基础模型比较，默认只使用验证集。")
    sub = ap.add_subparsers(dest="action")
    ex = sub.add_parser("preview", help="离线查看一道验证题换序前后的内容")
    ex.add_argument("--id", default="train-1200")
    env = sub.add_parser("check", help="检查模型依赖和设备，不下载、不训练")
    env.add_argument("--device", default="auto")
    env.add_argument("--with-lora", action="store_true", help="另检查可选的 PEFT 环境")
    inp = sub.add_parser("inputs", help="导出两份无答案试卷，不含映射或评分字段")
    inp.add_argument("--output-dir", help="默认 results/所选划分/inputs")
    simple = sub.add_parser("baseline", help="只按训练集字母频数答题和评分，不使用模型")
    quick = sub.add_parser("smoke", help="只用四道无标签验证题测试推理，不做训练")
    ref = sub.add_parser("reference", help="用所选模型生成未改动参照，或导入外部程序的两份参照预测")
    mine = sub.add_parser("improve", help="用自己的提示方法或可选适配器独立回答两卷")
    compare = sub.add_parser("compare", help="用参考与自选方法的两组预测统一评分，仅需标准库")
    check = sub.add_parser("verify", help="检查字母基线、每个模型的未改参照和各实验组，不训练、不评分")
    for p in (inp, simple, ref, mine, compare, check):
        p.add_argument("--split", choices=("validation", "test"), default="validation", help="默认 validation；定稿后用 test")
    for p in (simple, ref, mine, compare):
        p.add_argument("--results-dir", help="使用新的结果目录（路径相对于作业根目录或为绝对路径）")
    for p in (ref, mine, compare):
        p.add_argument("--base", type=group_arg, default="main", help="基础模型的简短代号；仅用一个模型时可省略（main）")
    for p in (quick, ref, mine, compare):
        p.add_argument("--model", help="Hub 模型名或完整本地目录；外部预测填实际的基础模型名")
        p.add_argument("--revision", help="Hub 快照版本；导入预测时填基础模型的固定版本或本地权重指纹")
    for p in (quick, ref, mine):
        p.add_argument("--device", help="auto（优先 CUDA）、cpu 或 cuda:编号；未指定时沿用参照，首次默认 auto")
        p.add_argument("--precision", choices=("auto", "fp32", "bf16"), help="未指定时沿用原设置，首次默认 auto")
        p.add_argument("--batch-size", type=positive, help="未指定时沿用原设置，首次默认 4")
        p.add_argument("--offline", action="store_true")
    for p in (quick, mine):
        p.add_argument("--method-file", help="提供 build_messages(stem, options) 的 Python 文件")
    for p in (quick, ref, mine):
        p.add_argument("--max-length", type=positive, help="输入和答案的 token 上限；未指定时沿用原设置，首次默认 1024")
    mine.add_argument("--adapter", help="可选：使用随包 Qwen3.5-0.8B 教学训练器保存的适配器")
    for p in (mine, compare):
        p.add_argument("--group", type=group_arg, help="自选方法的组号；输出在当前划分的 groups/组号/ 下")
    compare.add_argument("--name", help="报告中的方法名称，可用中文；不填则用组号")
    for p in (mine, compare):
        p.add_argument("--reference-dir", help="此基础模型的参照目录，含两套 base 预测及 run.json")
    compare.add_argument("--method-dir", help="含 improved_original.jsonl、improved_shuffled.jsonl 的学生方法目录")
    for p in (ref, compare):
        p.add_argument("--original", help="外部程序的原序预测；需同时传 --shuffled")
        p.add_argument("--shuffled", help="外部程序独立作答的换序预测")
    check.add_argument("--baseline-dir", help="当前划分的字母基线目录")
    check.add_argument("--group", type=group_arg, action="append", help="正式自选方法的组号；有几组就列几次")
    check.add_argument("--comparison-dir", action="append", help="另选 compare 结果目录，可重复；与列出的组一起检查")
    check.add_argument("--reference-dir", help="单模型提交可手选参照目录；多模型默认分别读取 references/模型代号")
    check.add_argument("--baseline-only", action="store_true")
    args = ap.parse_args()
    if not args.action:
        ap.print_help()
        return
    if args.action == "preview":
        return preview(DATA / "validation.jsonl", args.id)
    if args.action == "check":
        return check_runtime(args)
    if args.action == "smoke":
        return smoke(args)
    folder = ROOT / "results" / args.split
    if args.action in ("improve", "compare") and args.group and args.results_dir:
        ap.error("--group 会自动分配独立输出目录；如需手选输出位置，请使用 --results-dir 代替 --group。")
    if args.action == "inputs":
        files = export_inputs(DATA, args.split, path(args.output_dir or folder / "inputs"))
        print("无答案原序卷与换序卷：", *files, sep="\n")
    elif args.action == "baseline":
        baseline(args, folder)
    elif args.action == "reference" and (args.original or args.shuffled):
        if not all((args.original, args.shuffled, args.model, args.revision)):
            ap.error("导入外部参照须同时给 --original、--shuffled、--model 和 --revision。")
        check_identity({"base_model": args.model, "revision": args.revision}, validation_reference(args), "正式参照")
        dest = result_location(args.results_dir or folder / "references" / args.base)
        import_reference(path(args.original), path(args.shuffled), dest, data_dir=DATA, split=args.split,
                         base_key=args.base, model_id=args.model, model_revision=args.revision)
    elif args.action in ("reference", "improve"):
        predictions(args, folder)
    elif args.action == "compare":
        if bool(args.original) != bool(args.shuffled):
            ap.error("显式指定学生预测时，--original 与 --shuffled 需要成对使用。")
        if args.method_dir and args.original:
            ap.error("请选择 --method-dir，或用 --original 与 --shuffled 指定两份预测。")
        if not args.name and not args.group:
            ap.error("请用 --name 给自选方法命名，或用 --group 指定组号。")
        group_folder = method_folder(folder, args.group)
        method_dir = path(args.method_dir or group_folder / "method")
        reference = path(args.reference_dir or folder / "references" / args.base)
        if args.split == "test":
            control_record = read_reference(reference, args.split, args.base)
            check_identity(control_record, validation_reference(args), "正式参照")
            check_test_group(args, control_record)
        evaluate_method(original=path(args.original or method_dir / "improved_original.jsonl"),
                        shuffled=path(args.shuffled or method_dir / "improved_shuffled.jsonl"),
                        reference_dir=reference, base_key=args.base, model_id=args.model, model_revision=args.revision,
                        output_dir=path(args.results_dir or group_folder / "comparison"),
                        method_name=args.name or args.group, data_dir=DATA, split=args.split, group=args.group)
    elif args.action == "verify":
        if args.baseline_only and (args.group or args.comparison_dir or args.reference_dir):
            ap.error("--baseline-only 只查字母基线，不需要传方法组、比较目录或原模型目录。")
        dirs = [] if args.baseline_only else chosen_comparisons(folder, args.group, args.comparison_dir)
        shared = path(args.reference_dir) if args.reference_dir else None
        if not verify(DATA, path(args.baseline_dir or folder / "baseline"), dirs, split=args.split,
                      baseline_only=args.baseline_only, reference_dir=shared, references_root=folder / "references"):
            raise SystemExit(1)


if __name__ == "__main__":
    try:
        cli()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"未完成：{exc}")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode)
