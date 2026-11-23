"""中医选择题：给选定的纯文本语言模型评分；默认 Qwen3.5-0.8B，另有该固定模型的 LoRA 示例。

推理比较候选字母各 token 的条件对数概率之和，不读取标准答案，也不自由生成。
训练只对字母 token 求交叉熵。默认项目内相对路径不依赖启动命令的目录。
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import random
import runpy
import time
from importlib.metadata import version
from pathlib import Path

if __package__:
    from . import text_backend
else:
    import text_backend

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B"
OFFICIAL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SHARD = "model.safetensors-00001-of-00001.safetensors"
# 固定后训练版本的文件摘要。Base 版即使架构一样，也不能替代本次对照的权重。
OFFICIAL_FILES = {
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "model.safetensors.index.json": "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
    SHARD: "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
}
LETTERS = "ABCDE"
SYSTEM = "你正在完成中医单项选择题。根据题干，在列出的有效选项中选择一个。只回答选项字母。"


def project_path(path):
    return (ROOT / Path(path).expanduser()).resolve()


def nonempty_options(row):
    opts = row["options"]
    if not isinstance(opts, dict):
        raise ValueError(f'{row["id"]}: options 必须是 A–E 字典')
    result = {}
    for letter in LETTERS:
        value = opts.get(letter, "")
        if value is not None and not isinstance(value, str):
            raise ValueError(f'{row["id"]}: 选项 {letter} 不是文本')
        if value and value.strip():
            result[letter] = value.strip()
    return result


def load_rows(path, labeled):
    """推理只保留 id/stem/options；即使文件有答案，也不读取或验证该字段。"""
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                ident, stem = obj["id"], obj["stem"]
                if type(ident) not in (str, int) or not str(ident).strip() or str(ident) in seen:
                    raise ValueError("id 重复或无效")
                if not isinstance(stem, str):
                    raise ValueError("stem 必须为文本")
                row = {"id": ident, "stem": stem.strip(), "options": nonempty_options(obj)}
                if labeled:
                    answer = obj["answer"]
                    if len(row["options"]) < 2 or answer not in row["options"]:
                        raise ValueError("训练/验证行至少需两个有效选项，且标注字母必须对应非空项")
                    row["answer"] = answer
                seen.add(str(ident))
                rows.append(row)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not rows:
        raise ValueError(f"没有题目：{path}")
    return rows


def messages(stem, options):
    choices = "\n".join(f"{key}. {value}" for key, value in options.items())
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"题干：{stem}\n选项：\n{choices}\n请只回答一个选项字母。"}]


def load_message_builder(path):
    """仅自选预测显式加载；一份试卷一个模块实例。"""
    if not path.is_file() or path.suffix.lower() != ".py":
        raise ValueError(f"--method-file 应指向存在的 Python 文件：{path}")
    try:
        builder = runpy.run_path(str(path))["build_messages"]
        inspect.signature(builder).bind("题干", {"A": "甲", "B": "乙"})
    except Exception as exc:
        raise ValueError(f"{path} 需提供可用的 build_messages(stem, options)：{exc}") from exc

    def checked(stem, options):
        try:
            result = builder(stem, dict(options))
        except Exception as exc:
            raise ValueError(f"{path.name} 的 build_messages 执行失败：{exc}") from exc
        if not isinstance(result, list) or not result:
            raise ValueError(f"{path.name} 的 build_messages 应返回非空的消息列表")
        roles = []
        for item in result:
            if (not isinstance(item, dict) or set(item) != {"role", "content"}
                    or not isinstance(item["content"], str) or not item["content"].strip()):
                raise ValueError(f"{path.name} 每条消息应只含 role 和非空文本 content")
            roles.append(item["role"])
        if roles[0] == "system":
            roles = roles[1:]
        if (not roles or roles[-1] != "user"
                or any(role != ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(roles))):
            raise ValueError(f"{path.name} 可先给一条 system，之后 user / assistant 交替，最后一条须为 user")
        return result

    return checked


def letter_tokens(tokenizer):
    native = getattr(tokenizer, "_course_native_answers", None)
    if native is not None:
        return native  # 已从此模型真实的 assistant 作答边界逐一取得。
    # 添加答案的边界在聊天模板的 assistant 提示之后；不把答案与提示重新分词。
    tokens = {c: tokenizer.encode(c, add_special_tokens=False) for c in LETTERS}
    unknown = getattr(tokenizer, "unk_token_id", None)
    if (any(not ids or unknown in ids for ids in tokens.values())
            or len({tuple(ids) for ids in tokens.values()}) != len(LETTERS)):
        raise ValueError("当前 tokenizer 不能区分所有 A–E 候选答案")
    if any(tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != c
           for c, ids in tokens.items()):
        raise ValueError("当前 tokenizer 不能将候选词元准确还原为 A–E")
    return tokens


def encode_prefix(row, tokenizer, tokens, max_length, message_builder=None):
    """给所有有效候选预留相同空间，与金标无关。超长时仅截题干中段，保留完整选项。"""
    room = max_length - max(len(tokens[c]) for c in row["options"])
    build = messages if message_builder is None else message_builder

    def encode(stem):
        dialog = build(stem, row["options"])
        if getattr(tokenizer, "_course_native_answers", None) is not None:
            return text_backend.native_prefix(tokenizer, dialog, tokens)
        ids = tokenizer.apply_chat_template(dialog, tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False, return_dict=False)
        if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids):
            raise ValueError("聊天模板没有生成单条纯文本词元序列")
        return ids

    full = encode(row["stem"])
    if len(full) <= room:
        return full, False
    stem = row["stem"]
    mark = "〔中段省略〕"

    def shortened(n):
        head, tail = (n + 1) // 2, n // 2
        return stem[:head] + mark + (stem[-tail:] if tail else "")

    best = encode(shortened(0))
    if len(best) > room:
        raise ValueError(f'{row["id"]}: --max-length={max_length} 容不下提示与完整选项，请缩短提示或增大上限')
    lo, hi = 1, max(0, len(stem) - 1)
    while lo <= hi:
        mid = (lo + hi) // 2
        attempt = encode(shortened(mid))
        if len(attempt) <= room:
            best, lo = attempt, mid + 1
        else:
            hi = mid - 1
    return best, True


def native_cuda_bf16(torch, device):
    """只使用所选 GPU 的原生 BF16；能创建 BF16 张量并不代表硬件原生支持。"""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    with torch.cuda.device(device):
        probe = getattr(torch.cuda, "is_bf16_supported", None)
        if probe is not None:
            try:
                return probe(including_emulation=False)
            except TypeError:
                pass  # 较旧版本没有 including_emulation，按 CUDA 与设备能力判断。
        cuda_version = getattr(torch.version, "cuda", None)
        return (bool(cuda_version) and int(cuda_version.split(".")[0]) >= 11
                and torch.cuda.get_device_capability(device)[0] >= 8)


def verify_snapshot(name, revision, cfg, offline):
    """课程只接受固定官方快照（本地目录可改名）；按字节校验，不能用同结构的 Base 权重。"""
    from transformers.utils import cached_file

    expected = {"num_hidden_layers": 24, "hidden_size": 1024, "vocab_size": 248320,
                "num_attention_heads": 8, "num_key_value_heads": 2}
    if any(getattr(cfg, key, None) != val for key, val in expected.items()) or list(cfg.layer_types) != (
            ["linear_attention"] * 3 + ["full_attention"]) * 6:
        raise ValueError("该检查点不是本作业要求的 Qwen3.5-0.8B 语言架构")

    paths = {}
    print("正在核对固定版本的分词器和模型权重文件。", flush=True)
    for filename, required in OFFICIAL_FILES.items():
        if revision is None:
            path = Path(name) / filename
        else:
            path = Path(cached_file(name, filename, revision=revision, local_files_only=offline))
        if not path.is_file():
            raise ValueError(f"本地快照缺少 {filename}；请下载指定版本的完整官方文件")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != required:
            raise ValueError(f"{filename} 不匹配指定版本的官方 Qwen3.5-0.8B；请核对下载版本及文件完整性")
        paths[filename] = path
    return paths


def checkpoint_audit(model, report, paths, revision, torch):
    """核对所有文本参数的来源，并将几处实际张量与原始 safetensors 数值直接比较。"""
    from safetensors import safe_open

    tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    missing = set(report["missing_keys"])
    if tied:  # 官方文件只存一份词嵌入，输出头和它共享同一个 Parameter。
        missing.discard("lm_head.weight")
    auxiliary = ("model.visual.", "visual.", "mtp.", "model.mtp.")
    unexpected = [k for k in report["unexpected_keys"] if not k.startswith(auxiliary)]
    bad = [*map(str, sorted(missing)), *unexpected, *map(str, report["mismatched_keys"]), *report["error_msgs"]]
    if bad:
        raise ValueError("语言权重载入不完整，停止使用该模型：" + "；".join(bad[:8]))

    sources = json.loads(paths["model.safetensors.index.json"].read_text(encoding="utf-8"))["weight_map"]

    params = dict(model.named_parameters())
    mapped = {}
    for key, param in params.items():
        if param.is_meta:
            raise ValueError(f"文本参数 {key} 尚未实际载入")
        compound = "model.language_model." + key[len("model."):] if key.startswith("model.") else key
        source = next((s for s in (compound, key) if s in sources), None)
        if source is None:
            raise ValueError(f"原始权重中找不到文本参数 {key}；拒绝使用随机初始化的权重")
        mapped[key] = source
    extra = set(k for k in sources if k.startswith("model.language_model.")) - set(mapped.values())
    if extra:
        raise ValueError("检查点有未映射的语言参数：" + "、".join(sorted(extra)[:8]))
    probes = ["model.embed_tokens.weight", "model.norm.weight"]
    for suffix in (".self_attn.q_proj.weight", ".linear_attn.in_proj_qkv.weight"):
        first = next((k for k in params if k.endswith(suffix)), None)
        if first:
            probes.append(first)
    digest = hashlib.sha256()
    for key in probes:
        param, source = params[key], mapped[key]
        with safe_open(str(paths[sources[source]]), framework="pt", device="cpu") as handle:
            # 无需再载入整层：比较左上角数值；维度及其余全部参数已由加载报告和键名逐一核对。
            selection = tuple(slice(0, min(4, n)) for n in param.shape)
            raw = handle.get_slice(source)[selection].contiguous()
            if not torch.equal(param.detach()[selection].cpu(), raw.to(dtype=param.dtype)):
                raise ValueError(f"文本参数 {key} 与原始权重数值不符")
            digest.update(key.encode("utf-8"))
            digest.update(raw.view(torch.uint8).numpy().tobytes())
    return {"model_class": type(model).__name__, "verified_language_tensors": len(mapped),
            "auxiliary_checkpoint_tensors": sum(k.startswith(auxiliary) for k in sources),
            "shared_input_output_embeddings": tied, "probe_names": probes,
            "probe_sha256": digest.hexdigest(), "source_kind": "official_hub" if revision else "local_directory",
            "source_revision": revision, "verified_against_official_revision": OFFICIAL_REVISION,
            "official_weights_sha256": OFFICIAL_FILES[SHARD]}


def language_targets(base):
    """只适配语言骨干 full_attention 层的 q/v；线性注意力的合并投影不在本实验内。"""
    names = dict(base.named_modules())
    kinds = list(base.config.layer_types)
    targets = [f"model.layers.{i}.self_attn.{p}" for i, kind in enumerate(kinds) if kind == "full_attention"
               for p in ("q_proj", "v_proj")]
    if not targets or any(t not in names for t in targets):
        raise ValueError("当前文本模型没有预期的完整注意力 q/v 投影，不能用于本实验")
    return targets


def verify_lora_scope(model, targets, training):
    found = {n.removeprefix("base_model.model.") for n, layer in model.named_modules()
             if "default" in getattr(layer, "lora_A", {})}
    if found != set(targets):
        raise ValueError("实际 LoRA 注入位置与完整注意力语言层的 q/v 清单不一致")
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if training and (len(trainable) != 2 * len(targets)
                     or any(".lora_A." not in n and ".lora_B." not in n for n in trainable)):
        raise ValueError("发现非预期的可训练参数，停止训练")
    if not training and trainable:
        raise ValueError("推理适配器意外启用了可训练参数")


def verify_saved_adapter(model, adapter, targets, torch):
    """避免 PEFT 对缺失适配器权重只发警告：逐个检查实际恢复的 A/B 矩阵。"""
    from peft import get_peft_model_state_dict
    from safetensors import safe_open
    verify_lora_scope(model, targets, training=False)
    restored = get_peft_model_state_dict(model, save_embedding_layers=False)
    with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        if set(f.keys()) != set(restored) or len(restored) != 2 * len(targets):
            raise ValueError("适配器缺少 A/B 矩阵或含有不属于本实验的参数")
        for key, tensor in restored.items():
            saved = f.get_tensor(key)
            if not torch.equal(tensor.detach().cpu(), saved.to(dtype=tensor.dtype)):
                raise ValueError(f"重新加载的适配器参数 {key} 与保存文件不一致")


def load_runtime(args, adapter=None):
    needs_peft = args.command == "train" or adapter is not None
    requested = getattr(args, "revision", None)
    if requested is not None and not requested.strip():
        raise ValueError("--revision 不能为空")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        import torch
        from transformers import AutoConfig
    except ImportError as exc:
        needed = "requirements-lora.txt" if needs_peft else "requirements.txt"
        raise SystemExit(f"缺少模型运行依赖（{exc}），请运行 python -m pip install -r {needed}。")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("指定了 CUDA，但当前 PyTorch 未发现可用的 CUDA GPU；可用 --device cpu")
    use_bf16 = native_cuda_bf16(torch, device)
    if args.precision == "bf16" and not use_bf16:
        raise ValueError("bf16 模式需要支持 BF16 的 CUDA GPU；改用 --precision auto")
    dtype = torch.bfloat16 if args.precision == "bf16" or (args.precision == "auto" and use_bf16) else torch.float32
    recorded = None
    if adapter is not None:
        conf = adapter / "adapter_config.json"
        if not conf.is_file():
            raise ValueError(f"未发现 LoRA 适配器：{conf}")
        recorded = json.loads(conf.read_text(encoding="utf-8"))["base_model_name_or_path"]
    name = args.model or recorded or DEFAULT_MODEL
    official_id = name == DEFAULT_MODEL
    local = project_path(name)
    if local.exists() or str(name).startswith(("./", "../", ".\\", "..\\")) or Path(name).is_absolute():
        if not local.is_dir():
            raise ValueError(f"本地基础模型目录不存在：{local}")
        name = str(local)
    else:
        local = None
    if official_id and requested is not None and requested != OFFICIAL_REVISION:
        raise ValueError(f"课程默认的 {DEFAULT_MODEL} 固定为 {OFFICIAL_REVISION}；请省略 --revision 或使用此提交号")
    if needs_peft and not official_id and local is None:
        raise text_backend.incompatible(f"随包 LoRA 示例只用于固定的 {DEFAULT_MODEL}")
    revision = None if local is not None else (OFFICIAL_REVISION if official_id else requested)
    print(f"model={name}  device={device}  dtype={dtype}", flush=True)
    kwargs = {"local_files_only": args.offline or local is not None, "trust_remote_code": False}
    if revision:
        kwargs["revision"] = revision
    try:
        config = AutoConfig.from_pretrained(name, **kwargs)
    except (OSError, ValueError, ImportError, TypeError, KeyError) as exc:
        raise text_backend.incompatible(f"无法读取 {name} 的原生 Transformers 配置：{exc}") from exc
    # 只把配置字节吻合的本地副本送入官方完整审计；其他尺寸的复合模型不会被当作 0.8B。
    fixed_local = (local is not None and config.model_type == "qwen3_5" and (local / "config.json").is_file()
                   and hashlib.sha256((local / "config.json").read_bytes()).hexdigest() == OFFICIAL_FILES["config.json"])
    fixed = official_id or fixed_local
    if not fixed:
        if needs_peft:
            raise text_backend.incompatible(f"随包 LoRA 训练和适配器重载只用于固定的 {DEFAULT_MODEL}")
        try:
            model, tok, pad, tail_key = text_backend.load_native(name, local, requested, config, dtype,
                                                                 args.offline, messages)
        except (OSError, ValueError, ImportError, TypeError, KeyError, AttributeError, NotImplementedError) as exc:
            if isinstance(exc, ValueError) and text_backend.EXTERNAL in str(exc):
                raise
            raise text_backend.incompatible(f"不能用内置纯文本入口加载 {name}：{exc}") from exc
        print(f"已核对自选模型 {model.course_model_info['base_model']}，版本 {model.course_model_info['revision']}。",
              flush=True)
        model.to(device)
        return torch, model, tok, pad, device, tail_key, name
    if requested is not None and requested != OFFICIAL_REVISION:
        raise ValueError(f"本地官方快照按文件核验；请省略 --revision 或填写固定提交号 {OFFICIAL_REVISION}")
    try:
        from transformers import AutoTokenizer, Qwen3_5ForCausalLM
        if needs_peft:
            import peft
    except ImportError as exc:
        needed = "requirements-lora.txt" if needs_peft else "requirements.txt"
        raise SystemExit(f"缺少模型运行依赖（{exc}），请运行 python -m pip install -r {needed}。")
    text_config = config.text_config if config.model_type == "qwen3_5" else config
    if text_config.model_type != "qwen3_5_text":
        raise ValueError("本作业需要 Qwen3.5 的纯文本骨干或包含该骨干的官方检查点")
    try:
        paths = verify_snapshot(name, revision, text_config, args.offline)
    except (OSError, ValueError) as exc:
        if local is None:
            raise
        raise text_backend.incompatible(f"本地 Qwen3.5 复合检查点未通过课程固定快照核验：{exc}") from exc
    tok = AutoTokenizer.from_pretrained(name, **kwargs)
    if not tok.chat_template:
        raise ValueError("缺少 Qwen3.5 的 chat_template.jinja；请使用包含分词器的完整模型目录")
    rendered = tok.apply_chat_template(messages("模板检查", {"A": "甲", "B": "乙"}), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    if not rendered.rstrip().endswith("</think>"):
        raise ValueError("聊天模板未产生 Qwen3.5 非思考作答前缀，请检查 chat_template.jinja")
    answers = letter_tokens(tok)
    prefix_tokens = tok.encode(rendered, add_special_tokens=False)
    if any(tok.encode(rendered + c, add_special_tokens=False) != prefix_tokens + answers[c] for c in LETTERS):
        raise ValueError("答案词元与提示结尾发生合并；请使用与官方检查点匹配的分词器")
    pad = getattr(tok, "pad_token_id", None)
    if pad is None:
        pad = getattr(tok, "eos_token_id", None)
    if not isinstance(pad, int):
        raise ValueError("当前分词器缺少可用的 padding/EOS token ID")
    # 直接使用刚核验的快照。Transformers 会优先选择同目录的单文件 model.safetensors；
    # 官方快照只有 index 与指定分片，拒绝让额外文件覆盖它。
    weights_dir = paths["model.safetensors.index.json"].parent
    if (weights_dir / "model.safetensors").exists() or paths[SHARD].parent != weights_dir:
        raise ValueError("请使用独立、完整的官方快照目录；其中不能混入其他单文件模型或异处的分片")
    # v5.3.0 根据 qwen3_5_text 转换 model.language_model.* → model.*；不实例化视觉分支。
    model, report = Qwen3_5ForCausalLM.from_pretrained(
        str(weights_dir), config=text_config, dtype=dtype, use_safetensors=True,
        output_loading_info=True, local_files_only=True)
    audit = checkpoint_audit(model, report, paths, revision, torch)
    audit["template_sha256"] = hashlib.sha256(tok.get_chat_template().encode("utf-8")).hexdigest()
    audit["answer_tokens"] = answers
    audit["enable_thinking"] = False
    model.course_checkpoint = audit
    model.name_or_path = model.config.name_or_path = name
    print(f"已核验 {audit['verified_language_tensors']} 个语言权重；"
          f"检查点中的 {audit['auxiliary_checkpoint_tensors']} 个视觉/MTP 张量不参与本实验。", flush=True)
    tail_key = "logits_to_keep" if "logits_to_keep" in inspect.signature(model.forward).parameters else None
    if adapter is not None:
        history_file = adapter / "training_history.json"
        if not history_file.is_file():
            raise ValueError("适配器缺少本作业的训练记录；请使用 train 输出的完整目录")
        previous = json.loads(history_file.read_text(encoding="utf-8"))["checkpoint_verification"]
        for key in ("official_weights_sha256", "probe_sha256", "template_sha256", "answer_tokens", "enable_thinking"):
            if previous.get(key) != audit[key]:
                raise ValueError(f"当前模型/分词器与训练时不一致：{key}")
        if previous.get("source_revision") and revision and previous["source_revision"] != revision:
            raise ValueError("基础模型 revision 与适配器的训练记录不一致")
        targets = language_targets(model)
        model = peft.PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        verify_saved_adapter(model, adapter, targets, torch)
        print(f"已核验重新载入的 {len(targets) * 2} 个 LoRA 矩阵。", flush=True)
    model.course_model_info = {"base_model": DEFAULT_MODEL, "revision": OFFICIAL_REVISION,
                               "backend": "verified-qwen3.5-text", "model_type": text_config.model_type,
                               "chat_template_sha256": audit["template_sha256"], "answer_tokens": answers}
    model.to(device)
    return torch, model, tok, pad, device, tail_key, name


def tail_logits(model, sequences, width, torch, device, pad, tail_key):
    # 左补齐后每个样本的末尾都是有效 token；位置编号从各自首个有效 token 的 0 开始。
    length = max(map(len, sequences))
    ids = torch.tensor([[pad] * (length - len(seq)) + seq for seq in sequences], device=device)
    mask = torch.tensor([[0] * (length - len(seq)) + [1] * len(seq) for seq in sequences], device=device)
    extra = {tail_key: width} if tail_key else {}
    out = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
                use_cache=False, return_dict=True, **extra)
    return out.logits[:, -width:, :].float()


def answer_costs(model, pairs, torch, device, pad, tail_key):
    """每个 (提示, 答案 tokens) 的负对数似然；题干、选项、padding 不贡献损失。"""
    width = max(len(target) for _, target in pairs)
    # 给模型提示及前 t-1 个答案 token，预测第 t 个；第一位从纯提示末尾预测。
    sequences = [prefix + target[:-1] for prefix, target in pairs]
    logits = tail_logits(model, sequences, width, torch, device, pad, tail_key)
    labels = torch.tensor([[-100] * (width - len(target)) + target for _, target in pairs], device=device)
    costs = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
    return costs.sum(dim=-1)


def chunks(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def duration(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    return f"{minutes}分{seconds:02d}秒" if minutes else f"{seconds}秒"


class Progress:
    """按题数报进度；剩余时间只估当前阶段，不含后续验证、评测或文件加载。"""
    def __init__(self, label, total):
        self.label, self.total = label, total
        self.started = self.last_at = time.monotonic()
        self.last_count = 0
        print(f"{label}：共 {total} 题。", flush=True)

    def update(self, done):
        now = time.monotonic()
        if done != self.total and now - self.last_at < 60 and (
                self.total < 40 or done - self.last_count < math.ceil(self.total / 4)):
            return
        elapsed = now - self.started
        eta = f"，本阶段预计还需 {duration(elapsed * (self.total - done) / done)}" if done < self.total else ""
        print(f"{self.label}：{done}/{self.total} 题，已用 {duration(elapsed)}{eta}。", flush=True)
        self.last_at, self.last_count = now, done


def train(args):
    train_rows = load_rows(project_path(args.train_file), True)
    val_rows = load_rows(project_path(args.validation_file), True)
    if {str(r["id"]) for r in train_rows} & {str(r["id"]) for r in val_rows}:
        raise ValueError("训练与验证 ID 有重叠，拒绝训练")
    def sample(rows, limit, seed):
        if limit and limit < len(rows):
            return [rows[i] for i in sorted(random.Random(seed).sample(range(len(rows)), limit))]
        return rows
    # 改变训练样本量时，固定的验证子集保持不变。
    train_rows = sample(train_rows, args.train_limit, args.seed)
    val_rows = sample(val_rows, args.validation_limit, args.seed + 1)
    directory = project_path(args.output_dir)
    if any((directory / fn).exists() for fn in ("adapter_config.json", "training_history.json")) and not args.overwrite:
        raise ValueError(f"{directory} 已有实验，请另选 --output-dir 或显式使用 --overwrite")
    torch, base, tok, pad, device, tail_key, name = load_runtime(args)
    import peft
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    if args.gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    alpha = args.alpha if args.alpha is not None else args.rank * 2
    targets = language_targets(base)
    kinds = list(base.config.layer_types)
    model = peft.get_peft_model(base, peft.LoraConfig(task_type="CAUSAL_LM", r=args.rank, lora_alpha=alpha,
                                                     target_modules=targets, lora_dropout=args.dropout,
                                                     bias="none"))
    verify_lora_scope(model, targets, training=True)
    print(f"LoRA 注入 {len(targets) // 2} 个语言完整注意力层的 {len(targets)} 个 q/v 投影；"
          f"{kinds.count('linear_attention')} 个线性注意力层不训练。", flush=True)
    model.print_trainable_parameters()
    tokens = letter_tokens(tok)
    def prepare(rows):
        pairs, truncated = [], 0
        for row in rows:
            prefix, cut = encode_prefix(row, tok, tokens, args.max_length)
            pairs.append((prefix, tokens[row["answer"]]))
            truncated += int(cut)
        return pairs, truncated
    train_pairs, train_cut = prepare(train_rows)
    val_pairs, val_cut = prepare(val_rows)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    directory.mkdir(parents=True, exist_ok=True)
    best = math.inf
    history = {"base_model": name, "seed": args.seed, "train_n": len(train_pairs), "validation_n": len(val_pairs),
               "checkpoint_verification": base.course_checkpoint, "device": str(device),
               "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
               "versions": {p: version(p) for p in ("torch", "transformers", "peft", "accelerate")},
               "weight_dtype": str(base.get_input_embeddings().weight.dtype),
               "lora_scope": {"full_attention_indices_zero_based": [i for i, k in enumerate(kinds) if k == "full_attention"],
                              "linear_attention_layers_frozen": kinds.count("linear_attention"), "modules": targets},
               "train_truncated": train_cut, "validation_truncated": val_cut,
               "hyperparameters": {"rank": args.rank, "alpha": alpha, "dropout": args.dropout, "epochs": args.epochs,
                                  "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                                  "learning_rate": args.learning_rate, "max_length": args.max_length,
                                  "gradient_checkpointing": args.gradient_checkpointing},
               "trainable_parameters": sum(p.numel() for p in params), "epochs": []}
    print(f"train={len(train_pairs)}, validation={len(val_pairs)}, "
          f"truncated_train={train_cut}, truncated_validation={val_cut}", flush=True)
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.monotonic()
        model.train()
        order = list(range(len(train_pairs)))
        random.Random(args.seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        running_loss, token_count, accumulated = 0.0, 0, 0
        progress = Progress(f"第 {epoch}/{args.epochs} 轮训练", len(order))
        for step, indexes in enumerate(chunks(order, args.batch_size), 1):
            pairs = [train_pairs[i] for i in indexes]
            cost = answer_costs(model, pairs, torch, device, pad, tail_key).sum()
            n = sum(len(t) for _, t in pairs)
            batch_cost = cost.item()
            if not math.isfinite(batch_cost):
                raise RuntimeError("训练损失不是有限数；请尝试 --precision fp32 或降低学习率")
            cost.backward()
            running_loss += batch_cost
            token_count += n
            accumulated += n
            if step % args.grad_accum == 0 or step * args.batch_size >= len(order):
                # 按实际监督 token 数归一化，含最后一个不满批次。
                for p in params:
                    if p.grad is not None:
                        p.grad.div_(accumulated)
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
            progress.update(min(step * args.batch_size, len(order)))
        model.eval()
        val_cost, val_count = 0.0, 0
        progress = Progress(f"第 {epoch}/{args.epochs} 轮验证", len(val_pairs))
        with torch.inference_mode():
            for step, pairs in enumerate(chunks(val_pairs, args.batch_size), 1):
                val_cost += answer_costs(model, pairs, torch, device, pad, tail_key).sum().item()
                val_count += sum(len(t) for _, t in pairs)
                progress.update(min(step * args.batch_size, len(val_pairs)))
        tr_loss, val_loss = running_loss / token_count, val_cost / val_count
        if not math.isfinite(val_loss):
            raise RuntimeError("验证损失不是有限数")
        elapsed = time.monotonic() - epoch_start
        history["epochs"].append({"epoch": epoch, "train_loss": tr_loss, "validation_loss": val_loss,
                                  "elapsed_seconds": round(elapsed, 2)})
        if val_loss < best:
            model.save_pretrained(str(directory), safe_serialization=True, save_embedding_layers=False)
            best = val_loss
            history.update(best_epoch=epoch, best_validation_loss=val_loss)
        (directory / "training_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
        print(f"epoch {epoch}/{args.epochs}: train_loss={tr_loss:.5f}  val_loss={val_loss:.5f}  "
              f'best_epoch={history["best_epoch"]}  本轮训练和验证用时 {duration(elapsed)}', flush=True)


def choose_batch(model, rows, tokens, torch, device, pad, tail_key, batch_size):
    # rows: [(prefix, 有效字母)]。所有字母均为单 token 时，同一题只需一次前向。
    if all(len(tokens[c]) == 1 for _, valid in rows for c in valid):
        logits = tail_logits(model, [prefix for prefix, _ in rows], 1, torch, device, pad, tail_key)[:, 0]
        result = []
        for row_logits, (_, valid) in zip(logits, rows):
            scores = row_logits[[tokens[c][0] for c in valid]]
            result.append(valid[int(scores.argmax().item())])
        return result
    # 兼容一个字母编码为多个 token 的 tokenizer：累加每一步条件 log P，不只比较首 token。
    flat = [(i, c, prefix, tokens[c]) for i, (prefix, valid) in enumerate(rows) for c in valid]
    scores = [{} for _ in rows]
    for chunk in chunks(flat, batch_size):
        costs = answer_costs(model, [(p, t) for _, _, p, t in chunk], torch, device, pad, tail_key).tolist()
        for (idx, c, _, _), cost in zip(chunk, costs):
            scores[idx][c] = -cost
    return [max(opts, key=opts.get) for opts in scores]


def predict_rows(args, rows, runtime, tokens, message_builder):
    predictions = [""] * len(rows)
    valid = [i for i, r in enumerate(rows) if len(r["options"]) >= 2]
    truncated = 0
    if valid:
        torch, model, tok, pad, device, tail_key, _ = runtime
        progress = Progress("预测", len(valid))
        done = 0
        with torch.inference_mode():
            for indexes in chunks(valid, args.batch_size):
                group = []
                for i in indexes:
                    prefix, cut = encode_prefix(rows[i], tok, tokens, args.max_length, message_builder)
                    truncated += int(cut)
                    group.append((prefix, list(rows[i]["options"])))
                letters = choose_batch(model, group, tokens, torch, device, pad, tail_key, args.batch_size)
                for i, letter in zip(indexes, letters):
                    predictions[i] = letter
                done += len(indexes)
                progress.update(done)
    return predictions, len(rows) - len(valid), truncated


def predict(args):
    if bool(args.second_input) != bool(args.second_output):
        raise ValueError("--second-input 和 --second-output 必须同时填写")
    inputs, outputs = [project_path(args.input)], [project_path(args.output)]
    if args.second_input:
        inputs.append(project_path(args.second_input))
        outputs.append(project_path(args.second_output))
    method = project_path(args.method_file) if args.method_file else None
    info_file = project_path(args.model_info) if getattr(args, "model_info", None) else None
    if len(set(inputs)) != len(inputs):
        raise ValueError("两份试卷不能是同一文件")
    if len(set(outputs)) != len(outputs) or any(out in inputs or out == method for out in outputs):
        raise ValueError("预测输出不能与题库、方法文件或另一个输出同名")
    if info_file is not None and (info_file in inputs + outputs or info_file == method or info_file.exists()):
        raise ValueError("--model-info 应指定独立且尚不存在的文件，不能覆盖题库、预测或方法")
    for out in outputs:
        if out.is_dir() or (len(outputs) == 2 and out.exists()):
            raise ValueError(f"预测输出路径已占用：{out}。请指定新的输出文件")
    papers = [load_rows(source, labeled=False) for source in inputs]
    if len(papers) == 2 and {str(r["id"]) for r in papers[0]} != {str(r["id"]) for r in papers[1]}:
        raise ValueError("两份试卷的题目 ID 集合不同")
    if args.limit:
        papers[0] = papers[0][:args.limit]
        if len(papers) == 2:
            ids = {str(row["id"]) for row in papers[0]}
            papers[1] = [row for row in papers[1] if str(row["id"]) in ids]

    builders = [load_message_builder(method) if method else None for _ in papers]
    runtime, tokens = None, None
    if info_file is not None or any(len(row["options"]) >= 2 for rows in papers for row in rows):
        runtime = load_runtime(args, project_path(args.adapter) if args.adapter else None)
        runtime[1].eval()
        tokens = letter_tokens(runtime[2])
    if info_file is not None:
        identity = getattr(runtime[1], "course_model_info", None)
        if not isinstance(identity, dict) or not all(isinstance(identity.get(k), str) and identity[k].strip()
                                                     for k in ("base_model", "revision")):
            raise ValueError("未取得实际载入模型的身份，未写出预测或 --model-info")
    results = [predict_rows(args, rows, runtime, tokens, builder) for rows, builder in zip(papers, builders)]
    for rows, output, (predictions, skipped, truncated) in zip(papers, outputs, results):
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x" if len(outputs) == 2 else "w", encoding="utf-8") as stream:
            for row, prediction in zip(rows, predictions):
                stream.write(json.dumps({"id": row["id"], "prediction": prediction}, ensure_ascii=False) + "\n")
        print(f"写入 {output}：{len(rows)} 题，{skipped} 题选项不足已留空，{truncated} 题截短了题干。", flush=True)
    if info_file is not None:
        info_file.parent.mkdir(parents=True, exist_ok=True)
        with info_file.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(identity, ensure_ascii=False, indent=2) + "\n")


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("应为正整数")
    return n


def cli():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--model", help=f"默认 {DEFAULT_MODEL}；predict 可选原生纯文本因果模型的 Hub ID 或完整本地目录")
    shared.add_argument("--device", default="auto", help="auto（优先 CUDA）、cpu 或 cuda[:设备号]")
    shared.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
    shared.add_argument("--max-length", type=positive, default=1024, help="包含提示和答案的 token 数上限 (默认 1024)")
    shared.add_argument("--offline", "--local-files-only", action="store_true", help="只使用本地模型/缓存")
    subs = parser.add_subparsers(dest="command", required=True)
    tr = subs.add_parser("train", parents=[shared], help="在默认固定 Qwen3.5 上拟合 LoRA，保存验证损失最低轮的适配器")
    tr.add_argument("--train-file", default="data/train.jsonl")
    tr.add_argument("--validation-file", default="data/validation.jsonl")
    tr.add_argument("--output-dir", default="outputs/lora")
    tr.add_argument("--epochs", type=positive, default=3)
    tr.add_argument("--batch-size", type=positive, default=2)
    tr.add_argument("--grad-accum", type=positive, default=8)
    tr.add_argument("--learning-rate", type=float, default=2e-4)
    tr.add_argument("--rank", type=positive, default=8)
    tr.add_argument("--alpha", type=positive, help="LoRA 缩放参数；默认 2 × rank")
    tr.add_argument("--dropout", type=float, default=0.05)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--train-limit", type=positive, help="固定种子抽取最多这么多道训练题；缺省使用全部")
    tr.add_argument("--validation-limit", type=positive, help="固定种子抽取最多这么多道验证题；缺省使用全部")
    tr.add_argument("--gradient-checkpointing", action="store_true", help="节省显存，增加计算量")
    tr.add_argument("--overwrite", action="store_true", help="允许覆盖指定目录内已有的 LoRA 实验")
    pr = subs.add_parser("predict", parents=[shared], help="用固定参考提示或自选提示预测；可载入 LoRA")
    pr.add_argument("--input", default="data/validation.jsonl", help="任意原始/打乱/无标签 JSONL 题库；默认验证集")
    pr.add_argument("--revision", help="可选：Hub 提交号、标签或分支；分支解析为真实提交号，后续文件均按该版本加载")
    pr.add_argument("--model-info", help="可选：将实际模型名称和已核实版本写入新的 JSON 文件")
    pr.add_argument("--output", required=True, help="逐题预测 JSONL：id, prediction")
    pr.add_argument("--second-input", help="可选：同一组题目的第二份试卷，各自独立预测，只加载一次模型")
    pr.add_argument("--second-output", help="与 --second-input 同时设置；双卷使用两个尚未存在的输出文件")
    pr.add_argument("--method-file", help="可选：提供 build_messages(stem, options) 的 Python 文件；不传即用固定参考提示")
    pr.add_argument("--adapter", help="可选：随包 train 为固定官方 Qwen3.5 保存的 LoRA 目录")
    pr.add_argument("--batch-size", type=positive, default=4)
    pr.add_argument("--limit", type=positive, help="只预测首份输入的前 N 题；双卷按 ID 选同一批题")
    args = parser.parse_args()
    if args.command == "train" and (not 0 <= args.dropout < 1 or not math.isfinite(args.learning_rate)
                                    or args.learning_rate <= 0):
        parser.error("要求 0 ≤ --dropout < 1 且 --learning-rate 为有限正数")
    try:
        (train if args.command == "train" else predict)(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"错误：{exc}\n")


if __name__ == "__main__":
    cli()

