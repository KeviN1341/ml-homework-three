"""学生自选的原生 Transformers 纯文本模型。导入本模块不加载深度学习依赖。"""
from __future__ import annotations

import hashlib
import inspect
import json
import re
from pathlib import Path


LETTERS = "ABCDE"
EXTERNAL = ("也可用自己的程序独立回答 python run.py inputs 导出的两份无答案试卷；"
            "用 reference 导入未改动参照，再用 compare --group 组号导入改进。"
            "两步均给出 --original、--shuffled 和相同的 --model、--revision，详见 README.md。")


def incompatible(message):
    return ValueError(f"{message}。{EXTERNAL}")


def hub_commit(config, requested):
    # AutoConfig 从实际取得的缓存快照路径提取 commit；不要把 main/分支名记为固定版本。
    resolved = getattr(config, "_commit_hash", None)
    if not isinstance(resolved, str) or not re.fullmatch("[0-9a-fA-F]{40}", resolved):
        raise incompatible("无法从 Hub 配置确认完整的提交号；请指定完整本地模型目录")
    if (requested and re.fullmatch("[0-9a-fA-F]{40}", requested)
            and requested.lower() != resolved.lower()):
        raise incompatible("实际载入的配置与指定提交号不同")
    return resolved.lower()


def local_files(directory, tokenizer):
    """只辨认完整 safetensors 模型：单文件，或索引及其列出的所有分片。"""
    single = directory / "model.safetensors"
    index = directory / "model.safetensors.index.json"
    if single.is_file() == index.is_file() or (directory / "adapter_config.json").exists():
        raise incompatible("本地目录须提供一种完整 safetensors 权重布局，且不能只有适配器或混放多套权重")
    names = {"config.json"}
    if single.is_file():
        names.add(single.name)
    else:
        table = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(table, dict) or not table:
            raise incompatible("本地模型的 safetensors 分片索引缺少 weight_map")
        names.add(index.name)
        for item in table.values():
            if (not isinstance(item, str) or not item.endswith(".safetensors")
                    or any(c in item for c in ("/", "\\", ":")) or Path(item).name != item):
                raise incompatible("分片索引应指向本地目录中的 safetensors 文件")
            names.add(item)
    optional = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                "vocab.json", "vocab.txt", "merges.txt", "tokenizer.model", "spiece.model",
                "sentencepiece.bpe.model", "generation_config.json"}
    optional.update(n for n in (getattr(tokenizer, "vocab_files_names", {}) or {}).values()
                    if isinstance(n, str) and Path(n).name == n)
    names.update(n for n in optional if (directory / n).is_file())
    names.update(p.name for p in directory.glob("*.jinja") if p.is_file())
    names.update(p.relative_to(directory).as_posix() for p in (directory / "chat_templates").glob("*.jinja")
                 if p.is_file())
    return [(n, directory / n) for n in sorted(names)]


def local_fingerprint(directory, tokenizer, template):
    # 不纳入路径、缓存说明或时间戳；目录换名或原样复制后产生同一身份。
    print("正在核对本地模型的配置、分词器和完整权重；大模型读取可能较久。", flush=True)
    items = {}
    for name, file in local_files(directory, tokenizer):
        if not file.is_file():
            raise incompatible(f"本地模型缺少文件 {name}")
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        items[name] = digest.hexdigest()
    # 同时覆盖实际使用的词表/分词规则，即使原 tokenizer 用非常规文件名。
    engine = getattr(tokenizer, "backend_tokenizer", None)
    if engine is None or not callable(getattr(engine, "to_str", None)):
        raise incompatible("本地分词器缺少可复现的原生分词规则；请使用对应的 fast tokenizer")
    identity = {"format": 1, "files": items, "tokenizer": hashlib.sha256(engine.to_str().encode()).hexdigest(),
                "chat_template": template}
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _render(tokenizer, dialog, *, tokenize):
    try:
        return tokenizer.apply_chat_template(dialog, tokenize=tokenize, return_dict=False,
                                             add_generation_prompt=True, enable_thinking=False)
    except Exception as exc:
        raise incompatible(f"该分词器的聊天模板不能处理课程的纯文本对话：{exc}") from exc


def _candidate_ids(tokenizer, rendered):
    prefix = tokenizer.encode(rendered, add_special_tokens=False)
    if not isinstance(prefix, list) or not prefix or not all(type(i) is int and i >= 0 for i in prefix):
        raise incompatible("聊天模板未产生一维纯文本词元")
    tails = {}
    for c in LETTERS:
        ids = tokenizer.encode(rendered + c, add_special_tokens=False)
        if ids[:len(prefix)] != prefix:
            raise incompatible("候选字母与作答前缀跨边界合并，不能沿用课程的字母概率评分")
        tails[c] = ids[len(prefix):]
    return prefix, tails


def prepare_tokenizer(tokenizer, default_messages):
    template = tokenizer.get_chat_template()
    if not isinstance(template, str) or not template.strip():
        raise incompatible("所选模型没有可用的默认文本聊天模板")
    dialog = default_messages("COURSE-STEM-7", {"A": "OPTION-ALPHA", "B": "OPTION-BETA"})
    rendered = _render(tokenizer, dialog, tokenize=False)
    if (not isinstance(rendered, str) or not all(s in rendered for s in ("COURSE-STEM-7", "OPTION-ALPHA", "OPTION-BETA"))
            or dialog[0]["content"] not in rendered or rendered.rstrip().endswith("<think>")):
        raise incompatible("模板没有保留题干、选项和课程指令，或作答前缀仍要求生成思考内容")
    prefix, tails = _candidate_ids(tokenizer, rendered)
    if _render(tokenizer, dialog, tokenize=True) != prefix:
        raise incompatible("聊天模板的实际 token 与渲染文本重新分词不一致")
    bad = set(getattr(tokenizer, "all_special_ids", []) or [])
    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    decoded_prefix = decode(prefix)
    if (any(not ids or any(type(i) is not int or i < 0 or i in bad for i in ids)
            or decode(prefix + ids) != decoded_prefix + c for c, ids in tails.items())
            or len({tuple(ids) for ids in tails.values()}) != len(LETTERS)):
        raise incompatible("候选 A–E 不能在真实作答边界分别还原为对应字母")
    tokenizer._course_native_answers = tails
    return template, tails


def native_prefix(tokenizer, dialog, expected):
    # 特殊模板可能根据最后一条用户消息改变结尾；每道题都按真实拼接检查。
    rendered = _render(tokenizer, dialog, tokenize=False)
    if not isinstance(rendered, str) or rendered.rstrip().endswith("<think>"):
        raise incompatible("该题的模板没有产生直接作答的文本前缀")
    prefix, tails = _candidate_ids(tokenizer, rendered)
    if tails != expected:
        raise incompatible("当前题目作答边界的 A–E 词元与模板检查不一致")
    return prefix


def check_native_weights(model, report, architectures):
    if type(model).__name__ not in architectures:
        raise incompatible(f"检查点声明的结构 {architectures} 与实际语言模型 {type(model).__name__} 不符")
    if not isinstance(report, dict) or not {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"} <= report.keys():
        raise incompatible("无法确认预训练权重的加载结果")
    inp, out = model.get_input_embeddings(), model.get_output_embeddings()
    if inp is None or out is None or not hasattr(out, "weight") or getattr(model, "peft_config", None):
        raise incompatible("需要带词表输出头的完整因果语言模型，而非仅编码器或适配器")
    missing = set(report["missing_keys"])
    aliases = [k for k, p in model.named_parameters(remove_duplicate=False) if p is inp.weight]
    if inp.weight is out.weight and any(k != "lm_head.weight" and k not in missing for k in aliases):
        missing.discard("lm_head.weight")  # 标准共享输出头可不另存一份参数。
    errors = [*sorted(missing), *report["unexpected_keys"], *report["mismatched_keys"],
              *report["error_msgs"], *report.get("conversion_errors", ())]
    if errors or any(p.is_meta for p in model.parameters()):
        raise incompatible("预训练参数未完整载入，不能以随机初始化补足：" + "、".join(map(str, errors[:8])))


def load_native(name, directory, requested_revision, config, dtype, offline, default_messages):
    """只使用 Transformers 本身支持的文本 causal LM；不运行仓库中的 Python 代码。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import cached_file
    if directory is not None and requested_revision is not None:
        raise incompatible("本地模型按内容指纹识别，无需指定 Hub 的 --revision")
    arch = getattr(config, "architectures", None)
    if (not isinstance(arch, (list, tuple)) or not arch or not all(isinstance(a, str) for a in arch)
            or getattr(config, "is_encoder_decoder", False) or getattr(config, "quantization_config", None)
            or any(getattr(config, k, None) is not None for k in ("vision_config", "audio_config", "text_config"))
            or not any(a.endswith(("ForCausalLM", "LMHeadModel")) for a in arch)):
        raise incompatible("内置入口只支持声明了因果语言模型结构的非量化、纯文本完整检查点")
    rev = None if directory is not None else hub_commit(config, requested_revision)
    kwargs = {"local_files_only": offline or directory is not None, "trust_remote_code": False}
    if rev is not None:
        kwargs["revision"] = rev
        adapter = cached_file(name, "adapter_config.json", revision=rev, local_files_only=offline,
                              _raise_exceptions_for_missing_entries=False, _raise_exceptions_for_connection_errors=False)
        if adapter is not None:
            raise incompatible("Hub 仓库包含适配器配置，内置自选入口需要未混入适配器的完整模型")
    tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    template, tails = prepare_tokenizer(tokenizer, default_messages)
    if directory is not None:
        rev = local_fingerprint(directory, tokenizer, template)
    model, report = AutoModelForCausalLM.from_pretrained(name, config=config, dtype=dtype, use_safetensors=True,
                                                         output_loading_info=True, **kwargs)
    check_native_weights(model, report, arch)
    signature = inspect.signature(model.forward).parameters
    if not {"input_ids", "attention_mask", "position_ids"} <= signature.keys():
        raise incompatible("该模型不提供课程批量评分所需的 input_ids、attention_mask、position_ids 接口")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    vocab_in = model.get_input_embeddings().weight.shape[0]
    vocab_out = model.get_output_embeddings().weight.shape[0]
    if (type(pad) is not int or not 0 <= pad < vocab_in or len(tokenizer) > vocab_in
            or any(i >= min(vocab_in, vocab_out) for ids in tails.values() for i in ids)):
        raise incompatible("分词器的 padding/EOS、词表或候选字母与模型输入输出头不匹配")
    info = {"base_model": f"local:{config.model_type}" if directory is not None else name, "revision": rev,
            "backend": "hf-text-causal-lm", "model_type": config.model_type,
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(), "answer_tokens": tails}
    model.course_model_info = info
    return model, tokenizer, pad, "logits_to_keep" if "logits_to_keep" in signature else None
