"""学生方法。修改后运行 python run.py smoke --method-file method.py，先试四道验证题。
给所选模型建立参照后，运行 python run.py improve --split validation --group prompt_a --method-file method.py。
若参照有单独的 --base 代号，预测和比较也用同一代号。
尝试其他提示时可另存方法文件，并用新的 --group 记录结果；同一实验在验证和测试阶段沿用同一个组号。
初始写法与固定参考提示相同；跑通这份模板本身还不算改进。

只实现 build_messages(stem, options)。stem 是当前题干，options 是本卷非空选项的
字母到文本的字典。保留字母与选项的对应关系；模型最终会从这些字母中选一个。
函数每次只使用传入的这道题。超长题截短时会再次调用，请让相同输入得到相同消息。
两份试卷独立作答，不读取测试答案、另一份试卷或之前的预测。若添加示例，只从训练集选。
"""


def build_messages(stem, options):
    # TODO：在这里实现本次实验的提示，把效果与固定参考比较。
    choices = "\n".join(f"{letter}. {text}" for letter, text in options.items())
    return [
        {"role": "system", "content": "你正在完成中医单项选择题。根据题干，在列出的有效选项中选择一个。只回答选项字母。"},
        {"role": "user", "content": f"题干：{stem}\n选项：\n{choices}\n请只回答一个选项字母。"},
    ]
