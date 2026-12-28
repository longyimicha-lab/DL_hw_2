
import torch
import gradio as gr

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


# =====================================
# 1. 基础配置
# =====================================

MODEL_PATH = "/root/autodl-tmp/qwen3-chat/models/Qwen3-0.6B"

DEVICE = "cuda"

SYSTEM_PROMPT = """
你是一个友好的中文AI助手。
请使用中文回答用户的问题，尽量做到清晰、准确。
"""


# =====================================
# 2. 检查 GPU
# =====================================

if not torch.cuda.is_available():
    raise RuntimeError("没有检测到可用的 CUDA GPU")

print("GPU:", torch.cuda.get_device_name(0))


# =====================================
# 3. 加载 Tokenizer
# =====================================

print("正在加载 Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)


# =====================================
# 4. 加载 Qwen3 模型
# =====================================

print("正在加载 Qwen3-0.6B...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16
).to(DEVICE)

model.eval()

print("模型加载成功！")


# =====================================
# 5. 定义聊天函数
# =====================================

def chat_with_qwen(message, history):

    # 5.1 设置系统提示词
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    # 5.2 加入历史对话
    # 最多保留最近10条消息
    for item in history[-10:]:

        if (
            isinstance(item, dict)
            and item.get("role") in ["user", "assistant"]
            and isinstance(item.get("content"), str)
        ):
            messages.append({
                "role": item["role"],
                "content": item["content"]
            })

    # 5.3 加入本轮用户输入
    messages.append({
        "role": "user",
        "content": message
    })

    # =================================
    # 6. 将对话转换成 Token
    # =================================

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt"
    )

    input_ids = inputs["input_ids"].to(DEVICE)

    attention_mask = inputs["attention_mask"].to(DEVICE)

    # =================================
    # 7. 模型推理
    # =================================

    with torch.inference_mode():

        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            pad_token_id=tokenizer.eos_token_id
        )

    # =================================
    # 8. 提取模型生成的内容
    # =================================

    generated_ids = outputs[0][input_ids.shape[-1]:]

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )

    return response.strip()


# =====================================
# 9. 创建 Gradio 聊天界面
# =====================================

demo = gr.ChatInterface(
    fn=chat_with_qwen,

    type="messages",

    chatbot=gr.Chatbot(
        type="messages",
        height=500
    ),

    title="Qwen3-0.6B AI 助手",

    description=(
        "基于阿里巴巴 Qwen3-0.6B，"
        "运行于 AutoDL GPU 服务器。"
    ),

    examples=[
        "你好，请介绍一下你自己。",
        "什么是 Transformer？",
        "请解释一下深度学习中的反向传播。",
        "用 Python 写一个冒泡排序算法。"
    ]
)


# =====================================
# 10. 启动聊天服务
# =====================================

demo.queue(default_concurrency_limit=1)


if __name__ == "__main__":

    print("正在启动聊天网页...")

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
