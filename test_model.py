
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# 1. 设置模型路径
# =========================

model_path = "/root/autodl-tmp/qwen3-chat/models/Qwen3-0.6B"


# =========================
# 2. 检查 GPU
# =========================

assert torch.cuda.is_available(), "没有检测到 CUDA GPU"

print("GPU:", torch.cuda.get_device_name(0))


# =========================
# 3. 加载 Tokenizer
# =========================

print("正在加载 Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(model_path)


# =========================
# 4. 加载模型
# =========================

print("正在加载 Qwen3-0.6B...")

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16
).to("cuda")

model.eval()

print("模型加载成功！")


# =========================
# 5. 设置用户输入
# =========================

messages = [
    {
        "role": "user",
        "content": "你好，请介绍一下你自己。"
    }
]


# =========================
# 6. 将文本转换为 Token
# =========================

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_dict=True,
    return_tensors="pt"
)

# 获取 input_ids 和 attention_mask
input_ids = inputs["input_ids"].to("cuda")
attention_mask = inputs["attention_mask"].to("cuda")


# =========================
# 7. 执行模型推理
# =========================

print("正在生成回答...")

with torch.inference_mode():

    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        pad_token_id=tokenizer.eos_token_id
    )


# =========================
# 8. 提取新生成的 Token
# =========================

generated_ids = outputs[0][input_ids.shape[-1]:]


# =========================
# 9. 将 Token 转换为文本
# =========================

response = tokenizer.decode(
    generated_ids,
    skip_special_tokens=True
)


# =========================
# 10. 输出模型回答
# =========================

print("\n========== Qwen3 回答 ==========")

print(response)


# =========================
# 11. 查看 GPU 显存占用
# =========================

memory = torch.cuda.memory_allocated() / 1024**3

print(f"\nGPU 显存占用：{memory:.2f} GB")
