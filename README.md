
# 第二次作业

在 AutoDL GPU 服务器上本地部署开源大语言模型 **Qwen3-0.6B**，使用 PyTorch 和 Hugging Face Transformers 加载模型并进行推理，通过 Gradio 实现网页聊天界面。

主要功能：

- 加载 Qwen3-0.6B 模型并进行文本生成。
- 使用 NVIDIA GPU 加速模型推理。
- 支持多轮对话。
- 通过 Gradio 网页与模型交互。

## 1. 环境要求

- Python 3.10–3.12
- NVIDIA GPU，支持 CUDA
- PyTorch、Transformers、Gradio 等依赖

原始实验环境：AutoDL、NVIDIA RTX 3080 Ti（12GB 显存）。

## 2. 项目文件

```text
DL_hw_2/
├── app.py              # Gradio 网页聊天程序
├── test_model.py       # 模型加载与推理测试
├── requirements.txt    # Python 依赖
└── README.md
```

模型权重体积较大，没有上传到 GitHub，需要单独下载。

## 3. 如何运行

### 第一步：克隆仓库并安装依赖

```bash
mkdir -p /root/autodl-tmp
cd /root/autodl-tmp

git clone https://github.com/longyimicha-lab/DL_hw_2.git qwen3-chat
cd qwen3-chat

python -m pip install -r requirements.txt
```

确保安装的是支持当前 NVIDIA GPU 的 CUDA 版 PyTorch。

### 第二步：下载模型

模型地址：

https://huggingface.co/Qwen/Qwen3-0.6B

在项目根目录执行：

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-0.6B', local_dir='models/Qwen3-0.6B')"
```

模型文件应位于：

```text
/root/autodl-tmp/qwen3-chat/models/Qwen3-0.6B/
```

**注意：** `app.py` 和 `test_model.py` 中使用了上述绝对路径。如果项目部署在其他目录，需要修改两个 Python 文件中的模型路径。

### 第三步：测试模型

```bash
python test_model.py
```

程序会加载 Qwen3-0.6B，生成测试回答，并显示 GPU 显存占用情况。

### 第四步：启动聊天网页

```bash
python app.py
```

服务默认监听：

```text
http://127.0.0.1:7860
```

如果在远程 GPU 服务器运行，需要通过 SSH 端口转发访问 7860 端口。

## 4. 说明

本项目使用本地模型权重进行推理，不依赖商业大模型 API。

运行需要 CUDA GPU，并且首次运行前必须下载模型权重。
