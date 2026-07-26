from modelscope import snapshot_download

model_dir = snapshot_download('qwen/Qwen2.5-1.5B-Instruct')
print(f"模型已下载到: {model_dir}")