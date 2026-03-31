from huggingface_hub import hf_hub_download
import shutil
import os

cache_dir = os.path.expanduser("~/.cache/huggingface/hub/models--Falconsai--nsfw_image_detection")

if os.path.exists(cache_dir):
    shutil.rmtree(cache_dir)
    print("Đã xóa cache mô hình.")
else:
    print("Cache mô hình không tồn tại.")
