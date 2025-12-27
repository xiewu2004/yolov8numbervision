# create_annotations.py
import os
from PIL import Image

source_image_dir = "./images/resource"
target_image_dir = "./images/train"
target_label_dir = "./labels/train"

os.makedirs(target_image_dir, exist_ok=True)
os.makedirs(target_label_dir, exist_ok=True)

def extract_number_from_filename(filename):
    parts = os.path.splitext(filename)[0].split('_')
    if len(parts) >= 3:
        try:
            return int(parts[1])
        except ValueError:
            return None
    return None

for img_file in os.listdir(source_image_dir):
    if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
        img_path = os.path.join(source_image_dir, img_file)
        try:
            img = Image.open(img_path)
            img_width, img_height = img.size

            class_id = extract_number_from_filename(img_file)
            if class_id is None:
                print(f"跳过文件 {img_file}，无法解析出有效数字标签。")
                continue

            # 假设数字在图片中心，占图片宽度和高度的90%
            x_center = 0.5
            y_center = 0.5
            width = 0.9
            height = 0.9

            img.save(os.path.join(target_image_dir, img_file))

            label_file_name = os.path.splitext(img_file)[0] + '.txt'
            label_file_path = os.path.join(target_label_dir, label_file_name)
            with open(label_file_path, 'w') as f:
                f.write(f"{class_id} {x_center} {y_center} {width} {height}\n")

        except Exception as e:
            print(f"处理图片 {img_file} 时出错: {e}")