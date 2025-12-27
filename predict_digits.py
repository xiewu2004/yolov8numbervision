# predict_digits.py
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

def predict_image(model_path, image_path, conf_threshold=0.5):
    """
    使用训练好的模型预测单张图片中的数字

    参数:
        model_path: 训练好的模型路径 (.pt文件)
        image_path: 要识别的图片路径
        conf_threshold: 置信度阈值，高于此值的结果才被显示
    """
    # 加载训练好的模型
    model = YOLO(model_path)

    # 进行预测
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        save=True,           # 保存带检测结果的图片
        project='digits_detection_results',  # 结果保存目录
        name='predict',
        exist_ok=True
    )

    # 显示结果信息
    for i, r in enumerate(results):
        # 检测到的每个目标信息
        boxes = r.boxes
        if boxes is not None and len(boxes) > 0:
            print(f"图片 {image_path} 中检测到 {len(boxes)} 个数字:")
            for box in boxes:
                cls_id = int(box.cls.item())  # 类别ID
                conf = box.conf.item()        # 置信度
                xyxy = box.xyxy[0].tolist()   # 边界框坐标 [x1, y1, x2, y2]
                print(f"  数字: {cls_id}, 置信度: {conf:.4f}, 位置: {[int(coord) for coord in xyxy]}")
        else:
            print(f"图片 {image_path} 中未检测到数字。")

    # 使用OpenCV或Matplotlib显示结果图片（可选）
    # 结果图片默认保存在 'digits_detection_results/predict' 目录下
    result_image_path = f"digits_detection_results/predict/{image_path.split('/')[-1]}"
    try:
        img = cv2.imread(result_image_path)
        # OpenCV使用BGR，matplotlib使用RGB，需要转换
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(10, 10))
        plt.imshow(img_rgb)
        plt.axis('off')
        plt.title(f"Detection Result for {image_path}")
        plt.show()
    except Exception as e:
        print(f"显示结果图片时出错: {e}")

def predict_batch_images(model_path, image_dir, conf_threshold=0.5):
    """
    批量预测一个文件夹下的图片
    """
    model = YOLO(model_path)
    results = model.predict(
        source=image_dir,
        conf=conf_threshold,
        save=True,
        project='digits_detection_results',
        name='batch_predict',
        exist_ok=True
    )
    print(f"批量预测完成！结果保存在 'digits_detection_results/batch_predict' 目录。")

if __name__ == '__main__':
    # 替换为您保存的模型路径和要识别的图片路径
    your_trained_model = './model.pt'  # 或 'digits_detection/exp1/weights/best.pt'
    # your_test_image = './img.jpg'  # 替换为您的测试图片路径

    # 预测单张图片
    # predict_image(your_trained_model, your_test_image, conf_threshold=0.6)

    # 如果需要批量预测一个文件夹下的所有图片
    image_directory = './images/test'
    predict_batch_images(your_trained_model, image_directory)