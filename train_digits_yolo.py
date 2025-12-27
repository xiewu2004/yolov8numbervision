# train_digits_yolo.py
from ultralytics import YOLO
import torch

def main():
    # 检查设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 加载预训练模型（推荐使用YOLOv8n，轻量且快速）
    model = YOLO('yolov8s.pt')  # 也可以是 'yolov8s.pt'等

    # 开始训练
    results = model.train(
        data='digits.yaml',        # 数据集配置文件路径
        epochs=100,              # 增加训练轮数，手写数字需要更多轮次学习细节
        imgsz=200,               # 调整图像尺寸，手写数字通常较小
        batch=32,                # 增加批次大小，提高训练稳定性（根据GPU内存调整）
        device=device,           # 使用GPU或CPU
        project='dazuoye',  # 新项目名称，避免覆盖原有结果
        name='exp',           # 新实验名称
        save=True,               # 保存训练检查点
        exist_ok=True,           # 允许覆盖已有实验

        # 优化训练参数
        patience=15,             # 增加早停耐心值
        amp=True,                # 自动混合精度训练
        lr0=0.001,               # 降低初始学习率，避免震荡
        weight_decay=0.0005,     # 权重衰减，防止过拟合
        warmup_epochs=3,         # 学习率预热
        cos_lr=True,             # 余弦学习率调度

        # 增强数据增强策略[7,8](@ref)
        hsv_h=0.015,            # 色调增强
        hsv_s=0.7,              # 饱和度增强
        hsv_v=0.4,              # 亮度增强
        degrees=10.0,           # 随机旋转 ±10度
        translate=0.1,          # 随机平移
        scale=0.5,              # 随机缩放
        shear=0.0,             # 剪切变换
        perspective=0.0,       # 透视变换
        fliplr=0.5,            # 水平翻转
        mosaic=1.0,            # Mosaic数据增强
        mixup=0.1,             # MixUp数据增强（轻度）

        # 分类任务优化
        single_cls=False,      # 多类别检测
        overlap_mask=True,
        mask_ratio=4,
        dropout=0.0,
        val=True,               # 开启验证
        plots=True,             # 生成训练曲线图
    )

    print("训练完成！")

if __name__ == '__main__':
    main()
    model = YOLO('./dazuoye/exp/weights/best.pt')
    model.save('model.pt')