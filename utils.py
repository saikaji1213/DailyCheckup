"""
工具函数模块
包含温度检测、人脸识别等辅助功能
"""
import cv2
import numpy as np
import os
from datetime import datetime


def save_image_with_timestamp(image, user_id, image_type="hand"):
    """
    保存带时间戳的图像
    :param image: 图像数据
    :param user_id: 用户ID
    :param image_type: 图像类型（hand_front, hand_back等）
    :return: 保存的文件路径
    """
    # 确保图片目录存在
    os.makedirs("images", exist_ok=True)
    
    # 生成带时间戳的文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{image_type}_{timestamp}_{user_id}.jpg"
    filepath = os.path.join("images", filename)
    
    # 保存图像
    cv2.imwrite(filepath, image)
    return filepath


def check_temperature_abnormal(temperature, threshold_low=35.0, threshold_high=37.5):
    """
    检查体温是否异常
    :param temperature: 测量的体温
    :param threshold_low: 低温阈值
    :param threshold_high: 高温阈值
    :return: 是否异常
    """
    return temperature < threshold_low or temperature > threshold_high


def draw_detection_result(image, result):
    """
    在图像上绘制检测结果
    :param image: 原始图像
    :param result: 检测结果
    :return: 绘制后的图像
    """
    # 复制图像避免修改原图
    img_with_result = image.copy()
    
    # 绘制手部检测框
    for hand_box in result.get('hand_boxes', []):
        x1, y1, x2, y2 = map(int, hand_box['bbox'])
        cv2.rectangle(img_with_result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_with_result, f"Hand {hand_box['confidence']:.2f}", 
                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # 绘制戒指检测框
    for ring_box in result.get('ring_boxes', []):
        x1, y1, x2, y2 = map(int, ring_box['bbox'])
        cv2.rectangle(img_with_result, (x1, y1), (x2, y2), (0, 0, 255), 2)
        class_names = {0: 'Ring', 1: 'Nail Polish', 2: 'Wound'}
        class_name = class_names.get(ring_box.get('class_id', 0), 'Unknown')
        cv2.putText(img_with_result, f"{class_name} {ring_box['confidence']:.2f}", 
                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    return img_with_result