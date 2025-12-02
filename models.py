"""
模型处理模块
用于加载和使用YOLOv11模型进行手部和戒指检测
"""
import cv2
import numpy as np
from ultralytics import YOLO
import os


class HandRingDetector:
    """手部和戒指检测器"""
    def __init__(self, hand_model_path='models/hand_model.pt', ring_model_path='models/ring_model.pt'):
        """
        初始化检测器
        :param hand_model_path: 手部检测模型路径
        :param ring_model_path: 戒指检测模型路径
        """
        self.hand_model = None
        self.ring_model = None
        
        # 尝试加载模型
        if os.path.exists(hand_model_path):
            self.hand_model = YOLO(hand_model_path)
        else:
            print(f"警告: 手部检测模型未找到: {hand_model_path}")
            
        if os.path.exists(ring_model_path):
            self.ring_model = YOLO(ring_model_path)
        else:
            print(f"警告: 戒指检测模型未找到: {ring_model_path}")
    
    def detect_hand_and_ring(self, image):
        """
        检测图像中的手部和戒指
        :param image: 输入图像
        :return: 检测结果字典
        """
        result = {
            'has_hand': False,
            'has_rings': False,
            'has_nail_polish': False,  # 指甲油
            'has_wounds': False,       # 创伤
            'hand_boxes': [],
            'ring_boxes': []
        }
        
        if self.hand_model is None:
            # 如果没有模型，返回默认结果（模拟）
            result['has_hand'] = True
            return result
        
        # 检测手部
        hand_results = self.hand_model(image, conf=0.5)
        hand_detections = []
        
        for detection in hand_results[0].boxes:
            if detection.conf[0] > 0.5:  # 置信度阈值
                box = detection.xyxy[0].cpu().numpy()
                hand_detections.append({
                    'bbox': box,
                    'confidence': detection.conf[0].cpu().numpy()
                })
        
        if len(hand_detections) > 0:
            result['has_hand'] = True
            result['hand_boxes'] = hand_detections
            
            # 对每个检测到的手部区域进一步检测戒指等
            for hand_detection in hand_detections:
                x1, y1, x2, y2 = map(int, hand_detection['bbox'])
                hand_roi = image[y1:y2, x1:x2]
                
                # 在手部区域检测戒指
                if self.ring_model:
                    ring_results = self.ring_model(hand_roi, conf=0.5)
                    
                    for ring_detection in ring_results[0].boxes:
                        if ring_detection.conf[0] > 0.5:
                            # 计算戒指在原图中的坐标
                            ring_box = ring_detection.xyxy[0].cpu().numpy()
                            ring_box[0] += x1  # 调整x坐标
                            ring_box[1] += y1  # 调整y坐标
                            ring_box[2] += x1  # 调整x坐标
                            ring_box[3] += y1  # 调整y坐标
                            
                            result['ring_boxes'].append({
                                'bbox': ring_box,
                                'confidence': ring_detection.conf[0].cpu().numpy(),
                                'class_id': int(ring_detection.cls[0].cpu().numpy())
                            })
                            
                            # 根据类别ID判断是什么异常
                            class_id = int(ring_detection.cls[0].cpu().numpy())
                            if class_id == 0:  # 假设0是戒指
                                result['has_rings'] = True
                            elif class_id == 1:  # 假设1是指甲油
                                result['has_nail_polish'] = True
                            elif class_id == 2:  # 假设2是创伤
                                result['has_wounds'] = True
        
        return result

    def detect_temperature(self):
        """
        模拟体温检测
        在实际应用中，这里会连接红外温度传感器
        """
        # 模拟体温读数，正常范围36.0-37.2
        import random
        return round(random.uniform(36.0, 37.2), 1)

    def detect_face(self, image):
        """
        人脸识别
        :param image: 输入图像
        :return: 识别到的用户ID，如果没有识别到则返回None
        """
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) > 0:
            # 在实际应用中，这里会使用深度学习模型进行人脸识别
            # 返回识别到的用户ID
            return "user_001"  # 模拟返回用户ID
        
        return None