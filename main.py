import sys
import cv2
import sqlite3
import numpy as np
from datetime import datetime
from PySide6.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton, 
                               QVBoxLayout, QWidget, QMessageBox, QHBoxLayout, QProgressBar)
from PySide6.QtCore import Qt, QTimer, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
import os
import time
from models import HandRingDetector
from utils import save_image_with_timestamp, check_temperature_abnormal, draw_detection_result

class CameraThread(QThread):
    """摄像头线程，用于处理摄像头数据采集"""
    frame_ready = Signal(object)  # 发送帧信号
    face_detected = Signal(str)   # 发送人脸识别结果信号
    hand_detection_start = Signal()  # 开始手部检测信号
    
    def __init__(self):
        super().__init__()
        self.cap = None
        self.running = False
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.current_state = "face_detection"  # face_detection, hand_detection_front, hand_detection_back
        self.detector = HandRingDetector()  # 初始化检测器
        
    def run(self):
        self.cap = cv2.VideoCapture(0)
        self.running = True
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue
                
            # 根据当前状态执行不同检测
            if self.current_state == "face_detection":
                # 人脸识别
                user_id = self.detector.detect_face(frame)
                if user_id:
                    self.face_detected.emit(user_id)
            elif self.current_state in ["hand_detection_front", "hand_detection_back"]:
                # 发送手部检测开始信号
                self.hand_detection_start.emit()
                    
            self.frame_ready.emit(frame)
            time.sleep(0.03)  # 约30fps
            
    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()

class HandDetectionThread(QThread):
    """手部检测线程，使用YOLOv11模型检测手部和戒指"""
    detection_result = Signal(dict)  # 发送检测结果
    
    def __init__(self, frame):
        super().__init__()
        self.running = False
        self.frame = frame
        self.detector = HandRingDetector()  # 初始化检测器
        
    def run(self):
        self.running = True
        # 使用模型检测手部和戒指
        result = self.detector.detect_hand_and_ring(self.frame)
        self.detection_result.emit(result)

class DatabaseManager:
    """数据库管理类"""
    def __init__(self, db_path='morning_checkup.db'):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """初始化数据库"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS checkup_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                checkup_time TEXT NOT NULL,
                temperature REAL,
                hand_front_image_path TEXT,
                hand_back_image_path TEXT,
                result TEXT,
                abnormal_items TEXT
            )
        ''')
        conn.commit()
        conn.close()
    
    def save_record(self, user_id, temperature, hand_front_image_path, hand_back_image_path, 
                   result, abnormal_items):
        """保存晨检记录"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO checkup_records (user_id, checkup_time, temperature, hand_front_image_path, 
            hand_back_image_path, result, abnormal_items)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (user_id, datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 
              temperature, hand_front_image_path, hand_back_image_path, result, abnormal_items))
        conn.commit()
        conn.close()

class MainWindow(QMainWindow):
    """主窗口类"""
    def __init__(self):
        super().__init__()
        self.setWindowTitle("晨检仪系统")
        self.setGeometry(100, 100, 800, 600)
        
        # 初始化组件
        self.camera_thread = CameraThread()
        self.hand_detection_thread = None
        self.db_manager = DatabaseManager()
        self.current_frame = None  # 当前摄像头帧
        
        # 状态变量
        self.user_id = None
        self.checkup_step = 0  # 0: 等待开始, 1: 人脸识别, 2: 正面手部检测, 3: 反面手部检测
        self.temperature = 36.5  # 模拟体温
        self.hand_front_image_path = None
        self.hand_back_image_path = None
        self.abnormal_items = []
        
        self.init_ui()
        self.connect_signals()
        
    def init_ui(self):
        """初始化UI界面"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout()
        
        # 显示摄像头画面的标签
        self.camera_label = QLabel()
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumSize(640, 480)
        self.camera_label.setText("摄像头画面将在此显示")
        layout.addWidget(self.camera_label)
        
        # 显示状态信息的标签
        self.status_label = QLabel("就绪")
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)
        
        # 体温显示标签
        self.temperature_label = QLabel("体温: --°C")
        self.temperature_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.temperature_label)
        
        # 按钮布局
        button_layout = QHBoxLayout()
        
        self.start_button = QPushButton("开始晨检")
        self.start_button.clicked.connect(self.start_checkup)
        button_layout.addWidget(self.start_button)
        
        self.stop_button = QPushButton("停止")
        self.stop_button.clicked.connect(self.stop_checkup)
        button_layout.addWidget(self.stop_button)
        
        layout.addLayout(button_layout)
        
        central_widget.setLayout(layout)
        
    def connect_signals(self):
        """连接信号和槽"""
        self.camera_thread.frame_ready.connect(self.update_camera_view)
        self.camera_thread.face_detected.connect(self.on_face_detected)
        self.camera_thread.hand_detection_start.connect(self.on_hand_detection_start)
        # 注意：hand_detection_thread在运行时才会连接信号
        
    def start_checkup(self):
        """开始晨检流程"""
        self.checkup_step = 1
        self.status_label.setText("正在检测人脸...")
        self.camera_thread.current_state = "face_detection"
        
        # 启动摄像头线程
        if not self.camera_thread.isRunning():
            self.camera_thread.start()
            
        self.camera_thread.start()
        
    def stop_checkup(self):
        """停止晨检"""
        self.camera_thread.stop()
        self.status_label.setText("已停止")
        
    def update_camera_view(self, frame):
        """更新摄像头画面显示"""
        # 保存当前帧用于手部检测
        self.current_frame = frame.copy()
        
        # 将OpenCV图像转换为Qt图像
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.camera_label.setPixmap(pixmap.scaled(
            self.camera_label.width(), 
            self.camera_label.height(),
            Qt.KeepAspectRatio
        ))
        
    def on_face_detected(self, user_id):
        """处理人脸识别结果"""
        self.user_id = user_id
        self.status_label.setText(f"识别到用户: {user_id}，请将手放入拍摄仓")
        
        # 获取体温（模拟）
        self.temperature = self.camera_thread.detector.detect_temperature()
        self.temperature_label.setText(f"体温: {self.temperature}°C")
        
        # 检查体温是否异常
        if check_temperature_abnormal(self.temperature):
            self.status_label.setText(f"体温异常: {self.temperature}°C，请复测！")
            # 在实际应用中，可能需要重新测量体温
            return
        
        # 开始正面手部检测
        self.checkup_step = 2
        self.camera_thread.current_state = "hand_detection_front"
        
        # 模拟3秒倒计时
        QTimer.singleShot(3000, self.capture_front_hand)
        
    def capture_front_hand(self):
        """拍摄正面手部照片"""
        self.status_label.setText("正在拍摄正面手部照片...")
        
        # 保存手部照片
        if self.current_frame is not None:
            self.hand_front_image_path = save_image_with_timestamp(
                self.current_frame, self.user_id, "hand_front"
            )
        
        # 启动手部检测
        if self.current_frame is not None:
            self.hand_detection_thread = HandDetectionThread(self.current_frame)
            self.hand_detection_thread.detection_result.connect(self.on_hand_detection_result)
            self.hand_detection_thread.start()
        
    def on_hand_detection_result(self, result):
        """处理手部检测结果"""
        if self.checkup_step == 2:  # 正面手部检测
            if result['has_rings']:
                self.abnormal_items.append('戒指')
            if result['has_nail_polish']:
                self.abnormal_items.append('指甲油')
            if result['has_wounds']:
                self.abnormal_items.append('创伤')
                
            self.status_label.setText("正面检测完成，请将手翻转")
            self.checkup_step = 3
            self.camera_thread.current_state = "hand_detection_back"
            
            # 模拟3秒倒计时
            QTimer.singleShot(3000, self.capture_back_hand)
            
        elif self.checkup_step == 3:  # 反面手部检测
            if result['has_rings']:
                self.abnormal_items.append('戒指')
            if result['has_nail_polish']:
                self.abnormal_items.append('指甲油')
            if result['has_wounds']:
                self.abnormal_items.append('创伤')
                
            self.complete_checkup()
            
    def capture_back_hand(self):
        """拍摄反面手部照片"""
        self.status_label.setText("正在拍摄反面手部照片...")
        
        # 保存手部照片
        if self.current_frame is not None:
            self.hand_back_image_path = save_image_with_timestamp(
                self.current_frame, self.user_id, "hand_back"
            )
        
        # 启动手部检测
        if self.current_frame is not None:
            self.hand_detection_thread = HandDetectionThread(self.current_frame)
            self.hand_detection_thread.detection_result.connect(self.on_hand_detection_result)
            self.hand_detection_thread.start()
        
    def complete_checkup(self):
        """完成晨检"""
        # 判断结果
        if self.abnormal_items:
            result = "异常"
            message = f"检测到异常: {', '.join(self.abnormal_items)}"
        else:
            result = "正常"
            message = "晨检正常"
            
        self.status_label.setText(message)
        
        # 保存到数据库
        abnormal_str = ', '.join(self.abnormal_items) if self.abnormal_items else "无"
        self.db_manager.save_record(
            self.user_id, 
            self.temperature, 
            self.hand_front_image_path, 
            self.hand_back_image_path, 
            result, 
            abnormal_str
        )
        
        QMessageBox.information(self, "晨检完成", f"晨检结果: {message}")
        
        # 重置状态
        self.checkup_step = 0
        self.abnormal_items = []

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()