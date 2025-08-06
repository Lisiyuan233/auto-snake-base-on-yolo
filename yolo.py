import torch
from ultralytics import YOLO
import cv2
import numpy as np

# Load a pretrained YOLO model
game_model = YOLO("best.pt").to('cuda' if torch.cuda.is_available() else 'cpu')  # 自动选择设备

def detect_game_elements(image):
    """
    检测游戏画面中的蛇头和食物位置
    :param image: OpenCV格式的图像 (BGR)
    :return: 蛇头中心坐标和食物中心坐标，未检测到则为None
    """
    results = game_model(image)
    head_pos = None
    food_pos = None
    body_pos = []
    
    # 类别0是食物，类别1是蛇头，类别2是蛇身
    for box in results[0].boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        
        # 只考虑置信度大于0.5的检测结果
        if conf < 0.2:
            continue
            
        x1, y1, x2, y2 = box.xyxy[0]
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        if cls == 0:
            food_pos = (center_x, center_y)
        elif cls == 1:
            head_pos = (center_x, center_y)
        elif cls == 2:
            body_pos.append((center_x, center_y))
    
    return head_pos, food_pos, body_pos

# 测试代码
if __name__ == "__main__":
    img = cv2.imread("snake.png")
    head, food, body = detect_game_elements(img)
    print(f"蛇头位置: {head}, 食物位置: {food}, 蛇身位置:{body}")
