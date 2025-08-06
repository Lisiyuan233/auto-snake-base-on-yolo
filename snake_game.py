import pygame
import random
import sys
import cv2
import numpy as np
from yolo import detect_game_elements

# 初始化pygame
pygame.init()

# 游戏常量
WIDTH, HEIGHT = 800, 600
GRID_SIZE = 20
GRID_WIDTH = WIDTH // GRID_SIZE
GRID_HEIGHT = HEIGHT // GRID_SIZE

# 颜色定义
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
HEAD_COLOR = BLUE  # 蛇头颜色

# 设置窗口
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("贪吃蛇游戏")

# 时钟控制游戏速度
clock = pygame.time.Clock()
FPS = 300

class Snake:
    def __init__(self):
        self.reset()

    def reset(self):
        self.length = 1
        self.positions = [(WIDTH // 2, HEIGHT // 2)]
        self.direction = random.choice([(0, -1), (0, 1), (-1, 0), (1, 0)])
        self.color = GREEN
        self.score = 0
        self.last_direction_change = pygame.time.get_ticks()

    def get_head_position(self):
        return self.positions[0]

    def safe_direction_check(self, new_direction):
        # 防止180度转向
        if (new_direction[0] * -1, new_direction[1] * -1) == self.direction:
            return False
        
        # 预测下一步位置
        head = self.get_head_position()
        x, y = new_direction
        new_x = (head[0] + (x * GRID_SIZE)) % WIDTH
        new_y = (head[1] + (y * GRID_SIZE)) % HEIGHT
        
        # 检测是否撞到自身（保留前3节身体不检测）
        return (new_x, new_y) not in self.positions[3:]

    def turn(self, point):
        if self.safe_direction_check(point):
            self.direction = point
            self.last_direction_change = pygame.time.get_ticks()

    def move(self):
        # 超时随机转向逻辑
        current_time = pygame.time.get_ticks()
        if current_time - self.last_direction_change > 1000:  # 1秒超时
            directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]
            valid_directions = [d for d in directions]
            
            while valid_directions:
                new_dir = random.choice(valid_directions)
                if self.safe_direction_check(new_dir):
                    self.turn(new_dir)
                    break
                valid_directions.remove(new_dir)

        head = self.get_head_position()
        x, y = self.direction
        new_x = (head[0] + (x * GRID_SIZE)) % WIDTH
        new_y = (head[1] + (y * GRID_SIZE)) % HEIGHT
        
        # 强化碰撞检测
        if (new_x, new_y) in self.positions[2:]:
            self.reset()
            return True
        
        self.positions.insert(0, (new_x, new_y))
        if len(self.positions) > self.length:
            self.positions.pop()
        return False

    def draw(self, surface):
        # 只绘制蛇头
        head_rect = pygame.Rect(self.positions[0], (GRID_SIZE - 1, GRID_SIZE - 1))
        pygame.draw.rect(surface, HEAD_COLOR, head_rect)
        pygame.draw.rect(surface, WHITE, head_rect, 1)
        
        # 绘制蛇身
        for p in self.positions[1:]:
            rect = pygame.Rect(p, (GRID_SIZE - 1, GRID_SIZE - 1))
            pygame.draw.rect(surface, self.color, rect)
            pygame.draw.rect(surface, WHITE, rect, 1)

class Food:
    def __init__(self):
        self.position = (0, 0)
        self.color = RED
        self.randomize_position()

    def randomize_position(self):
        self.position = (
            random.randint(0, GRID_WIDTH - 1) * GRID_SIZE,
            random.randint(0, GRID_HEIGHT - 1) * GRID_SIZE
        )

    def draw(self, surface):
        rect = pygame.Rect((self.position[0], self.position[1]), (GRID_SIZE - 1, GRID_SIZE - 1))
        pygame.draw.rect(surface, self.color, rect)
        pygame.draw.rect(surface, WHITE, rect, 1)

def main():
    snake = Snake()
    food = Food()
    
    # 初始化字体和分数文本
    font = pygame.font.SysFont(None, 36)
    previous_score = 0
    score_text = font.render(f"分数: {previous_score}", True, WHITE)
    
    # 游戏主循环
    running = True
    game_over = False
    
    while running:
        screen.fill(BLACK)
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r and game_over:
                    snake.reset()
                    game_over = False
                    food.randomize_position()
                    snake.score = 0
        
        if not game_over:
            # 创建一个临时Surface用于检测
            temp_surface = pygame.Surface((WIDTH, HEIGHT))
            temp_surface.fill(BLACK)
            snake.draw(temp_surface)
            food.draw(temp_surface)
            
            # 将临时Surface转换为图像
            frame = pygame.surfarray.array3d(temp_surface)
            frame = frame.transpose([1, 0, 2])  # 调整维度顺序
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # 转换为OpenCV的BGR格式
            
            # 检测蛇头和食物位置
            head_pos, food_pos, body_pos = detect_game_elements(frame)
            
            # 根据检测结果控制蛇的移动方向
            if head_pos and food_pos:
                head_x, head_y = head_pos
                food_x, food_y = food_pos
                
                # 打印蛇头和食物位置
                print(f'[DEBUG] 蛇头坐标 ({head_x}, {head_y})，食物坐标 ({food_x}, {food_y},蛇身坐标:{body_pos})')
                
                dx = food_x - head_x
                dy = food_y - head_y
                
                # 初始化方向为当前蛇的移动方向
                direction = snake.direction
                # 打印移动决策
                # 动态调整决策阈值，当任一坐标差≤10像素时切换移动维度
                # 动态决策阈值（当任一坐标差≤15像素时切换移动维度）
                # 优化动态阈值逻辑
                min_diff = min(abs(dx), abs(dy))
                threshold = 1  # 调整缩进与上层if语句对齐0 if min_diff <= 10 else (20 if min_diff <= 20 else 5)
                print(f'[DEBUG] 当前阈值：{threshold}px，坐标差dx={dx:.1f} dy={dy:.1f}')
                print(f'[调试] 当前阈值：{threshold}，坐标差dx={dx} dy={dy}')
                if abs(dx) >= threshold and abs(dx) >= abs(dy):
                    threshold = 1
                
                # 优化决策条件：当水平距离足够时优先水平移动
                if abs(dx) >= threshold and abs(dx) >= abs(dy):
                    print(f'[决策] X轴距离足够(dx={dx})，优先水平移动')
                    direction = (-1, 0) if dx < 0 else (1, 0)
                elif abs(dy) > abs(dx):
                    print(f'[决策] Y轴距离足够(dy={dy})，选择垂直移动')
                    direction = (0, -1) if dy < 0 else (0, 1)
                # 当水平距离更近时优先水平移动
                elif abs(dx) >= abs(dy):
                    print(f'[决策] X轴距离足够(dx={dx})，选择水平移动')
                    current_horizontal = direction[0] != 0
                    # 当接近食物时允许方向切换
                    # 当距离≤5像素时强制修正方向
                    if min_diff <= 5:
                        direction = (-1, 0) if dx < 0 else (1, 0) if dx !=0 else (0, -1) if dy <0 else (0, 1)
                    elif current_horizontal and min_diff > 5:
                        direction = direction
                    else:
                        direction = (-1, 0) if dx < 0 else (1, 0)
                elif abs(dx) >= abs(dy):
                    print(f'[决策] X轴距离足够(dx={dx})，选择水平移动')
                    current_horizontal = direction[0] != 0
                    if current_horizontal:
                        direction = direction
                    else:
                        direction = (-1, 0) if dx < 0 else (1, 0)
                elif abs(dy) > abs(dx):
                    print(f'[决策] Y轴距离足够(dy={dy})，选择垂直移动')
                    # 优先保持当前垂直方向
                    current_vertical = direction[1] != 0
                    if current_vertical:
                        direction = direction
                    else:
                        direction = (0, -1) if dy < 0 else (0, 1)
                else:
                    print(f'[决策] 接近食物(dx={dx}, dy={dy})，保持当前方向')
                    direction = snake.direction  # 保持当前方向
                
                # 保持中文方向显示
                directions = {(-1,0): '左', (1,0): '右', (0,-1): '上', (0,1): '下'}
                print(f'[方向] 新方向：{directions[direction]}')
                
                snake.turn(direction)
            
            # 移动蛇
            game_over = snake.move()
            
            # 检测是否吃到食物
            if snake.get_head_position() == food.position:
                snake.length += 1
                snake.score += 10
                food.randomize_position()
                
                # 确保食物不会生成在蛇身上
                while food.position in snake.positions:
                    food.randomize_position()
        
        # 正式绘制游戏元素
        snake.draw(screen)
        food.draw(screen)
        
        # 显示分数
        if snake.score != previous_score:
            score_text = font.render(f"分数: {snake.score}", True, WHITE)
            previous_score = snake.score
        screen.blit(score_text, (10, 10))
        
        # 显示游戏结束信息
        if game_over:
            game_over_text = font.render("Game Over! Press R to Restart", True, RED)
            text_rect = game_over_text.get_rect(center=(WIDTH//2, HEIGHT//2))
            screen.blit(game_over_text, text_rect)
        
        pygame.display.update()
        clock.tick(FPS)

if __name__ == "__main__":
    main()