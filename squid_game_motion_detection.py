import cv2, time
import numpy as np
import pygame
from screeninfo import get_monitors  # pip install screeninfo
import os
import random  # ✅ 랜덤 시간 추가


# --- 화면 해상도 가져오기 ---
monitor = get_monitors()[0]
SCREEN_W, SCREEN_H = monitor.width, monitor.height

cap = cv2.VideoCapture(0)
fg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=True)

STATE_GREEN = 0
STATE_RED = 1
state = STATE_GREEN
state_change_t = time.time()
GREEN_SEC = 4.0
RED_MIN = 3.0
RED_MAX = 6.0
RED_SEC = random.uniform(RED_MIN, RED_MAX)  # ✅ 빨간불 지속시간 초기값
MOTION_PIXELS_THRESHOLD = 5000

# --- 음성 초기화 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # 현재 실행중인 .py 파일 경로
VOICE_FILE = os.path.join(BASE_DIR, "voice.wav")
VOICE_FILE2 = os.path.join(BASE_DIR, "voice2.mp3")
pygame.mixer.init()
voice = pygame.mixer.Sound(VOICE_FILE)
voice2 = pygame.mixer.Sound(VOICE_FILE2)

# --- 이미지 로드 ---
doll_front = cv2.imread(os.path.join(BASE_DIR, "doll_front.jpg"), cv2.IMREAD_UNCHANGED)
doll_back  = cv2.imread(os.path.join(BASE_DIR, "doll_back.jpg"), cv2.IMREAD_UNCHANGED)
if doll_front is None or doll_back is None:
    print("❌ 이미지 파일 경로 확인!")
    exit()

def overlay_image(bg, fg, x, y):
    h, w = fg.shape[:2]
    if y+h>bg.shape[0] or x+w>bg.shape[1]:
        return bg
    if fg.shape[2]==4:
        alpha = fg[:,:,3]/255.0
        for c in range(3):
            bg[y:y+h, x:x+w, c] = alpha*fg[:,:,c] + (1-alpha)*bg[y:y+h, x:x+w, c]
    else:
        bg[y:y+h, x:x+w] = fg
    return bg

# --- 윈도우 전체 화면 설정 ---
cv2.namedWindow("Red Light, Green Light", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Red Light, Green Light", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
voice.play(-1)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    h, w = frame.shape[:2]

    # --- 상태 전환 ---
    now = time.time()
    if state == STATE_GREEN and now - state_change_t > GREEN_SEC:
        state = STATE_RED
        state_change_t = now
        RED_SEC = random.uniform(RED_MIN, RED_MAX)  # ✅ 매번 랜덤 시간으로 설정
        voice.stop()
    elif state == STATE_RED and now - state_change_t > RED_SEC:
        state = STATE_GREEN
        state_change_t = now
        voice.play(-1)

    # --- 움직임 감지 ---
    mask = fg.apply(frame)
    mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.medianBlur(mask, 5)
    motion_pixels = int(np.sum(mask == 255))

    eliminated = state == STATE_RED and motion_pixels > MOTION_PIXELS_THRESHOLD

    # --- 전체 화면 캔버스 ---
    canvas = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)

    # 인형 크기 비율
    doll_w = int(SCREEN_W*0.5)
    doll_h = int(SCREEN_H*0.8)
    doll = doll_back if state == STATE_GREEN else doll_front
    doll = cv2.resize(doll, (doll_w, doll_h))
    canvas = overlay_image(canvas, doll, int(SCREEN_W*0.05), int(SCREEN_H*0.05))

    # 카메라 PIP
    pip_w = int(SCREEN_W*0.25)
    pip_h = int(SCREEN_H*0.25)
    small_cam = cv2.resize(frame, (pip_w, pip_h))
    canvas[20:20+pip_h, SCREEN_W-pip_w-20:SCREEN_W-20] = small_cam

    # --- UI ---
    bar_h = int(SCREEN_H*0.05)
    bar_color = (0,200,0) if state==STATE_GREEN else (0,0,255)
    cv2.rectangle(canvas, (0,0), (SCREEN_W, bar_h), bar_color, -1)
    text = "GREEN: MOVE!" if state==STATE_GREEN else f"RED: DON'T MOVE!"
    cv2.putText(canvas, text, (10, bar_h-10), cv2.FONT_HERSHEY_SIMPLEX,
                bar_h/30, (255,255,255), 2)
    cv2.putText(canvas, f"motion={motion_pixels}", (10, SCREEN_H-10),
                cv2.FONT_HERSHEY_SIMPLEX, bar_h/35, (255,255,255), 2)
    if eliminated:
        cv2.putText(canvas, "ELIMINATED", (SCREEN_W//3, SCREEN_H//2),
                    cv2.FONT_HERSHEY_SIMPLEX, bar_h/15, (0,0,255), 3)
        if not pygame.mixer.get_busy():  # 이미 재생 중이 아니면
            voice2.play()

    cv2.imshow("Red Light, Green Light", canvas)
    cv2.imshow("motion mask", mask)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
voice.stop()
