import cv2
import numpy as np
import mediapipe as mp
import math


def overlay_png(bg, overlay, x, y):
    """Overlay PNG with alpha at (x, y) on bg image."""
    h, w = overlay.shape[:2]
    if x + w > bg.shape[1] or y + h > bg.shape[0] or x < 0 or y < 0:
        return bg  # Skip if out of bounds

    bgr = overlay[:, :, :3]
    alpha = overlay[:, :, 3] / 255.0

    roi = bg[y:y+h, x:x+w]

    for c in range(3):
        roi[:, :, c] = (1 - alpha) * roi[:, :, c] + alpha * bgr[:, :, c]

    bg[y:y+h, x:x+w] = roi
    return bg

#board
white_frame = np.ones((480, 640, 3), dtype=np.uint8) * 255
# Parameters
wCam, hCam = 640, 480
color=(0,0,0)
brush_thickness = 10
smoothening = 0.2

# Variables for drawings
prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0

# Setup camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(3, wCam)
cap.set(4, hCam)

# Create canvas to draw on
canvas = np.zeros((hCam, wCam, 3), dtype=np.uint8)

# Initialize MediaPipe
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)
mpDraw = mp.solutions.drawing_utils

while True:
    success, img = cap.read()
    if not success:
        break
    
    png_icon = cv2.imread("cursor.png", cv2.IMREAD_UNCHANGED)
    png_icon2 = cv2.imread("eraser.png", cv2.IMREAD_UNCHANGED)
    

    png_icon=cv2.resize(png_icon,(30,30))
    png_icon2=cv2.resize(png_icon,(30,30))
    display_frame = white_frame.copy()
    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lmList = []
            for id, lm in enumerate(handLms.landmark):
                px, py = int(lm.x * wCam), int(lm.y * hCam)
                lmList.append((id, px, py))

            if lmList:
                id8_x, id8_y = lmList[8][1], lmList[8][2]
                id4_x, id4_y = lmList[4][1], lmList[4][2]
                id12_x, id12_y = lmList[12][1], lmList[12][2]

                # Distance between index and thumb tip
                distance1 = math.hypot(id8_x - id4_x, id8_y - id4_y)
                distance2 = math.hypot(id12_x - id8_x, id12_y - id8_y)

                # cursor
                display_frame = overlay_png(display_frame, png_icon, id8_x - 25, id8_y - 25)
                
                # chossing color
                #############
                cv2.circle(display_frame,(106,50),25,(255, 204, 100),-1)
                cv2.circle(display_frame,(213,50),25,(0, 255, 0),-1)
                cv2.circle(display_frame,(320,50),25,(255, 0, 255),-1)
                cv2.circle(display_frame,(426,50),25,(0, 140, 255),-1)
                cv2.circle(display_frame,(533,50),25,(130, 0, 75),-1)
                if math.hypot(id8_x - 106, id8_y - 50)<25:
                    color=(255, 204, 100)
                if math.hypot(id8_x - 213, id8_y - 50)<25:
                    color=(0, 255, 0)
                if math.hypot(id8_x - 320, id8_y - 50)<25:
                    color=(255, 0, 255)
                if math.hypot(id8_x - 426, id8_y - 50)<25:
                    color=(0, 140, 255)
                if math.hypot(id8_x - 533, id8_y - 50)<25:
                    color=(130, 0, 75)
                

                ##########

                


                # Only draw when distance is small (pinch gesture)
                if distance1 < 40:

                    
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = id8_x, id8_y

                    # Smooth the movement
                    curr_x = int(prev_x * (1 - smoothening) + id8_x * smoothening)
                    curr_y = int(prev_y * (1 - smoothening) + id8_y * smoothening)

                    # cv2.line(canvas, (prev_x, prev_y), (curr_x, curr_y), draw_color, brush_thickness)
                    cv2.line(white_frame, (prev_x, prev_y), (curr_x, curr_y), color,brush_thickness)
                    prev_x, prev_y = curr_x, curr_y
                else:
                    prev_x, prev_y = 0, 0

                if distance2 < 30:
                    
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = id12_x, id12_y

                    # Smooth the movement
                    curr_x = int(prev_x * (1 - smoothening) + id12_x * smoothening)
                    curr_y = int(prev_y * (1 - smoothening) + id12_y * smoothening)
                    display_frame = overlay_png(display_frame, png_icon, id8_x - 25, id8_y - 25)

                    # cv2.line(canvas, (prev_x, prev_y), (curr_x, curr_y), draw_color, brush_thickness)
                    cv2.line(white_frame, (prev_x, prev_y), (curr_x, curr_y), (255, 255, 255), 35)
                    prev_x, prev_y = curr_x, curr_y
                else:
                    prev_x, prev_y = 0, 0

            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

    # Combine camera feed and drawing canvas
    # gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    # _, mask = cv2.threshold(gray_canvas, 20, 255, cv2.THRESH_BINARY_INV)
    # mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    # img = cv2.bitwise_and(img, mask)
    # img = cv2.bitwise_or(img, canvas)

    # Show result
    cv2.imshow("Air Draw", img)
    cv2.imshow("pad",display_frame )
    cv2.moveWindow("Air Draw", int((1520 - wCam) / 2), 0)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas[:] = 0  # Clear canvas

cap.release()
cv2.destroyAllWindows()