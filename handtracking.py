import cv2 as cv
import numpy as np
import mediapipe as mp
import time


cap = cv.VideoCapture(0)

mpHands = mp.solutions.hands
hands=mpHands.Hands()

# drawing points on hands
mpDraw = mp.solutions.drawing_utils

cTime=0
pTime=0


while True:
    success, img = cap.read()

    if not success:
        break
    imgRGB=cv.cvtColor(img,cv.COLOR_BGR2RGB)
    results = hands.process(imgRGB)
    # print(results.multi_hand_landmarks)
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            # these are used for tracking data 
            # for id,lm in enumerate(handLms.landmark):
            #     print(id,lm)
            #     h, w, c=img.shape()
            #     cx,cy = int(lm.x*w), int(lm.y*h)
            #     print(id,cx,cy)
            #    if id==0:
            #        cv.circle(img,(cx,cy),20,(255,122,122),-1)
            mpDraw.draw_landmarks(img,handLms,mpHands.HAND_CONNECTIONS)
            # this will draw hand points and connections and without connections it will only draw points

    # putting fps on screen
    cTime = time.time()
    fps = 1/(cTime-pTime)
    pTime = cTime
    
    cv.putText(img,str(int(fps)),(10,70),cv.FONT_HERSHEY_DUPLEX,3,(255,122,123),3)

    # image display
    cv.imshow("image",img)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()