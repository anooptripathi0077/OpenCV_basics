import cv2 as cv
import numpy as np
import mediapipe as mp
import time

class handDetector():
    def __init__(self,mode=False,maxHands = 2,detectionCon = 0.5, trackCon = 0.5):
        self.mode=mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
              static_image_mode=self.mode,
              max_num_hands=self.maxHands,
              min_detection_confidence=self.detectionCon,
              min_tracking_confidence=self.trackCon
          )

        # drawing points on hands
        self.mpDraw = mp.solutions.drawing_utils

    

    def findHands(self,img,draw=True):
       imgRGB=cv.cvtColor(img,cv.COLOR_BGR2RGB)
       self.results = self.hands.process(imgRGB)
       # print(results.multi_hand_landmarks)
       if self.results.multi_hand_landmarks:
           for handLms in self.results.multi_hand_landmarks:
               # these are used for tracking data 
               if draw:
                  self.mpDraw.draw_landmarks(img,handLms,self.mpHands.HAND_CONNECTIONS)
               # this will draw hand points and connections and without connections it will only draw points
       return img
    
    def handPositions(self,img,handNo=0,draw =True):
            
            lmList=[]
            if self.results.multi_hand_landmarks:  
              myHand=self.results.multi_hand_landmarks[handNo]
              for id,lm in enumerate(myHand.landmark):
                #   print(id,lm)
                  h, w, c=img.shape
                  cx,cy = int(lm.x*w), int(lm.y*h)
                  # print(id,cx,cy)
                  if True:
                     lmList.append([id,cx,cy])
                  if draw:
                     cv.circle(img,(cx,cy),20,(255,122,122),-1)
            return lmList
    
    

    # putting fps on screen


def main():
    cTime=0
    pTime=0
    cap = cv.VideoCapture(0)
    detector = handDetector()
    while True:
        success, img = cap.read()
        img=detector.findHands(img)
        if not success:
           break
        lmList=detector.handPositions(img)
        if len(lmList)!=0:
          print(lmList[4])
        cTime = time.time()
        fps = 1/(cTime-pTime)
        pTime = cTime
    
        cv.putText(img,str(int(fps)),(10,70),cv.FONT_HERSHEY_DUPLEX,3,(255,122,123),3)

        # image display
        cv.imshow("image",img)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break







if __name__ == "__main__":
    main()