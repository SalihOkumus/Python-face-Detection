import cv2

yuzalgılama =cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

while True:
    ret, kare= cap.read()
    gri = cv2.cvtColor(kare,cv2.COLOR_BGR2GRAY)
    yuz = yuzalgılama.detectMultiScale(gri,1.1,5,minSize=(100,100))
    for (x,y,w,h) in yuz:
        cv2.rectangle(kare,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.putText(kare,"FACE",(x,y+h+30),cv2.FONT_ITALIC,1,(0,255,0))

    cv2.imshow('Video', kare)
    k = cv2.waitKey(1) & 0xFF
    if k == 27:
        break

cap.release()
cv2.destroyWindow("Video")