import cv2
import time
import mediapipe as mp

# Grabbing the holistic model from mediapipe
#initializing the model

mp_holistic=mp.solutions.holistic
holistic_model=mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# initializing the drawing utils drawing the facial landmarks on image
mp_drawing=mp.solutions.drawing_utils

capture=cv2.VideoCapture(0)

#initializing the current time and precious time for calculating the Fps
previousTime=0
currentTime=0

while capture.isOpened():
    #capture frame by frame
    ret, frame=capture.read()
    #resizing the frae for better view
    frame=cv2.resize(frame, (800,600))
    #converting the frame from BGR to RGB
    image=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    
    # Making predictions using holistic model
    # to improve performance, optionally mark the image as not writable to 
    # pass by reference
    image.flags.writeable=False
    results=holistic_model.process(image)
    image.flags.writeable=True
    
    #converting back the RGB image to BGR
    image=cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Drawing the facial landmarks
    mp_drawing.draw_landmarks(
        image,results.face_landmarks,
        mp_holistic.FACEMESH_CONTOURS,
        mp_drawing.DrawingSpec(
            color=(255,0,255),
            thickness=1,
            circle_radius=1
        ),
        mp_drawing.DrawingSpec(
            color=(0,255,255),
            thickness=1,
            circle_radius=1
        )
    )
    
    #calculating the FPS
    currentTime=time.time()
    fps=1/(currentTime-previousTime)
    previousTime=currentTime
    
    #Display FPS on the image
    cv2.putText(image,str(int(fps)) + "FPS", (10,70), cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),2)
    
    #Display the resulting image
    cv2.imshow("Facial and Hand Landmarks",image)
    
    # Enter esc key to break the loop
    if cv2.waitKey(0) & 0xFF ==27:
        break
    
    #when all the process is done
    #Release th ecapture and destroy all windows
    capture.release()
    cv2.destroyAllWindows()