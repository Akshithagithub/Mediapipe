import cv2
import mediapipe as mp

mp_drawing=mp.solutions.drawing_utils
mp_pose=mp.solutions.pose

#initialize video capture
cap=cv2.VideoCapture(0)

#initialize Blazepose
with mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as pose:
    
    while cap.isOpened():
        #Read frame from video capture
        success, frame=cap.read()
        if not success:
            break
        
        # Flip the frame horizontally for a mirror effect
        frame=cv2.flip(frame,1)
        
        #convert the BGR image to RGB
        image=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        
        # process the  image with BlazePose
        results=pose.process(image)
        
        if results.pose_landmarks:
            #Render the landmarks on the frame
            mp_drawing.draw_landmarks(
                frame,results.pose_landmarks, mp_pose.POSE_CONNECTIONS
            )
            
        # show the frame
        cv2.imshow('Real-time Body Pose Tracking with BlazePose', frame)
        
        # Break the loop on 'q' key press
        if cv2.waitKey(0) & 0xFF==ord('q'):
            break
cap.release()
cv2.destroyAllWindows()