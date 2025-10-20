import cv2
import mediapipe as mp
import time

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

prev_time = 0

window_name = 'Face Mesh Detection'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 640, 480)

while cap.isOpened():
    success, frame = cap.read()
    
    if not success:
        continue
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
    prev_time = curr_time
    
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )
            
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
            )
            
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style()
            )
            
            h, w, _ = frame.shape
            
            labels = {
                'Nose': 1,
                'Left Eye': 159,
                'Right Eye': 386,
                'Mouth': 13,
                'Left Eyebrow': 107,
                'Right Eyebrow': 336,
                'Chin': 152
            }
            
            for label_name, landmark_idx in labels.items():
                landmark = face_landmarks.landmark[landmark_idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                
                if 'Left' in label_name:
                    text_x, text_y = x + 40, y
                    arrow_offset_x = 30
                elif 'Right' in label_name:
                    text_x, text_y = x - 150, y
                    arrow_offset_x = -30
                elif label_name == 'Nose':
                    text_x, text_y = x + 40, y - 20
                    arrow_offset_x = 30
                elif label_name == 'Mouth':
                    text_x, text_y = x - 60, y + 40
                    arrow_offset_x = 0
                elif label_name == 'Chin':
                    text_x, text_y = x - 40, y + 40
                    arrow_offset_x = 0
                
                cv2.arrowedLine(frame, (text_x, text_y), (x + arrow_offset_x, y), 
                               (255, 255, 255), 2, tipLength=0.3)
                cv2.putText(frame, label_name, (text_x, text_y - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        cv2.putText(frame, "Face Detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "FACE NOT FOUND", (frame.shape[1]//2 - 150, frame.shape[0]//2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    
    cv2.putText(frame, f"FPS: {int(fps)}", (10, frame.shape[0] - 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    cv2.imshow(window_name, frame)
    
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
face_mesh.close()
