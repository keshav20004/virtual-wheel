import cv2
import mediapipe as mp
import numpy as np
import math
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode

# MediaPipe hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

STEERING_RADIUS = 150
STEERING_THRESHOLD = 15
DEAD_ZONE = 5

PROCESS_EVERY_N_FRAMES = 2
FRAME_RESIZE_FACTOR = 0.75

class SteeringTransformer(VideoTransformerBase):
    def __init__(self):
        self.hands = mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.3,
            model_complexity=0
        )
        self.frame_count = 0
        self.last_angle = 0

    def get_steering_angle(self, landmarks, frame_width, frame_height):
        if len(landmarks) >= 2:
            left_wrist = landmarks[0].landmark[0]
            right_wrist = landmarks[1].landmark[0]
            left_x = left_wrist.x * frame_width
            left_y = left_wrist.y * frame_height
            right_x = right_wrist.x * frame_width
            right_y = right_wrist.y * frame_height
            dx = right_x - left_x
            dy = right_y - left_y
            center_x = (left_x + right_x)/2
            center_y = (left_y + right_y)/2
        else:
            wrist = landmarks[0].landmark[0]
            middle_tip = landmarks[0].landmark[12]
            dx = (middle_tip.x - wrist.x) * frame_width
            dy = (middle_tip.y - wrist.y) * frame_height
            center_x = wrist.x * frame_width
            center_y = wrist.y * frame_height

        angle = math.degrees(math.atan2(dy, dx)) - 90
        if angle > 180:
            angle -= 360
        if angle < -180:
            angle += 360
        return max(-45, min(45, angle)), (int(center_x), int(center_y))

    def draw_steering_wheel(self, frame, angle, center):
        cv2.circle(frame, center, STEERING_RADIUS, (0, 255, 0), 2)
        cv2.line(frame, (center[0]-STEERING_RADIUS//2, center[1]),
                 (center[0]+STEERING_RADIUS//2, center[1]), (0,255,0),2)
        cv2.line(frame, (center[0], center[1]-STEERING_RADIUS//2),
                 (center[0], center[1]+STEERING_RADIUS//2),(0,255,0),2)
        angle_rad = math.radians(angle)
        end_x = int(center[0] + (STEERING_RADIUS-20)*math.cos(angle_rad))
        end_y = int(center[1] + (STEERING_RADIUS-20)*math.sin(angle_rad))
        cv2.line(frame, center, (end_x,end_y),(0,0,255),2)

    def transform(self, frame):
        self.frame_count +=1
        frame = cv2.flip(frame,1)
        frame_height, frame_width = frame.shape[:2]
        center = (frame_width//2, frame_height//2)
        
        if self.frame_count % PROCESS_EVERY_N_FRAMES == 0:
            small_frame = cv2.resize(frame, (0,0), fx=FRAME_RESIZE_FACTOR, fy=FRAME_RESIZE_FACTOR)
            rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                scaled_landmarks = results.multi_hand_landmarks
                for hand_landmarks in scaled_landmarks:
                    for lm in hand_landmarks.landmark:
                        lm.x /= FRAME_RESIZE_FACTOR
                        lm.y /= FRAME_RESIZE_FACTOR
                angle, center = self.get_steering_angle(scaled_landmarks, frame_width, frame_height)
                self.last_angle = angle
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
        self.draw_steering_wheel(frame, self.last_angle, center)
        cv2.putText(frame,f"Angle: {int(self.last_angle)}",(10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        status = "Straight"
        if abs(self.last_angle) > DEAD_ZONE:
            if self.last_angle < -STEERING_THRESHOLD:
                status="Left"
            elif self.last_angle > STEERING_THRESHOLD:
                status="Right"
        cv2.putText(frame,f"Steering: {status}",(10,60),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        return frame

# Streamlit app
st.title("Virtual Steering Control (Streamlit + Webcam)")
st.write("Use your hands in front of the webcam to steer the virtual wheel.")

webrtc_streamer(
    key="steering",
    mode=WebRtcMode.SENDRECV,
    video_transformer_factory=SteeringTransformer,
    media_stream_constraints={"video": True, "audio": False},
    async_transform=True
)
