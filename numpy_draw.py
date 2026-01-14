import numpy as np
import cv2

# Load saved npy
arr = np.load("sequence_30x258.npy")  # (30, 258)

# 출력 창 크기
w, h = 640, 480

# MediaPipe 스타일 연결 목록 (포즈)
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),
    (0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),
    (11,13),(13,15),(15,17),(15,19),(17,19),
    (12,14),(14,16),(16,18),(14,20),(16,22),
    (20,22),(11,23),(12,24),(23,24),(23,25),(24,26),
    (25,27),(27,29),(29,31),(26,28),(28,30),(30,32)
]

# Hand connections (왼손/오른손 동일하게 MediaPipe 기준)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20)
]

# 애니메이션 루프
for t in range(arr.shape[0]):
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    # ---- 포즈 그리기 ----
    pose = arr[t, :132].reshape(33, 4)
    # draw bones
    for (s, e) in POSE_CONNECTIONS:
        xs, ys = int(pose[s,0] * w), int(pose[s,1] * h)
        xe, ye = int(pose[e,0] * w), int(pose[e,1] * h)
        cv2.line(frame, (xs, ys), (xe, ye), (0,255,0), 2)
    # draw points
    for i in range(33):
        px, py = int(pose[i,0] * w), int(pose[i,1] * h)
        cv2.circle(frame, (px, py), 3, (0,0,255), -1)

    # ---- 왼손 그리기 ----
    left = arr[t, 132:132+63].reshape(21, 3)
    for (s, e) in HAND_CONNECTIONS:
        xs, ys = int(left[s,0] * w), int(left[s,1] * h)
        xe, ye = int(left[e,0] * w), int(left[e,1] * h)
        cv2.line(frame, (xs, ys), (xe, ye), (255,0,0), 2)
    for i in range(21):
        px, py = int(left[i,0] * w), int(left[i,1] * h)
        cv2.circle(frame, (px, py), 3, (255,0,0), -1)

    # ---- 오른손 그리기 ----
    right = arr[t, 195:195+63].reshape(21, 3)
    for (s, e) in HAND_CONNECTIONS:
        xs, ys = int(right[s,0] * w), int(right[s,1] * h)
        xe, ye = int(right[e,0] * w), int(right[e,1] * h)
        cv2.line(frame, (xs, ys), (xe, ye), (0,0,255), 2)
    for i in range(21):
        px, py = int(right[i,0] * w), int(right[i,1] * h)
        cv2.circle(frame, (px, py), 3, (0,0,255), -1)

    # show each frame
    cv2.imshow("Skeleton Animation", frame)
    if cv2.waitKey(100) & 0xFF == 27:
        break

cv2.destroyAllWindows()
