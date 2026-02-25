import cv2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp

# Initialize hand landmarker with proper settings for 2 hands
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)


def find_position(hand_landmarks, frame, draw=True, color=(255, 0, 255)):
    """Extract positions from hand landmarks"""
    lm_list = []
    h, w, c = frame.shape

    for id, lm in enumerate(hand_landmarks):
        cx, cy = int(lm.x * w), int(lm.y * h)
        lm_list.append([id, cx, cy])
        if draw:
            cv2.circle(frame, (cx, cy), 5, color, cv2.FILLED)

    return lm_list


def count_fingers(landmarks, handedness=None):
    """Count how many fingers are up"""
    if len(landmarks) < 21:
        return 0

    finger_tips = [4, 8, 12, 16, 20]
    fingers_up = []

    try:
        # Thumb - special handling based on which hand it is
        # For right hand: thumb tip x > thumb pip x (extending right)
        # For left hand: thumb tip x < thumb pip x (extending left)
        thumb_is_up = False

        if handedness == "Right":
            # Right hand: thumb extends to the right
            if landmarks[finger_tips[0]][1] > landmarks[finger_tips[0] - 1][1]:
                thumb_is_up = True
        elif handedness == "Left":
            # Left hand: thumb extends to the left
            if landmarks[finger_tips[0]][1] < landmarks[finger_tips[0] - 1][1]:
                thumb_is_up = True
        else:
            # Default: check both directions
            if abs(landmarks[finger_tips[0]][1] - landmarks[finger_tips[0] - 1][1]) > 10:
                thumb_is_up = True

        fingers_up.append(1 if thumb_is_up else 0)

        # Other 4 fingers - check y coordinate (all fingers use same logic)
        for finger in range(1, 5):
            if landmarks[finger_tips[finger]][2] < landmarks[finger_tips[finger] - 2][2]:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
    except IndexError:
        return 0

    return fingers_up.count(1)


# Start webcam
video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():
    print("❌ Cannot open webcam")
    exit()

print("✓ Finger Counter Started (Both Hands)")
print("✓ Press 'q' to quit")
pTime = 0

while True:
    success, frame = video_capture.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)  # Mirror the frame
    h, w, c = frame.shape

    total_fingers = 0
    hand_count = 0

    try:
        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Detect hands
        detection_result = detector.detect(mp_image)

        # Debug: Print detection info
        if detection_result.hand_landmarks and detection_result.handedness:
            print(f"Hands detected: {len(detection_result.hand_landmarks)}")

            # Process each detected hand
            for hand_idx, hand_landmarks_list in enumerate(detection_result.hand_landmarks):
                hand_count += 1

                # Get handedness (Left or Right)
                handedness = detection_result.handedness[hand_idx][0].category_name if hand_idx < len(
                    detection_result.handedness) else None
                print(f"Hand {hand_idx + 1}: {handedness}")

                # Use different color for each hand
                color = (0, 255, 0) if hand_idx == 0 else (255, 0, 0)

                landmarks = find_position(hand_landmarks_list, frame, draw=True, color=color)

                if len(landmarks) == 21:
                    fingers_count = count_fingers(landmarks, handedness)
                    total_fingers += fingers_count
                    print(f"Hand {hand_idx + 1} ({handedness}): {fingers_count} fingers up")

        # Display total count
        cv2.rectangle(frame, (10, 10), (150, 80), (0, 0, 255), cv2.FILLED)
        cv2.putText(frame, f"Total: {total_fingers}", (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        cv2.putText(frame, f"Hands: {hand_count}", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()

    # Display FPS
    cTime = cv2.getTickCount()
    fps = cv2.getTickFrequency() / (cTime - pTime) if pTime != 0 else 0
    pTime = cTime
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Finger Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting...")
        break

video_capture.release()
cv2.destroyAllWindows()
print("Done!")