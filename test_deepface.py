from deepface import DeepFace
import cv2
import numpy as np

# Create a random noise image that deepface will try to process
img = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
cv2.imwrite('test_face.jpg', img)

try:
    print(DeepFace.analyze('test_face.jpg', actions=['age', 'gender', 'race'], enforce_detection=False))
except Exception as e:
    print("Exception:", e)
