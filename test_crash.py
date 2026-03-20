import cv2
import numpy as np
cv2.imwrite('test.jpg', np.zeros((100, 100, 3), dtype=np.uint8))

import django
import os
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "passport_service.settings")
django.setup()

from verifier.views import analyze_passport_photo
print(analyze_passport_photo('test.jpg'))
