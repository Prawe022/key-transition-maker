from __future__ import annotations

import cv2
import numpy as np

from skycut.video_engine import KEY_TEMPLATES, key_shape_thumbnail


rows = []
for key, label, _ in KEY_TEMPLATES:
    image = cv2.cvtColor(key_shape_thumbnail(key, 500, 150), cv2.COLOR_RGB2BGR)
    cv2.putText(
        image,
        f"{key}  {label}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (124, 58, 237),
        2,
        cv2.LINE_AA,
    )
    rows.append(image)
cv2.imwrite("qa/generated/v21_key_template_browser.png", np.vstack(rows))
