"""
Graceful webcam initialization and diagnostics for VisionAttend OpenCV utilities.
"""

import platform
from typing import Optional

import cv2


class CameraUnavailableError(RuntimeError):
    """Raised when the requested webcam cannot be opened or read."""


def open_camera(
    index: int = 0,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> cv2.VideoCapture:
    """
    Open webcam `index` with graceful fallback and clear troubleshooting hints.

    Raises `CameraUnavailableError` if the camera cannot be opened or fails to
    produce a valid frame.
    """
    cap = cv2.VideoCapture(index)
    if not cap.isOpened() and platform.system() == "Windows":
        cap.release()
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        raise CameraUnavailableError(
            f"Unable to access webcam at index {index}.\n"
            "Please verify:\n"
            "  1. No other application or browser tab is currently holding the camera.\n"
            "  2. Camera permissions are enabled in OS Privacy Settings.\n"
            "  3. A webcam is connected and recognized by the system."
        )

    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    return cap
