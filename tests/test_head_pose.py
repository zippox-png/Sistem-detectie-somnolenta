import numpy as np
import pytest

from src.features.head_pose import FLIP, pose_from_mediapipe_matrix


def rot_x(a):
    a = np.radians(a)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rot_y(a):
    a = np.radians(a)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_z(a):
    a = np.radians(a)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def mediapipe_matrix(pitch, yaw, roll, scale=1.0, translation=(0.0, 0.0, -40.0)):
    """Matrice 4x4 ca de la FaceLandmarker pentru o rotatie cunoscuta (in conventia OpenCV)."""
    R_cv = rot_z(roll) @ rot_y(yaw) @ rot_x(pitch)
    matrix = np.eye(4)
    matrix[:3, :3] = scale * (FLIP @ R_cv @ FLIP)
    matrix[:3, 3] = translation
    return matrix


@pytest.mark.parametrize("pitch,yaw,roll", [(0, 0, 0), (15, 0, 0), (-10, 25, 0), (12, -20, 6)])
def test_mediapipe_matrix_recovers_known_angles(pitch, yaw, roll):
    result = pose_from_mediapipe_matrix(mediapipe_matrix(pitch, yaw, roll))
    assert result == pytest.approx((pitch, yaw, roll), abs=0.01)


def test_scale_in_matrix_is_ignored():
    result = pose_from_mediapipe_matrix(mediapipe_matrix(8, -15, 4, scale=2.5))
    assert result == pytest.approx((8, -15, 4), abs=0.01)
