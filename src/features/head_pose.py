import numpy as np

# MediaPipe lucreaza in stil OpenGL (y sus, z spre privitor), OpenCV in stil
# camera (y jos, z inainte). flip trece dintr-un sistem in celalalt.
FLIP = np.diag([1.0, -1.0, -1.0])


def rotation_to_euler(R): #calculeaza pitch, yaw, roll din matricea de rotatie R - unghiurile
    yaw = np.degrees(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return float(pitch), float(yaw), float(roll)


def pose_from_mediapipe_matrix(matrix): # 
    """(pitch, yaw, roll) in grade din matricea 4x4 data de FaceLandmarker."""
    R = np.asarray(matrix, dtype=np.float64)[:3, :3] #păstrează doar colțul 3×3 din stânga sus, 
    #adică partea de rotație. Translația nu ne interesează: vrem doar cum e întors capul, nu unde e.
    R = R / np.linalg.norm(R, axis=0)
    #media pipe pune si o scara in matricea de rotatie, deci normalizam coloanele pentru a obtine o matrice de rotatie valida
    return rotation_to_euler(FLIP @ R @ FLIP)
#treci în sistemul MediaPipe (FLIP), îl rotești cum spune MediaPipe (R), apoi îl treci înapoi în OpenCV (FLIP).