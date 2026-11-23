"""Alerta vizuala: overlay rosu peste imagine."""

import math

import cv2
import numpy as np

# (culoare BGR, opacitate maxima, grosime chenar)
STYLES = {
    "somnolent": ((0, 0, 255), 0.45, 25),   # rosu puternic, pulseaza
    "distras": ((0, 0, 255), 0.25, 15),     # rosu mai slab
    "obosit": ((0, 165, 255), 0.0, 10),     # doar chenar portocaliu, fara strat
}
PULSE_HZ = 2.0  # de cate ori pe secunda pulseaza


def draw_alert_overlay(frame, alert_type, timestamp):
    """Deseneaza peste `frame` (in loc) stratul colorat si chenarul.

    Stratul pulseaza (opacitatea variaza sinusoidal), ca sa atraga atentia.
    """
    if alert_type not in STYLES:
        return frame
    color, max_alpha, border = STYLES[alert_type]

    if max_alpha > 0:
        # pulsatie intre 40% si 100% din opacitatea maxima
        pulse = 0.7 + 0.3 * math.sin(2 * math.pi * PULSE_HZ * timestamp)
        alpha = max_alpha * pulse
        layer = np.empty_like(frame)
        layer[:] = color
        # rezultat = (1 - alpha) * imagine + alpha * culoare
        cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0, dst=frame)

    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, border)
    return frame
