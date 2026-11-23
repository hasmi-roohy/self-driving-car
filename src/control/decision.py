"""Rule-based safety decisions for the video demonstration.

This module is deliberately advisory/simulation-only. It does not interface
with a vehicle and must not be used for real-world driving control.
"""

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Detection:
    """One 2D object detection expressed in pixel coordinates."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def centre_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def bottom(self) -> float:
        return self.y2

    def area_ratio(self, frame_width: int, frame_height: int) -> float:
        box_area = max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)
        return box_area / float(frame_width * frame_height)


@dataclass(frozen=True)
class DriveCommand:
    """A proposed command for visualisation in the driving-scene demo."""

    state: str
    target_speed_percent: int
    brake_percent: int
    steering_angle_radians: float
    reason: str


class SafetyController:
    """Use detector geometry to make simple, conservative demo decisions."""

    VEHICLE_CLASSES = {"Car", "Bus", "Truck", "Motorcycle", "Bicycle"}

    @staticmethod
    def _is_ahead(detection: Detection, frame_width: int, frame_height: int) -> bool:
        """Approximate the ego lane as the central half of the image."""
        centre_lane = frame_width * 0.25 <= detection.centre_x <= frame_width * 0.75
        return centre_lane and detection.bottom >= frame_height * 0.45

    def decide(
        self,
        detections: Iterable[Detection],
        frame_width: int,
        frame_height: int,
        steering_angle_radians: float,
    ) -> DriveCommand:
        """Return the highest-priority simulation command for this frame."""
        detections = list(detections)

        for detection in detections:
            if detection.class_name != "Person" or not self._is_ahead(detection, frame_width, frame_height):
                continue
            if detection.area_ratio(frame_width, frame_height) >= 0.015 or detection.bottom >= frame_height * 0.72:
                return DriveCommand(
                    state="STOP",
                    target_speed_percent=0,
                    brake_percent=100,
                    steering_angle_radians=steering_angle_radians,
                    reason="Person detected close ahead",
                )

        for detection in detections:
            if detection.class_name not in self.VEHICLE_CLASSES or not self._is_ahead(detection, frame_width, frame_height):
                continue
            if detection.area_ratio(frame_width, frame_height) >= 0.08 or detection.bottom >= frame_height * 0.82:
                return DriveCommand(
                    state="SLOW",
                    target_speed_percent=20,
                    brake_percent=65,
                    steering_angle_radians=steering_angle_radians,
                    reason=f"{detection.class_name} detected close ahead",
                )
            return DriveCommand(
                state="SLOW",
                target_speed_percent=45,
                brake_percent=20,
                steering_angle_radians=steering_angle_radians,
                reason=f"{detection.class_name} ahead",
            )

        for detection in detections:
            if detection.class_name != "Stop Sign":
                continue
            if detection.confidence >= 0.40 and detection.area_ratio(frame_width, frame_height) >= 0.001:
                return DriveCommand(
                    state="STOP",
                    target_speed_percent=0,
                    brake_percent=100,
                    steering_angle_radians=steering_angle_radians,
                    reason="Stop sign detected",
                )

        if any(detection.class_name == "Traffic Light" for detection in detections):
            return DriveCommand(
                state="CAUTION",
                target_speed_percent=40,
                brake_percent=0,
                steering_angle_radians=steering_angle_radians,
                reason="Traffic light detected; colour is not classified",
            )

        return DriveCommand(
            state="DRIVE",
            target_speed_percent=100,
            brake_percent=0,
            steering_angle_radians=steering_angle_radians,
            reason="No close hazards detected",
        )
