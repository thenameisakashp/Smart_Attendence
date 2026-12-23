Required face models for the checked-in camera workflows:

- face_detection_yunet_2023mar.onnx (YuNet detector)
- face_recognition_sface_2021dec.onnx (SFace recognizer)
- face_landmarker.task (MediaPipe Face Landmarker for liveness checks)

All three files are present in this working copy. If they are absent from another copy, restore them to this directory before using face registration or liveness checks. Web class attendance additionally requires class_attendance_web.py, which is currently missing from the project; the model files alone do not make that flow runnable.
