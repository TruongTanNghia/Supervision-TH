import cv2
import supervision as sv
from ultralytics import YOLO

from display import show_frame, close_windows

model = YOLO("yolov8n.pt")
image = next(sv.get_video_frames_generator("vehicles.mp4"))
results = model(image)[0]
detections = sv.Detections.from_ultralytics(results)

# Khởi tạo annotator (tạo 1 lần, dùng lại nhiều lần)
box_annotator = sv.BoxAnnotator(thickness=2)
label_annotator = sv.LabelAnnotator(
    text_scale=0.5,
    text_thickness=1,
    text_position=sv.Position.TOP_LEFT,
)

# Tạo nhãn tùy biến: "car 0.87"
labels = [
    f"{class_name} {conf:.2f}"
    for class_name, conf
    in zip(detections.data["class_name"], detections.confidence)
]

# Vẽ (luôn copy để giữ ảnh gốc)
annotated = image.copy()
annotated = box_annotator.annotate(scene=annotated, detections=detections)
annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

# 🖥️ Hiện lên cửa sổ xem ngay (bấm phím bất kỳ để đóng)
show_frame(annotated, wait=0)
close_windows()

# (Tùy chọn) muốn lưu lại thì thêm:
cv2.imwrite("bai2_output.jpg", annotated)
