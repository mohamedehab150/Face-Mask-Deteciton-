import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# تحميل موديل YOLOv8n-Face من الملف المحلي
face_model = YOLO("yolov8n-face-lindevs.pt")

# تحميل موديل الكمامة المدرب مسبقًا
mask_model = load_model("mask_model.h5")

def detect_mask(image):
    # YOLO بيشتغل على RGB، وGradio بيدخل الصورة أصلاً RGB
    image_rgb = image.copy()
    results = face_model(image_rgb)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            face_crop = image_rgb[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            face_resized = cv2.resize(face_crop, (128, 128))
            face_input = np.expand_dims(face_resized / 255.0, axis=0)
            pred = mask_model.predict(face_input, verbose=0)[0][0]
            label = "No Mask" if pred > 0.5 else "Mask"
            color = (255, 0, 0) if label == "No Mask" else (0, 255, 0)  # ألوان RGB

            # نرسم على نسخة RGB مباشرة
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image_rgb, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return image_rgb  # بدون أي تحويل إضافي

# واجهة Gradio
iface = gr.Interface(
    fn=detect_mask,
    inputs=gr.Image(type="numpy", label="Upload Image"),
    outputs=gr.Image(type="numpy", label="Result"),
    title="Mask Detection with YOLOv8-Face",
    description="Upload Image"
)

if __name__ == "__main__":
    iface.launch()
