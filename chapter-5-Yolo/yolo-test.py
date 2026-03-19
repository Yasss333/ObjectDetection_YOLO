from ultralytics import YOLO
import cv2

model = YOLO("../Yolo-Weights/yolov8n.pt")  # safer for now

results = model(r"C:\Users\yashm\PycharmProjects\PythonProject\chapter-5-Yolo\images\1.jpg", show=True)
for r in results:
    img = r.plot()  # draw boxes

    img = cv2.resize(img, (800, 600))  # 👈 IMPORTANT FIX

    cv2.imshow("YOLO Output", img)
    cv2.waitKey(0)

cv2.destroyAllWindows()
print(results)