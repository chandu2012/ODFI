import cv2
import numpy as np
import tensorflow as tf

# Load model
model = tf.saved_model.load('ssd_mobilenet_v2_fpnlite_320x320/saved_model')

# Load class labels
with open('labels.txt', 'r') as f:
    class_names = f.read().splitlines()

def detect_objects(image_path):
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    input_tensor = tf.convert_to_tensor([image_rgb])

    detections = model(input_tensor)

    boxes = detections['detection_boxes'][0].numpy()
    classes = detections['detection_classes'][0].numpy().astype(np.int32)
    scores = detections['detection_scores'][0].numpy()

    h, w, _ = image.shape
    detected_labels = []

    for i in range(len(scores)):
        if scores[i] > 0.5:
            label = class_names[classes[i] - 1]
            detected_labels.append(label)

            y1, x1, y2, x2 = boxes[i]
            x1 = int(x1 * w)
            y1 = int(y1 * h)
            x2 = int(x2 * w)
            y2 = int(y2 * h)

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(image, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    output_path = image_path.replace(".jpg", "_result.jpg").replace(".png", "_result.png")
    cv2.imwrite(output_path, image)

    return output_path, detected_labels
