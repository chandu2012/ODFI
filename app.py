from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os
from PIL import Image
from werkzeug.utils import secure_filename
import base64
import io

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model
MODEL_DIR = 'ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8/saved_model'
detect_fn = tf.saved_model.load(MODEL_DIR)

# Load labels
with open("labels.txt", "r") as f:
    category_index = {i+1: name.strip() for i, name in enumerate(f.readlines())}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    # Get uploaded image
    file = request.files['image']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Load image
    image = Image.open(filepath)
    image_np = np.array(image.convert("RGB"))

    # Run detection
    input_tensor = tf.convert_to_tensor(image_np)
    input_tensor = input_tensor[tf.newaxis, ...]
    detections = detect_fn(input_tensor)

    # Extract detection results
    boxes = detections['detection_boxes'][0].numpy()
    classes = detections['detection_classes'][0].numpy().astype(np.int32)
    scores = detections['detection_scores'][0].numpy()

    height, width, _ = image_np.shape
    detected_classes = []

    for i in range(len(scores)):
        if scores[i] > 0.5:
            class_id = int(classes[i])
            class_name = category_index.get(class_id, 'unknown')
            detected_classes.append(class_name)

            # Draw bounding box
            box = boxes[i]
            y_min, x_min, y_max, x_max = box
            (left, right, top, bottom) = (x_min * width, x_max * width,
                                          y_min * height, y_max * height)
            cv2.rectangle(image_np, (int(left), int(top)), (int(right), int(bottom)), (0, 255, 0), 2)
            cv2.putText(image_np, class_name, (int(left), int(top) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Get user's voice query
    query = request.form['query'].strip().lower()

    found = query in [cls.lower() for cls in detected_classes]
    result_text = f"Found: {query}" if found else f"Not found: {query}"

    # Save result image
    result_img_path = os.path.join(app.config['UPLOAD_FOLDER'], 'result.jpg')
    cv2.imwrite(result_img_path, image_np)

    # Encode result image to display
    _, buffer = cv2.imencode('.jpg', image_np)
    encoded_img = base64.b64encode(buffer).decode('utf-8')

    return render_template('index.html',
                           result=result_text,
                           image_data=encoded_img,
                           voice_output=result_text)

if __name__ == '__main__':
    app.run(debug=True)
