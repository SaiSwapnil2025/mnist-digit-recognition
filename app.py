from flask import Flask, request, jsonify, render_template
import numpy as np
import base64
import cv2
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D

app = Flask(__name__)

# -------------------------------
# STEP 1: BETTER TRAINED MODEL
# -------------------------------
print("Loading and training model...")

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Preprocess training data
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
y_train = np.eye(10)[y_train]

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(10, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
# Increased epochs slightly for better convergence
model.fit(x_train, y_train, epochs=5, batch_size=200, verbose=1)

print("Model ready!")

@app.route("/")
def home():
    return render_template("index.html")

# -------------------------------
# STEP 3: REFINED PREDICTION LOGIC
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json['image']
        img_data = base64.b64decode(data.split(',')[1])
        np_arr = np.frombuffer(img_data, np.uint8)
        # Load as Grayscale
        img = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)

        # CRITICAL FIX: Your canvas is already White on Black. 
        # DO NOT invert (255 - img) unless your canvas was Black on White.
        # We just need to ensure it's a clean binary image.
        _, img = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY)

        # 1. Find the bounding box of the digit to center it
        coords = cv2.findNonZero(img)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            img = img[y:y+h, x:x+w]
        else:
            return jsonify({"digit": "?", "confidence": 0})

        # 2. Resize to 20x20 (MNIST standard centers a 20x20 digit in a 28x28 box)
        h, w = img.shape
        if h > w:
            new_h = 20
            new_w = int(w * (20 / h))
        else:
            new_w = 20
            new_h = int(h * (20 / w))
        
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 3. Pad to 28x28
        top = (28 - new_h) // 2
        bottom = 28 - new_h - top
        left = (28 - new_w) // 2
        right = 28 - new_w - left
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        # 4. Final Processing
        img = img.astype('float32') / 255.0
        img = img.reshape(1, 28, 28, 1)

        # Predict
        prediction = model.predict(img)
        digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction))

        return jsonify({
            "digit": digit,
            "confidence": round(confidence * 100, 2)
        })
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)