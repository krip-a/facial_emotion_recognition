"""
For prediction on new images
"""

import numpy as np

emotion_map = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "neutral",
    5: "sad",
    6: "surprise"
}

def preprocess_image(image):
    image = image.convert("L")
    image = image.resize((48,48))
    image = np.array(image, dtype = np.float32) / 255.0
    image = np.expand_dims(image, axis = -1)
    image = np.expand_dims(image, axis = 0)

    return image

def predict_image(model, image):
    image = preprocess_image(image)

    prediction = model.predict(image, verbose = 0)[0]
    predicted_class = np.argmax(prediction)
    predicted_emotion = emotion_map[predicted_class]

    scores = {
        emotion_map[i]: float(prediction[i])
        for i in range(len(prediction))
    }

    return predicted_emotion, scores