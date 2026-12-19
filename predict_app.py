from tensorflow.keras.models import load_model
from PIL import Image
from src.predict import predict_image

MODEL_PATH = "saved_models/emotion_cnn.keras"
model = load_model(MODEL_PATH, compile = False)

image_path = input("Enter image path: ")
image = Image.open(image_path)

emotion, scores = predict_image(model, image)

print(f"\nPredicted Expression: {emotion}")

print("\nClass Scores:")
for label, score in scores.items():
    print(f"{label.capitalize():10}: {score:.2%}")