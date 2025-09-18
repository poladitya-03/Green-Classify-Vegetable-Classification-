from flask import Flask, request, render_template
import torch
import cv2
import numpy as np
from PIL import Image
import plotly.express as px
from model import get_model
from torchvision import transforms
import json
import plotly
import base64

app = Flask(__name__)

# Nutritional info (calories and vitamins per 100g)
nutrition_info = {
    "Bean": {"Calories": "31 kcal", "Vitamins": "Vitamin C, K"},
    "Bitter Gourd": {"Calories": "17 kcal", "Vitamins": "Vitamin A, C"},
    "Bottle Gourd": {"Calories": "14 kcal", "Vitamins": "Vitamin C"},
    "Brinjal": {"Calories": "25 kcal", "Vitamins": "Vitamin C, K"},
    "Broccoli": {"Calories": "34 kcal", "Vitamins": "Vitamin C, K"},
    "Cabbage": {"Calories": "25 kcal", "Vitamins": "Vitamin C, K"},
    "Capsicum": {"Calories": "26 kcal", "Vitamins": "Vitamin A, C"},
    "Carrot": {"Calories": "41 kcal", "Vitamins": "Vitamin A, K"},
    "Cauliflower": {"Calories": "25 kcal", "Vitamins": "Vitamin C, K"},
    "Cucumber": {"Calories": "16 kcal", "Vitamins": "Vitamin K"},
    "Papaya": {"Calories": "43 kcal", "Vitamins": "Vitamin A, C"},
    "Potato": {"Calories": "77 kcal", "Vitamins": "Vitamin C, B6"},
    "Pumpkin": {"Calories": "26 kcal", "Vitamins": "Vitamin A, C"},
    "Radish": {"Calories": "16 kcal", "Vitamins": "Vitamin C"},
    "Tomato": {"Calories": "18 kcal", "Vitamins": "Vitamin C, K"}
}

def load_model(num_classes, model_path="vegetable_classifier.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device

def preprocess_image(image):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

# Class names and display names
class_names = ["Bean", "Bitter_Gourd", "Bottle_Gourd", "Brinjal", "Broccoli", 
               "Cabbage", "Capsicum", "Carrot", "Cauliflower", "Cucumber", 
               "Papaya", "Potato", "Pumpkin", "Radish", "Tomato"]
display_names = [name.replace("_", " ") for name in class_names]
model, device = load_model(len(class_names))

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return render_template("index.html", error="No file uploaded")
    
    file = request.files["file"]
    if file.filename == "":
        return render_template("index.html", error="No file selected")
    
    if file:
        image = Image.open(file)
        img_array = np.array(image)
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        img_tensor = preprocess_image(img_array).to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)[0]
            predicted_idx = torch.argmax(probs).item()
            predicted_class = class_names[predicted_idx]
            display_class = display_names[predicted_idx]
            confidence = probs[predicted_idx].item()
        
        # Confidence score chart
        top_indices = probs.argsort(descending=True)[:5]
        top_probs = probs[top_indices].cpu().numpy()
        top_classes = [display_names[idx] for idx in top_indices]
        fig = px.bar(x=top_probs, y=top_classes, labels={"x": "Confidence", "y": "Vegetable"}, 
                     title="Top 5 Predictions")
        fig.update_layout(
            plot_bgcolor='#ffffff',
            paper_bgcolor='#ffffff',
            font_color='#2e2e2e',
            title_font_color='#2980b9',
            xaxis_gridcolor='#ecf0f1',
            yaxis_gridcolor='#ecf0f1'
        )
        graph_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        
        # Convert image data to base64
        image_data = file.read()
        image_base64 = base64.b64encode(image_data).decode('utf-8')
        
        return render_template(
            "output.html",
            prediction=display_class,
            confidence=f"{confidence:.2%}",
            nutrition=nutrition_info[display_class],
            graph_json=graph_json,
            image_data=image_base64
        )

@app.route("/about")
def about():
    return render_template("index.html", show_about=True)

if __name__ == "__main__":
    app.run(debug=True)