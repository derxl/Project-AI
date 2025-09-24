from flask import Flask, redirect, url_for, request, jsonify, render_template
import torch
import torch.nn as nn
import pretrainedmodels
import numpy as np
from torchvision.transforms import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

letter_dataset = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 
    'K', 'L', 'M', 'N', 'NOTHING', 'O', 'P', 'Q', 'R', 'S', 'T', 
    'U', 'V', 'W', 'X', 'Y', 'Z'
]

app = Flask(__name__, template_folder='html')

# load model
model = pretrainedmodels.__dict__['xception'](pretrained=None)

num_features = model.last_linear.in_features
model.last_linear = nn.Linear(num_features, 27)

model.load_state_dict(torch.load('best_model.pth'))

model.eval()

#augmentation
val_transform = A.Compose([
    A.Resize(299, 299),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

@app.route('/')
def default_route():
    return redirect(url_for('home'))

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    image = Image.open(file.stream).convert('RGB')
    image_np = np.array(image)
    transformed_image = val_transform(image=image_np)['image'].unsqueeze(0)

    # Make prediction
    with torch.no_grad():
        output = model(transformed_image)
        predicted = torch.argmax(output, dim=1).item()
        predicted_class = letter_dataset[predicted]

    # Return the prediction
    return jsonify({'prediction': predicted_class})

@app.route('/debugwebcam', methods=['GET'])
def webcam():
    return render_template('webcam.html')

@app.route('/alfabet', methods=['GET'])
def alfabet():
    return render_template('alfabet.html')

@app.route('/home', methods=['GET'])
def home():
    return render_template('home.html')

@app.route('/register', methods=['GET'])
def register():
    return render_template('register.html')

@app.route('/training', methods=['GET'])
def training():
    return render_template('training.html')

if __name__ == '__main__':
    try:
        app.run(debug=True, port=5001)
    except Exception as e:
        print(f"Error: {e}")
