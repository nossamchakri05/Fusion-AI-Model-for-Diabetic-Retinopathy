# Fusion AI Model for Diabetic Retinopathy

A web-based application that uses an ensemble of deep learning models (EfficientNet + GoogLeNet) combined with a meta-learner to detect and classify diabetic retinopathy from retinal images. The system incorporates patient HbA1c levels to improve prediction accuracy and provides explainable AI through Grad-CAM visualizations.

## 🎯 Project Overview

Diabetic retinopathy is a serious complication of diabetes that can lead to blindness if not detected early. This project leverages state-of-the-art deep learning techniques to:
- Accurately detect diabetic retinopathy stages from retinal fundus images
- Incorporate clinical HbA1c data for improved predictions
- Provide interpretable results with Grad-CAM heatmaps showing the model's focus areas
- Deliver predictions through an intuitive web interface

## ✨ Key Features

- **Dual CNN Architecture**: Combines EfficientNet and GoogLeNet for robust feature extraction
- **Meta-Learner Fusion**: Ensemble approach using gradient boosting to combine model predictions
- **Clinical Integration**: Incorporates HbA1c levels as additional input features
- **Explainable AI**: Grad-CAM visualization for model interpretability
- **Web Interface**: User-friendly Flask application for easy access
- **Real-time Processing**: Fast inference on GPU/CPU

## 🏗️ Architecture

### Model Components

1. **EfficientNet**
   - Lightweight yet powerful CNN architecture
   - Pre-trained on large-scale image datasets
   - Efficient feature extraction with minimal computational overhead

2. **GoogLeNet (Inception)**
   - Multi-scale feature extraction using Inception modules
   - Parallel convolutional pathways
   - Complementary to EfficientNet for ensemble diversity

3. **Meta-Learner**
   - Gradient Boosting Classifier
   - Combines predictions from both models
   - Integrates HbA1c level as a clinical feature
   - Final classification stage for improved accuracy

### Grad-CAM Visualization
- Visual explanations of model decisions
- Highlights regions important for prediction
- Helps clinicians understand model reasoning

## 📁 Project Structure

```
Fusion-AI-Model-for-Diabetic-Retinopathy/
├── app.py                          # Flask web application
├── modelcode.py                    # Model loading and inference pipeline
├── efficientnet_model.json         # EfficientNet architecture
├── efficientnet_model.weights.h5   # EfficientNet pre-trained weights
├── googlenet_model.json            # GoogLeNet architecture
├── googlenet_model.weights.h5      # GoogLeNet pre-trained weights
├── meta_learner.pkl                # Gradient Boosting meta-learner
├── templates/
│   ├── index.html                  # Upload and input page
│   └── results.html                # Results display page
└── README.md                       # This file
```

## 🚀 Installation

### Prerequisites
- Python 3.7+
- pip package manager
- CUDA (optional, for GPU acceleration)

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/nossamchakri05/Fusion-AI-Model-for-Diabetic-Retinopathy.git
   cd Fusion-AI-Model-for-Diabetic-Retinopathy
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 📋 Dependencies

- Flask - Web framework
- TensorFlow/Keras - Deep learning framework
- OpenCV - Image processing
- NumPy - Numerical computing
- Matplotlib - Visualization
- scikit-learn - Machine learning utilities
- joblib - Model persistence

Install all dependencies:
```bash
pip install flask tensorflow keras opencv-python numpy matplotlib scikit-learn joblib werkzeug
```

## 🎮 Usage

### Running the Web Application

1. **Start the Flask server**
   ```bash
   python app.py
   ```

2. **Access the application**
   - Open your browser and navigate to `http://localhost:5000`

3. **Upload and Predict**
   - Upload a retinal fundus image (JPEG, PNG)
   - Enter the patient's HbA1c level (0-20)
   - Click "Submit" to get predictions and Grad-CAM visualizations

### Using the Model Directly

```python
from modelcode import preprocess_image, grad_cam, overlay_heatmap
import numpy as np
from keras.models import model_from_json

# Load models
with open('efficientnet_model.json', 'r') as f:
    efficientnet = model_from_json(f.read())
efficientnet.load_weights('efficientnet_model.weights.h5')

# Preprocess image
img = preprocess_image('path/to/image.jpg', target_size=(300, 300))

# Get prediction
prediction = efficientnet.predict(img)

# Generate Grad-CAM
heatmap = grad_cam(efficientnet, img, last_conv_layer_name='top_conv')
overlay = overlay_heatmap(heatmap, 'path/to/image.jpg')
```

## 📊 Model Performance

- **EfficientNet**: Specialized for efficient feature extraction
- **GoogLeNet**: Multi-scale pattern recognition
- **Ensemble Accuracy**: Improved through meta-learner fusion

*Note: Specific accuracy metrics should be updated after evaluation on your dataset*

## 🔍 Input Requirements

**Retinal Image**
- Format: JPEG, PNG
- Size: Recommended 300×300 pixels or larger
- Quality: Clear fundus photographs
- Resolution: Standard retinal imaging resolution

**HbA1c Level**
- Range: 0-20 (percentage)
- Typical values: 4-14% for most patients
- Used as an additional feature for the meta-learner

## 📈 Output

The system provides:
- **Classification**: Diabetic retinopathy stage/presence
- **Confidence Score**: Probability of prediction
- **Grad-CAM Visualizations**: 
  - EfficientNet focus areas
  - GoogLeNet focus areas
- **Clinical Recommendation**: Whether further consultation is needed

## 🛠️ Model Training (Advanced)

To retrain the meta-learner with your own data:

```python
from modelcode import preprocess_image
from keras.models import model_from_json
import joblib
from sklearn.ensemble import GradientBoostingClassifier

# Preprocess dataset
X_train = []  # Feature vectors
y_train = []  # Labels

# Combine model predictions
efficientnet_preds = efficientnet_model.predict(X_train)
googlenet_preds = googlenet_model.predict(X_train)
combined = np.concatenate([efficientnet_preds, googlenet_preds], axis=1)

# Train meta-learner
meta_learner = GradientBoostingClassifier()
meta_learner.fit(combined, y_train)
joblib.dump(meta_learner, 'meta_learner.pkl')
```

## 📝 API Endpoints

### `GET /`
- Returns the upload page

### `POST /results`
- **Request**: JSON with Base64 encoded image and HbA1c level
- **Response**: Results page with predictions and visualizations
- **Parameters**:
  - `image`: Base64 encoded image
  - `hba1c`: HbA1c level (float)

## ⚠️ Disclaimer

This system is a research/development tool and should NOT be used as a substitute for professional medical diagnosis. Always consult with qualified healthcare professionals for medical decisions. The model predictions should be used only to support clinical decision-making, not replace it.

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Submit a Pull Request

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 👨‍💼 Author

**Nossam Chakri**
- GitHub: [@nossamchakri05](https://github.com/nossamchakri05)

## 🔗 References

- EfficientNet: [Tan & Le (2019)](https://arxiv.org/abs/1905.11946)
- GoogLeNet/Inception: [Szegedy et al. (2015)](https://arxiv.org/abs/1409.4842)
- Grad-CAM: [Selvaraju et al. (2017)](https://arxiv.org/abs/1610.02055)
- Diabetic Retinopathy Research: [American Diabetes Association](https://www.diabetes.org/)

## 📞 Support

For issues, questions, or suggestions, please open an issue on the GitHub repository.

---

**Last Updated**: December 2025
