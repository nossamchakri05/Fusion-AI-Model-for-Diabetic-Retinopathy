from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.utils import secure_filename
import base64
import os
import joblib
import numpy as np

app = Flask(__name__)
app.secret_key = 'Running Flask'

@app.route('/')
def index(): 
    return render_template('index.html')

@app.route('/results', methods=['POST', 'GET'])
def results():
    if request.method == 'POST':
        try:
            # Get the JSON data from the request
            data = request.get_json()
            if not data or 'image' not in data or 'hba1c' not in data:
                return "Invalid data provided", 400

            # Decode the Base64 image data
            base64_image = data['image']
            image_data = base64.b64decode(base64_image)

            # Save the image as a .jpg file
            image_path = os.path.join(os.getcwd(), 'uploaded_retina_image.jpg')
            with open(image_path, 'wb') as image_file:
                image_file.write(image_data)

            # Save the HbA1c level in a variable
            hba1c_level = float(data['hba1c'])
            print(f"HbA1c Level: {hba1c_level}")

        except Exception as e:
            return f"An error occurred: {str(e)}", 500

    # Render the results page
    return render_template('results.html')

if __name__ == "__main__":
    app.run(debug=True)
