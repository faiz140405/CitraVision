from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64

app = Flask(__name__)
CORS(app)

@app.route('/', methods=['GET'])
def health_check():
    return jsonify({"status": "online", "message": "Server Siap!"}), 200

# Tambahkan parameter 'invert'
def process_image(image_bytes, method='canny', low=50, high=150, invert=False, auto_enhance=False):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- FITUR BARU: AUTO ENHANCE (CLAHE) ---
    # Ini akan menerangkan bagian gelap tanpa merusak bagian terang
    if auto_enhance:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
    # ----------------------------------------

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    result_img = None

    if method == 'sobel':
        sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=5)
        sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=5)
        result_img = cv2.addWeighted(cv2.convertScaleAbs(sobelx), 0.5, 
                                     cv2.convertScaleAbs(sobely), 0.5, 0)
    else:
        result_img = cv2.Canny(blurred, low, high)

    if invert:
        result_img = cv2.bitwise_not(result_img)

    _, buffer = cv2.imencode('.jpg', result_img)
    jpg_as_text = base64.b64encode(buffer).decode('utf-8')
    return jpg_as_text

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'image' not in request.files:
        return jsonify({'error': 'No image part'}), 400
        
    file = request.files['image']
    method = request.form.get('method', 'canny')
    low_thresh = int(request.form.get('low', 50))
    high_thresh = int(request.form.get('high', 150))
    invert_mode = request.form.get('invert') == 'true'
    
    # TERIMA PARAMETER ENHANCE
    enhance_mode = request.form.get('enhance') == 'true'
    
    img_bytes = file.read()
    
    processed_base64 = process_image(img_bytes, method, low_thresh, high_thresh, invert_mode, enhance_mode)
    
    return jsonify({
        'message': 'Success',
        'image': f"data:image/jpeg;base64,{processed_base64}"
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)