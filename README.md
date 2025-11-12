# ML Server

Flask-based machine learning server for lung cancer detection using TensorFlow/Keras.

## Setup

1. Create a virtual environment (recommended):

```bash
python -m venv venv
```

2. Activate the virtual environment:

   - Windows: `venv\Scripts\activate`
   - Linux/Mac: `source venv/bin/activate`

3. Install dependencies:

```bash
pip install -r req.txt
```

4. Configure environment variables:

   - Copy `.env.example` to `.env`
   - Update the values as needed

5. Start the server:

```bash
python model_server.py
```

## Environment Variables

- `FLASK_APP` - Flask application file (default: model_server.py)
- `FLASK_ENV` - Environment mode (development/production)
- `FLASK_DEBUG` - Debug mode (True/False)
- `HOST` - Server host (default: 0.0.0.0)
- `PORT` - Server port (default: 5000)
- `MODEL_PATH` - Path to the model file (default: model/lung_cancer_model.h5)
- `IMAGE_SIZE` - Input image size (default: 150)
- `CLASS_LABELS` - Comma-separated class labels (default: lung_aca,lung_n,lung_scc)
- `CORS_ORIGINS` - Allowed CORS origins (default: \*)

## API Endpoints

### POST /predict

Predict lung cancer type from histopathological image.

**Request:**

- Method: POST
- Content-Type: multipart/form-data
- Body: file (image file)

**Response:**

```json
{
  "prediction": "lung_aca",
  "confidence": "95.67%"
}
```

## Class Labels

- `lung_aca` - Lung Adenocarcinoma
- `lung_n` - Normal Lung Tissue
- `lung_scc` - Lung Squamous Cell Carcinoma

## Model

The model expects 150x150 RGB images and outputs predictions for three classes.
