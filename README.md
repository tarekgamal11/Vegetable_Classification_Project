# VegVision — Deep Learning Final Project

A 15-class vegetable image classifier built with TensorFlow/Keras and deployed with Streamlit. The complete training workflow uses Google Colab GPU, and the deployment uses the already trained model on CPU.

## Project structure

```
Vegetable_Classification_Project/
├── VegVision_CNN_Improved.ipynb   # Colab training, EDA, evaluation and export
├── app.py                         # Streamlit CPU prediction interface
├── inference.py                   # Image input and prediction helpers
├── requirements.txt               # Deployment dependencies
├── run_app.bat                     # Optional Windows launcher
├── test_inference.py               # Helper smoke tests
├── artifacts/                     # Put the Colab export here
└── .streamlit/config.toml          # App theme
```

## Step 1 — Train 


## Step 2 — Run the deployed app on Windows (CPU)

Open the extracted project folder in your terminal or VS Code. Use Python 3.11 or 3.12. These commands use the virtual environment explicitly, so no PowerShell activation is required.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The browser usually opens at http://localhost:8501. If the port is busy, use the URL printed by Streamlit. Upload a photo of a vegetable; the app displays the predicted class, top three probabilities, and a model evaluation tab.

Alternatively, double-click `run_app.bat` from the extracted project folder.

First installation may download a relatively large TensorFlow package. No GPU or retraining is required for inference. If a Keras model fails to load due to version mismatch, inspect `tensorflow_version` in `artifacts/metadata.json` and install that TensorFlow version if it has a wheel for your Python version. The notebook's exported artifacts are the necessary trained checkpoint; the project ZIP is intentionally model-free before training.

Common problems:
- **app.py not found:** run the command from the folder that actually contains app.py.
- **ModuleNotFoundError:** install requirements with the same virtual-environment Python used to launch Streamlit.
- **The trained model is not installed yet:** check that the files are inside artifacts/, not inside a nested ZIP folder.
- **Model and metadata do not match:** re-extract both files from the same Colab export.
- **TensorFlow installation fails on a newer unsupported Python version:** use Python 3.11/3.12 to create the virtual environment.

## Optional online deployment

After completing training, commit the project files and the generated artifacts to a GitHub repository (do not include the raw dataset or .venv). A Streamlit hosting service can then use app.py as its entry point and install requirements.txt. The compact model is designed to make deployment easier. Check that the model file is actually included in the repository and fits your host's file and memory limits. Public hosting is optional, and no public URL has been provisioned.



## Evaluation and limitations

Use the values produced by your actual run, not an invented target accuracy. The official test set is reserved for final evaluation and is never passed into training or checkpoint selection. This is a closed-set classifier: the model only knows the dataset's classes. Softmax scores can be overconfident on unusual or out-of-distribution photos. The app's 60% warning is a simple heuristic, not an out-of-distribution detector or calibrated probability guarantee.

The dataset was referenced but not trained in the build environment. Run the notebook to produce the actual model, evaluation results and app-ready files. The code and inference-helper tests have been prepared, but the end-to-end TensorFlow/Streamlit run must be completed with the real exported model.
