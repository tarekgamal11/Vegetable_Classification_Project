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
