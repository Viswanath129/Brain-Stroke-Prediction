import os
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
from PIL import Image
import gradio as gr

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------------
DATA_PATH = "healthcare-dataset-stroke-data.csv"

if not os.path.exists(DATA_PATH):
    print(f"Warning: {DATA_PATH} not found. Please place the CSV file in the root folder.")
else:
    df = pd.read_csv(DATA_PATH)
    
    # Preprocessing Data Frame
    df_model = df.copy().drop('id', axis=1)
    df_model['gender'] = df_model['gender'].replace('Other', df_model['gender'].mode()[0])

    X = df_model.drop('stroke', axis=1)
    y = df_model['stroke']

    categorical_features = X.select_dtypes(include=['object']).columns
    numerical_features = X.select_dtypes(include=np.number).columns

    # Build Transformers
    numerical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='mean'))])
    categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---------------------------------------------------------
    # 2. TRAIN XGBOOST MODEL
    # ---------------------------------------------------------
    scale_pos_weight_val = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

    xgb_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=42,
            n_estimators=100,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight_val
        ))
    ])

    xgb_pipeline.fit(X_train, y_train)
    xgb_acc = accuracy_score(y_test, xgb_pipeline.predict(X_test))
    print(f"✅ XGBoost Model Accuracy: {xgb_acc:.4f}")

    with open('stroke_prediction_xgboost_model.pkl', 'wb') as f:
        pickle.dump(xgb_pipeline, f)

    # ---------------------------------------------------------
    # 3. TRAIN LOGISTIC REGRESSION MODEL
    # ---------------------------------------------------------
    lr_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(solver='liblinear', random_state=42, class_weight='balanced'))
    ])

    lr_pipeline.fit(X_train, y_train)
    lr_acc = accuracy_score(y_test, lr_pipeline.predict(X_test))
    print(f"✅ Logistic Regression Accuracy: {lr_acc:.4f}")

    with open('stroke_prediction_model.pkl', 'wb') as f:
        pickle.dump(lr_pipeline, f)

# ---------------------------------------------------------
# 4. GRADIO INTERFACE DEMO
# ---------------------------------------------------------
def process_mri_demo(image: Image.Image) -> str:
    """
    Demonstration interface for uploaded brain MRI images.
    Note: Communicates dimensions and structural specifications.
    """
    if image is None:
        return "No image uploaded. Please upload a brain scan."
    
    w, h = image.size
    return f"Image Uploaded Successfully! Dimensions: {w}x{h} px.\n\nNOTE: Tabular ML models (XGBoost/Logistic Regression) cannot process raw pixel matrices. Transitioning to full image inference requires a pre-trained 3D Convolutional Neural Network (CNN) pipeline."

iface = gr.Interface(
    fn=process_mri_demo,
    inputs=gr.Image(type="pil", label="Upload Brain Scan / MRI"),
    outputs=gr.Textbox(label="Diagnostic Output / System Status"),
    title="Brain Stroke Diagnostic Framework",
    description="Upload a photo or brain MRI scan to verify dimensions and inspect the modern deep learning framework integration."
)

if __name__ == "__main__":
    iface.launch()
