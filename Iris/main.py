from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel, Field
import gradio as gr

app = FastAPI(title="My Iris Deployment", version="1.0")

class InputDataModel(BaseModel):
    sepal_length: float = Field(default=5.1, description="Sepal length in cm")
    sepal_width: float = Field(default=3.5, description="Sepal width in cm")
    petal_length: float = Field(default=3.4, description="Petal length in cm")
    petal_width: float = Field(default=2.2, description="Petal Width in cm")

class OutputDataModel(BaseModel):
    species: str
    probabilities: dict

@app.on_event("startup")
async def load_model():
    app.model = joblib.load("model.joblib")
    app.species_mapping = {0: "setosa", 1: "versicolor", 2: "virginica"}

# 1. Your original API Endpoint
@app.post("/predict/", response_model=OutputDataModel)
async def predict_species(input: InputDataModel):
    features = np.array([[
        input.sepal_length, input.sepal_width, input.petal_length, input.petal_width
    ]])
    prediction = app.model.predict_proba(features)[0]
    predicted_species = app.species_mapping[np.argmax(prediction)]
    response = {app.species_mapping[i]: round(prob, 2) for i, prob in enumerate(prediction)}
    
    return {"species": predicted_species, "probabilities": response}

# 2. The function that connects the Gradio UI to your loaded model
def ui_predict(sepal_length, sepal_width, petal_length, petal_width):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = app.model.predict_proba(features)[0]
    predicted_species = app.species_mapping[np.argmax(prediction)]
    
    # Calculate confidence percentage for the UI
    confidence = max(prediction) * 100
    return f"Predicted Species: {predicted_species.capitalize()} ({confidence:.1f}% confidence)"

# 3. Define the UI layout
interface = gr.Interface(
    fn=ui_predict,
    inputs=[
        gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=5.1, label="Sepal Length (cm)"),
        gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=3.5, label="Sepal Width (cm)"),
        gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=3.4, label="Petal Length (cm)"),
        gr.Slider(minimum=0.1, maximum=10.0, step=0.1, value=2.2, label="Petal Width (cm)"),
    ],
    outputs=gr.Textbox(label="Result"),
    title="Iris ML Predictor",
    description="Adjust the sliders to classify the flower species."
)

# 4. Mount the UI to the root ("/") of your FastAPI app
app = gr.mount_gradio_app(app, interface, path="/")