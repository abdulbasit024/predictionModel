import pickle
import numpy as np
import warnings
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message="X does not have valid feature names")


model_path = r'D:\MachineLearning\modelApi\trainedModel.pkl'  # your saved model

with open(model_path, 'rb') as f:
        model = pickle.load(f)
print("Model loaded successfully!")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
print("Pickle loaded succesfully")

x_new = np.array([[295, 0, 18, 66.6, 64, 0, 0, 50]])

x_new_scaled = scaler.transform(x_new)

predictions = model.predict(x_new_scaled)

print("Predictions:", predictions)
