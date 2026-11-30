import streamlit as st
from predict import predict

st.title("Iris Species Predictor")
st.write("Enter the measurements of an iris flower.")

sepal_length = st.number_input("Sepal length (cm)", value=5.1)
sepal_width = st.number_input("Sepal width (cm)", value=3.5)
petal_length = st.number_input("Petal length (cm)", value=1.4)
petal_width = st.number_input("Petal width (cm)", value=0.2)

if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.write(f"Predicted species: {species}")
