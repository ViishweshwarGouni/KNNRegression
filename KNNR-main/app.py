import streamlit as st
import pandas as pd
import pickle

# Load dataset
df = pd.read_csv(
    "data/zomato.csv",
    encoding="latin1"
)

df.columns=(
    df.columns
    .str.strip()
    .str.replace(" ","_")
    .str.lower()
)

# Load saved files
model=pickle.load(
    open("models/knn_model.pkl","rb")
)

scaler=pickle.load(
    open("models/scaler.pkl","rb")
)

label_encoders=pickle.load(
    open("models/encoders.pkl","rb")
)

target='average_cost_for_two'

X=df.drop(target,axis=1)

st.title(
    "🍽️ Zomato Price Prediction"
)

input_data={}

for col in X.columns:

    if col in label_encoders:

        value=st.selectbox(
            col,
            label_encoders[col].classes_
        )

        input_data[col]=(
            label_encoders[col]
            .transform([value])[0]
        )

    else:

        value=st.number_input(
            col,
            value=float(X[col].mean())
        )

        input_data[col]=value


if st.button("Predict"):

    input_df=pd.DataFrame(
        [input_data]
    )

    input_scaled=scaler.transform(
        input_df
    )

    prediction=model.predict(
        input_scaled
    )

    st.success(
        f"Predicted Cost ₹{prediction[0]:.2f}"
    )