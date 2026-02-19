import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.title("🎓 AI Career Recommendation System")

# Sample Dataset
data = {
    "programming": [8,7,2,3,6,1,9,4,5,2],
    "communication": [5,6,9,8,4,7,5,6,3,8],
    "aptitude": [7,8,6,5,9,4,8,5,6,7],
    "career": [
        "Data Science",
        "Web Development",
        "MBA",
        "Government Jobs",
        "Cyber Security",
        "Government Jobs",
        "Data Science",
        "Web Development",
        "Cyber Security",
        "MBA"
    ]
}

df = pd.DataFrame(data)

X = df[["programming", "communication", "aptitude"]]
y = df["career"]

model = RandomForestClassifier()
model.fit(X, y)

st.subheader("Enter Your Skills (0-10 Scale)")

programming = st.slider("Programming Skill", 0, 10, 5)
communication = st.slider("Communication Skill", 0, 10, 5)
aptitude = st.slider("Aptitude Level", 0, 10, 5)

if st.button("Get Career Recommendation"):
    input_data = np.array([[programming, communication, aptitude]])
    prediction = model.predict(input_data)

    st.success(f"🎯 Recommended Career: {prediction[0]}")

st.markdown("---")
st.write("Developed using Machine Learning & Streamlit")
