
import streamlit as st
import pandas as pd
import joblib

# Load our trained machine learning model
model = joblib.load("salary_model.pkl")

# Website configuration
st.set_page_config(
    page_title="Annual Salary Predictor",
    page_icon="💰",
    layout="centered"
)

# Website heading
st.title("💰 Annual Salary Prediction System")

st.write(
    "Predict your estimated annual salary "
    "based on your education, experience and skills."
)

st.divider()

# Candidate information form
st.header("Enter Your Details")

experience = st.number_input(
    "Work Experience (Years)",
    min_value=0,
    max_value=15,
    value=2
)

skills = st.selectbox(
    "Select Your Technical Skills",
    [
        "Python",
        "Java",
        "SQL",
        "Python, SQL",
        "Python, Java",
        "Python, Java, SQL",
        "C++, Python",
        "Java, SQL"
    ]
)

cgpa = st.number_input(
    "CGPA",
    min_value=5.0,
    max_value=10.0,
    value=8.5,
    step=0.1
)

education = st.selectbox(
    "Education Qualification",
    [
        "BCA",
        "B.Tech",
        "MCA",
        "M.Tech",
        "MBA"
    ]
)

projects = st.number_input(
    "Number of Projects Completed",
    min_value=0,
    max_value=10,
    value=4
)

st.divider()

# Salary prediction button
if st.button("Predict My Annual Salary", type="primary"):

    candidate = pd.DataFrame({
        "Experience": [experience],
        "Skills": [skills],
        "CGPA": [cgpa],
        "Education": [education],
        "Projects": [projects]
    })

    predicted_salary = model.predict(candidate)[0]

    st.success("Salary Prediction Completed!")

    st.subheader("Your Estimated Annual Salary")

    st.markdown(
        f"## ₹{predicted_salary:,.0f}"
    )

    st.info(
        "This is an illustrative machine learning "
        "estimate, not a guaranteed salary offer."
    )

st.divider()

st.caption(
    "Annual Salary Prediction System | "
    "Powered by Random Forest Regression"
)
