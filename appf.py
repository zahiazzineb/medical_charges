import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================
# LOAD FILES
# ==========================

model = joblib.load("model.joblib")
encoder = joblib.load("encoder.joblib")

df = pd.read_csv("insurance.csv")


# ==========================
# LOGO
# ==========================

st.sidebar.image("logo.png", width=150)

st.sidebar.title("Medical Charges App")

page = st.sidebar.radio(
    "Select Page",
    ["Prediction", "Data Analysis"]
)


# =====================================================
# PAGE 1 : PREDICTION
# =====================================================

if page == "Prediction":

    st.title("Medical Charges Prediction")

    st.write("Enter patient information")

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=30
    )

    sex = st.selectbox(
        "Sex",
        ["male", "female"]
    )

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=60.0,
        value=25.0
    )

    children = st.number_input(
        "Children",
        min_value=0,
        max_value=10,
        value=0
    )

    smoker = st.selectbox(
        "Smoker",
        ["yes", "no"]
    )

    region = st.selectbox(
        "Region",
        ["southwest", "southeast", "northwest", "northeast"]
    )


    if st.button("Predict"):

        # Create input dataframe
        data = pd.DataFrame({
            "age": [age],
            "sex": [sex],
            "bmi": [bmi],
            "children": [children],
            "smoker": [smoker],
            "region": [region]
        })


        # Encode categorical columns
        for col in ["sex", "smoker", "region"]:

            data[col] = encoder[col].transform(data[col])


        # Prediction
        prediction = model.predict(data)


        st.success(
            f"Predicted Charges: ${prediction[0]:,.2f}"
        )


# =====================================================
# PAGE 2 : DATA ANALYSIS
# =====================================================

if page == "Data Analysis":

    st.title("Medical Charges Data Analysis")


    # --------------------------
    # DATASET
    # --------------------------

    st.subheader("Dataset")

    st.dataframe(df)


    # --------------------------
    # BASIC INFORMATION
    # --------------------------

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rows",
        df.shape[0]
    )

    col2.metric(
        "Columns",
        df.shape[1]
    )

    col3.metric(
        "Missing Values",
        df.isnull().sum().sum()
    )


    # --------------------------
    # STATISTICS
    # --------------------------

    st.subheader("Statistics")

    st.dataframe(
        df.describe()
    )


    # --------------------------
    # CHARGES BY SEX
    # --------------------------

    st.subheader("Average Charges by Sex")

    charges_sex = df.groupby(
        "sex"
    )["charges"].mean()

    st.bar_chart(charges_sex)


    # --------------------------
    # CHARGES BY SMOKER
    # --------------------------

    st.subheader("Average Charges by Smoker")

    charges_smoker = df.groupby(
        "smoker"
    )["charges"].mean()

    st.bar_chart(charges_smoker)


    # --------------------------
    # AGE VS CHARGES
    # --------------------------

    st.subheader("Age vs Charges")

    fig, ax = plt.subplots()

    sns.scatterplot(
        data=df,
        x="age",
        y="charges",
        ax=ax
    )

    st.pyplot(fig)


    # --------------------------
    # BMI VS CHARGES
    # --------------------------

    st.subheader("BMI vs Charges")

    fig, ax = plt.subplots()

    sns.scatterplot(
        data=df,
        x="bmi",
        y="charges",
        ax=ax
    )

    st.pyplot(fig)


    # --------------------------
    # CORRELATION
    # --------------------------

    st.subheader("Correlation")

    numeric_df = df.select_dtypes(
        include="number"
    )

    corr = numeric_df.corr()

    fig, ax = plt.subplots()

    sns.heatmap(
        corr,
        annot=True,
        ax=ax
    )

    st.pyplot(fig)