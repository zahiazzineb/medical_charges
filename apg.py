import streamlit as st
from PIL import Image
logo = Image.open('logo.png')  
import pandas as pd
import joblib
df=pd.read_excel('insurance1.xlsx')
st.sidebar.image(logo,width=150)
st.sidebar.title("Health Insurance Predictive System")
page=st.sidebar.radio('select page',['Prediction','Analysis'])
if page=="Analysis":
    st.title("Health Insurance Data Analysis")
    st.write("This is an automated system to predict health insurance charges based on personal information of clients.")
    #st.header("This a header")
    #st.subheader("This is a subheader")
    import joblib
    import pandas as pd
    #df=pd.read_csv("insurance.csv")
    df=pd.read_excel('insurance1.xlsx')
    st.write(df)
    #st.write(df.describe())
    col1,col2,col3,col4=st.columns(4)
    #st.metric("Number of rows",df.shape[0])
    #st.metric("Number of columns",df.shape[1])
    avg_age=df['age'].mean()
    avg_charges=df['charges'].mean()    
    avg_bmi=df['bmi'].mean()
    avg_children=df['children'].mean()
    with col1:
        st.metric("Average Age",f'{avg_age:.0f}')
    with col2:
        st.metric("Average Charges",f'{avg_charges:.2f}')
    with col3:
        st.metric("Average BMI",f'{avg_bmi:.0f}')
    with col4:
        st.metric("Average Children",f'{avg_children:.0f}')
        
    import plotly.express as px
    fig=px.histogram(df,x='age',
                     color='smoker',
                     marginal='box')
    fig.update_layout(bargap=0.2)
    st.plotly_chart(fig)
    
if page == "Prediction":
    st.title("Health Insurance Predictive System")
    st.write("This is an automated system to predict health insurance charges based on personal information of clients.")
    st.write("Enter the patient information")
    import joblib
model=joblib.load("model.joblib")
encoder=joblib.load("encoder.joblib")
st.write("Enter the patient information")

age=st.number_input("age",min_value=18,max_value=64)
sex=st.selectbox("sex",['male','female'])
bmi=st.number_input("bmi",min_value=15.0,max_value=53.0)
children=st.number_input("children",min_value=0,max_value=5)
smoker=st.selectbox("smoker",['yes','no'])
region=st.selectbox("region",['southwest','southeast','northwest','northeast'])
if st.button("Predict"):
    data=pd.DataFrame({"age":[age],
                       "sex":[sex],
                       "bmi":[bmi],
                       "children":[children],
                       "smoker":[smoker],
                       "region":[region]})
    cat_cols=['sex','smoker','region']
    for col in cat_cols:
        data[col]=encoder.fit_transform(data[col])
    prediction=model.predict(data)
    st.write(f"The predicted charges are USD{prediction[0]:.2f}")

