import pandas as pd
import streamlit as st
import pickle

st.title("Churn baby Churn 🐧🐧")
df=pd.read_csv("Telco_customer_churn.csv")

#add in a filter
contract = st.selectbox("Contract",df["Contract"].unique())

filtered = df[df["Contract"] == contract]

#write some metrics
st.write("Customers:", len(filtered))
st.write("Churn rate:", round(filtered["Churn Value"].mean(), 3))
st.write("I like Penguins")

st.dataframe(filtered)
#Lets add a barchart
churn_by_internet = filtered.groupby("Internet Service")["Churn Value"].mean()
st.bar_chart(churn_by_internet)

#Lets add the line chart
churn_by_tenure = filtered.groupby("Tenure Months")["Churn Value"].mean()
st.line_chart(churn_by_tenure)

#Will customer Churn
# ---------- use the model ----------
st.header("Will this customer churn?")

# load the pickled model
with open("churn_model.pkl", "rb") as f:
    model = pickle.load(f)

# collect the five inputs
tenure = st.slider("Tenure Months", 0,72,12)
monthly_charges = st.number_input("monthly charge", 0.0, 150.0, 70.0)
new_contract = st.selectbox("contract", df["Contract"].unique())
internet = st.selectbox("service", df["Internet Service"].unique())
payment = st.selectbox("Payment type", df["Payment Method"].unique())

# one row, same column names the model was trained on
new_customer = pd.DataFrame([{
    "Tenure Months": tenure,
    "Monthly Charges": monthly_charges,
    "Contract": new_contract,
    "Internet Service": internet,
    "Payment Method": payment,
}])

# predict
probability = model.predict_proba(new_customer)[0, 1]
st.metric("Chance of Churn",f"{probability:.0%}")
