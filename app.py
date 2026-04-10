import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Healthcare Recommendation System")

# -----------------------------
# User Database (Stored in Session)
# -----------------------------

if "users" not in st.session_state:
    st.session_state.users = {
        "admin": {"password": "1234", "role": "admin"},
        "suman": {"password": "pass123", "role": "user"}
    }

# -----------------------------
# Session State Initialization
# -----------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "logs" not in st.session_state:
    st.session_state.logs = []

if "user_logs" not in st.session_state:
    st.session_state.user_logs = {}

# -----------------------------
# LOGIN / SIGNUP
# -----------------------------

if not st.session_state.logged_in:

    menu = st.sidebar.selectbox("Select Option", ["Login", "Sign Up"])

    if menu == "Login":

        st.title("🔐 Login - Healthcare System")

        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login"):

            if username in st.session_state.users and st.session_state.users[username]["password"] == password:

                st.session_state.logged_in = True
                st.session_state.username = username
                st.session_state.role = st.session_state.users[username]["role"]

                st.success("Login Successful!")
                st.rerun()

            else:
                st.error("Invalid Username or Password")

    elif menu == "Sign Up":

        st.title("📝 Create New Account")

        new_user = st.text_input("New Username")
        new_password = st.text_input("New Password", type="password")

        if st.button("Create Account"):

            if new_user in st.session_state.users:
                st.warning("Username already exists")

            else:
                st.session_state.users[new_user] = {"password": new_password, "role": "user"}
                st.success("Account created successfully!")
                st.info("Now login with your new account.")

# -----------------------------
# MAIN APPLICATION
# -----------------------------

else:

    st.sidebar.success(f"Logged in as {st.session_state.username}")
    st.sidebar.write(f"Role: {st.session_state.role}")

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

    st.title("🏥 Personalized Healthcare Recommendation System")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Dashboard",
        "🩺 Predict Disease",
        "📜 Prediction History",
        "⚙ Admin Panel"
    ])

# -----------------------------
# Load Dataset
# -----------------------------

    df = pd.read_csv("heart.csv")

# -----------------------------
# Cached Model Training
# -----------------------------

    @st.cache_resource
    def train_model(data):

        X = data[['age','trestbps','chol','thalach']]
        y = data['target']

        y = y.map({0:"Healthy",1:"Heart Disease"})

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier(n_estimators=100, random_state=42)

        model.fit(X_train, y_train)

        accuracy = model.score(X_test, y_test)

        return model, accuracy


    model, accuracy = train_model(df)

# -----------------------------
# Dashboard Tab
# -----------------------------

    with tab1:

        st.header("📊 System Dashboard")

        st.write("Dataset Preview")
        st.dataframe(df.head())

        st.write("Dataset Columns")
        st.write(df.columns)

# -----------------------------
# Prediction Tab
# -----------------------------

    with tab2:

        st.header("🩺 Enter Health Details")

        age = st.number_input("Age", 1, 100)
        bp = st.number_input("Resting Blood Pressure")
        chol = st.number_input("Cholesterol Level")
        hr = st.number_input("Maximum Heart Rate")

        if st.button("Predict Disease"):

            input_data = np.array([[age, bp, chol, hr]])

            prediction = model.predict(input_data)

            probability = model.predict_proba(input_data)

            confidence = np.max(probability) * 100

            # Risk Logic
            if prediction[0] == "Heart Disease":

                if confidence > 80:
                    risk = "High Risk"
                    st.error("🔴 High Risk")

                else:
                    risk = "Moderate Risk"
                    st.warning("🟡 Moderate Risk")

            else:
                risk = "Low Risk"
                st.success("🟢 Low Risk")

            # Health Score
            health_score = max(0, 100 - (chol / 5))
            st.write(f"Health Score: {int(health_score)} / 100")
            st.progress(int(health_score))

            st.subheader("Prediction Result")
            st.success(f"Predicted Condition: {prediction[0]}")
            st.write(f"Model Accuracy: {round(accuracy*100,2)}%")
            st.write(f"Confidence: {round(confidence,2)}%")

            # Logging
            log_entry = {
                "User": st.session_state.username,
                "Prediction": prediction[0],
                "Risk": risk,
                "Confidence": round(confidence,2)
            }

            st.session_state.logs.append(log_entry)

            user = st.session_state.username

            if user not in st.session_state.user_logs:
                st.session_state.user_logs[user] = []

            st.session_state.user_logs[user].append(log_entry)

# -----------------------------
# User History
# -----------------------------

    with tab3:

        st.header("📜 Your Prediction History")

        user = st.session_state.username

        if user in st.session_state.user_logs:

            history_df = pd.DataFrame(st.session_state.user_logs[user])

            st.table(history_df)

            st.subheader("Prediction Distribution")

            fig, ax = plt.subplots()

            history_df["Prediction"].value_counts().plot(kind="bar", ax=ax)

            st.pyplot(fig)

        else:
            st.info("No prediction history yet.")

# -----------------------------
# Admin Dashboard
# -----------------------------

    with tab4:

        if st.session_state.role == "admin":

            st.header("⚙ Admin Dashboard")

            if st.session_state.logs:

                log_df = pd.DataFrame(st.session_state.logs)

                st.table(log_df)

                st.subheader("User Prediction Activity")

                fig2, ax2 = plt.subplots()

                log_df["User"].value_counts().plot(kind="bar", ax=ax2)

                st.pyplot(fig2)

            else:
                st.info("No activity yet.")

        else:
            st.warning("Admin access only.")