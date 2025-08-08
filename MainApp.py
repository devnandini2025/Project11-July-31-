import streamlit as st  # Must be first
st.set_page_config(page_title="Energy Predictor", layout="wide")

import hashlib, platform, pickle
import pandas as pd, numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Password hashing
def hash_password(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

# Hardcoded users (for demo purposes)
users = {
    "admin": hash_password("admin123"),
    "user": hash_password("user123")
}

# Session state defaults
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = ""

# Login attempt function
def attempt_login(u, pw):
    if u in users and users[u] == hash_password(pw):
        st.session_state.logged_in = True
        st.session_state.username = u

# Login interface
if not st.session_state.logged_in:
    st.markdown("""
    <div style="width:400px;margin:50px auto;padding:30px;background:#f0f2f6;border-radius:15px;
                box-shadow:0 4px 10px rgba(0,0,0,0.1);font-family:'Segoe UI';">
      <h2 style="text-align:center;">🔐 Login</h2>
    </div>""", unsafe_allow_html=True)

    with st.form("login_form"):
        uname = st.text_input("👤 Username")
        pwd   = st.text_input("🔑 Password", type="password")
        if st.form_submit_button("Login"):
            attempt_login(uname, pwd)

    if not st.session_state.logged_in:
        st.error("❌ Invalid username or password")
    st.stop()

# Sidebar and logout
st.sidebar.success(f"✅ Logged in as: {st.session_state.username}")
if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.experimental_rerun()

# App title and versions
st.title("🏡 Residential Energy Consumption Prediction")
st.text(f"Python {platform.python_version()}, "
        f"Pandas {pd.__version__}, NumPy {np.__version__}, "
        f"scikit-learn {sklearn.__version__}, Streamlit {st.__version__}")

# Upload CSV
uploaded = st.file_uploader("📤 Upload Energy CSV", type="csv")
if uploaded:
    df = pd.read_csv(uploaded, parse_dates=[['Date', 'Time']])
    df.set_index('Date_Time', inplace=True)
    df['hour'] = df.index.hour
    st.subheader("📊 Uploaded Data Preview")
    st.dataframe(df.head())

    # Filter extreme values in target
    q_low = df['Global_active_power'].quantile(0.01)
    q_hi = df['Global_active_power'].quantile(0.99)
    df_filtered = df[(df['Global_active_power'] > q_low) & (df['Global_active_power'] < q_hi)]

    # Split data
    X = df_filtered.drop('Global_active_power', axis=1)
    y = df_filtered['Global_active_power']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    # Metrics
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    st.subheader("📈 Model Performance")
    col1, col2, col3 = st.columns(3)
    col1.metric("Mean Squared Error", f"{mse:.4f}")
    col2.metric("R² Score", f"{r2:.4f}")
    col3.metric("Model Accuracy", f"{r2*100:.2f}%")

    # Visualization
    result = pd.DataFrame({"Actual": y_test.values, "Predicted": preds}, index=y_test.index)
    st.line_chart(result)

    # Save model
    with open("energy_model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Prediction form
    st.subheader("🔍 Test Custom Input")
    with st.form("pred_form"):
        gp = st.number_input("Global Reactive Power", 0.0, 1.0, 0.1)
        volt = st.number_input("Voltage", 100.0, 300.0, 240.0)
        gi = st.number_input("Global Intensity", 0.0, 30.0, 10.0)
        sm1 = st.number_input("Sub Metering 1", 0, 100, 0)
        sm2 = st.number_input("Sub Metering 2", 0, 100, 0)
        sm3 = st.number_input("Sub Metering 3", 0, 100, 0)
        hr = st.slider("Hour", 0, 23, 12)

        if st.form_submit_button("Predict"):
            inp = pd.DataFrame([[gp, volt, gi, sm1, sm2, sm3, hr]], columns=[
                "Global_reactive_power", "Voltage", "Global_intensity",
                "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "hour"
            ])
            pred = model.predict(inp)[0]
            st.success(f"🔌 Predicted Global Active Power: **{pred:.3f} kW**")
