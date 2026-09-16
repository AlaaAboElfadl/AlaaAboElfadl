import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Urban Mobility Analysis",
    page_icon="🚕",
    layout="wide"
)


# ============================================================
# Paths
# ============================================================

ARTIFACTS_PATH = "streamlit_artifacts"
DATA_PATH = "cab_rides.csv"


# ============================================================
# Load Saved Models / Encoders
# ============================================================

@st.cache_resource
def load_artifacts():

    artifacts = {}

    artifacts["xgb_model"] = joblib.load(
        os.path.join(ARTIFACTS_PATH, "xgb_model.pkl")
    )

    artifacts["scaler"] = joblib.load(
        os.path.join(ARTIFACTS_PATH, "price_scaler.pkl")
    )

    artifacts["encoder"] = joblib.load(
        os.path.join(ARTIFACTS_PATH, "onehot_encoder.pkl")
    )

    artifacts["source_encoder"] = joblib.load(
        os.path.join(ARTIFACTS_PATH, "source_encoder.pkl")
    )

    artifacts["destination_encoder"] = joblib.load(
        os.path.join(ARTIFACTS_PATH, "destination_encoder.pkl")
    )

    artifacts["kmeans_model"] = joblib.load(
        os.path.join(ARTIFACTS_PATH, "kmeans_model.pkl")
    )

    artifacts["cluster_scaler"] = joblib.load(
        os.path.join(ARTIFACTS_PATH, "cluster_scaler.pkl")
    )

    artifacts["mobility_profiles"] = joblib.load(
        os.path.join(ARTIFACTS_PATH, "mobility_profiles.pkl")
    )

    artifacts["location_coordinates"] = joblib.load(
        os.path.join(ARTIFACTS_PATH, "location_coordinates.pkl")
    )

    artifacts["model_features"] = joblib.load(
        os.path.join(ARTIFACTS_PATH, "model_features.pkl")
    )

    return artifacts


artifacts = load_artifacts()

xgb_model = artifacts["xgb_model"]
scaler = artifacts["scaler"]
encoder = artifacts["encoder"]
source_encoder = artifacts["source_encoder"]
destination_encoder = artifacts["destination_encoder"]
kmeans_model = artifacts["kmeans_model"]
cluster_scaler = artifacts["cluster_scaler"]
mobility_profiles = artifacts["mobility_profiles"]
location_coordinates = artifacts["location_coordinates"]
model_features = artifacts["model_features"]


# ============================================================
# Load Dataset
# ============================================================

@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    # Use the same 100,000 records used in the project
    data = data.iloc[:100000].copy()

    return data


data = load_data()


# ============================================================
# Prepare Analysis Data
# ============================================================

analysis_data = data.dropna(subset=["price"]).copy()

analysis_data["time_stamp"] = pd.to_datetime(
    analysis_data["time_stamp"],
    unit="ms"
)

analysis_data["hour"] = analysis_data["time_stamp"].dt.hour
analysis_data["month"] = analysis_data["time_stamp"].dt.month
analysis_data["day_of_week"] = (
    analysis_data["time_stamp"].dt.day_of_week
)

analysis_data["is_rushhour"] = analysis_data["hour"].isin(
    [7, 8, 9, 16, 17, 18]
).astype(int)

analysis_data["is_weekend"] = analysis_data[
    "day_of_week"
].isin([5, 6]).astype(int)


# ============================================================
# Sidebar
# ============================================================

st.sidebar.title("🚕 Urban Mobility Dashboard")

st.sidebar.markdown(
    "Explore ride prices, mobility patterns, "
    "temporal behavior, geographic patterns, and surge analysis."
)

page = st.sidebar.radio(
    "Select a Section",
    [
        "🏠 Overview",
        "💰 Price Prediction",
        "🚦 Mobility Analysis",
        "🗺️ Geographic Analysis",
        "⏰ Temporal Analysis",
        "📈 Surge Analysis"
    ]
)


# ============================================================
# Overview Page
# ============================================================

if page == "🏠 Overview":

    st.title("🚕 Traffic Prediction & Urban Mobility Analysis")

    st.markdown(
        """
        ## Project Overview

        This dashboard analyzes Uber and Lyft ride data in Boston
        to understand ride pricing and urban mobility patterns.

        The project combines:

        - Supervised Learning for ride price prediction
        - Unsupervised Learning for mobility pattern discovery
        - Geographic and temporal analysis
        - Surge analysis
        """
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Dataset Records",
        "100,000"
    )

    col2.metric(
        "Final Model",
        "XGBoost"
    )

    col3.metric(
        "Test R²",
        "0.921"
    )

    col4.metric(
        "Mobility Clusters",
        "10"
    )

    st.divider()

    st.subheader("Final Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "MAE",
        "$1.40"
    )

    col2.metric(
        "RMSE",
        "$2.61"
    )

    col3.metric(
        "R²",
        "92.1%"
    )

    st.divider()

    st.subheader("Project Goals")

    st.write(
        """
        The main goals of this project are to:

        1. Predict ride prices using machine learning.
        2. Identify different mobility patterns using KMeans.
        3. Understand geographic and temporal ride behavior.
        4. Analyze surge patterns and service differences.
        """
    )


# ============================================================
# Price Prediction Page
# ============================================================

elif page == "💰 Price Prediction":

    st.title("💰 Ride Price Prediction")

    st.write(
        "Enter the ride details below to predict the expected ride price."
    )

    locations = sorted(location_coordinates.keys())

    cab_types = list(
        encoder.categories_[0]
    )

    ride_names = list(
        encoder.categories_[1]
    )

    col1, col2 = st.columns(2)

    with col1:

        source = st.selectbox(
            "Pickup Location",
            locations
        )

        cab_type = st.selectbox(
            "Service",
            cab_types
        )

        distance = st.number_input(
            "Distance",
            min_value=0.02,
            max_value=20.0,
            value=2.0,
            step=0.1
        )

        hour = st.slider(
            "Hour of Ride",
            min_value=0,
            max_value=23,
            value=12
        )

    with col2:

        destination = st.selectbox(
            "Destination",
            locations
        )

        ride_name = st.selectbox(
            "Ride Type",
            ride_names
        )

        day_of_week = st.selectbox(
            "Day of Week",
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday"
            ]
        )

        month = st.selectbox(
            "Month",
            list(range(1, 13))
        )

        day = st.slider(
            "Day of Month",
            min_value=1,
            max_value=28,
            value=15
        )

    st.divider()

    if st.button(
        "Predict Price",
        type="primary"
    ):

        # ----------------------------------------------------
        # Temporal Features
        # ----------------------------------------------------

        day_names = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]

        day_of_week_num = day_names.index(
            day_of_week
        )

        is_rushhour = int(
            hour in [7, 8, 9, 16, 17, 18]
        )

        is_weekend = int(
            day_of_week_num in [5, 6]
        )

        # The selected dataset is from a period
        # where the holiday feature was zero.
        is_holiday = 0

        # ----------------------------------------------------
        # Coordinates
        # ----------------------------------------------------

        source_latitude, source_longitude = (
            location_coordinates[source]
        )

        destination_latitude, destination_longitude = (
            location_coordinates[destination]
        )

        # ----------------------------------------------------
        # Haversine Distance
        # ----------------------------------------------------

        def haversine(
            lat1,
            lon1,
            lat2,
            lon2
        ):

            lat1, lon1, lat2, lon2 = map(
                np.radians,
                [
                    lat1,
                    lon1,
                    lat2,
                    lon2
                ]
            )

            dlat = lat2 - lat1
            dlon = lon2 - lon1

            a = (
                np.sin(dlat / 2) ** 2
                +
                np.cos(lat1)
                * np.cos(lat2)
                * np.sin(dlon / 2) ** 2
            )

            return (
                2
                * 6371
                * np.arcsin(
                    np.sqrt(a)
                )
            )

        distance_in_km = haversine(
            source_latitude,
            source_longitude,
            destination_latitude,
            destination_longitude
        )

        # ----------------------------------------------------
        # Target Encoding
        # ----------------------------------------------------

        source_encoded = source_encoder.transform(
            pd.DataFrame(
                {
                    "source": [source]
                }
            )
        )[0][0]

        destination_encoded = destination_encoder.transform(
            pd.DataFrame(
                {
                    "destination": [destination]
                }
            )
        )[0][0]

        # ----------------------------------------------------
        # One-Hot Encoding
        # ----------------------------------------------------

        encoded_values = encoder.transform(
            pd.DataFrame(
                {
                    "cab_type": [cab_type],
                    "name": [ride_name]
                }
            )
        )

        encoded_df = pd.DataFrame(
            encoded_values,
            columns=encoder.get_feature_names_out(
                ["cab_type", "name"]
            )
        )

        # ----------------------------------------------------
        # Numerical Features
        # ----------------------------------------------------

        prediction_data = pd.DataFrame(
            {
                "distance": [distance],
                "source_latitude": [
                    source_latitude
                ],
                "source_longitude": [
                    source_longitude
                ],
                "destination_latitude": [
                    destination_latitude
                ],
                "destination_longitude": [
                    destination_longitude
                ],
                "month": [month],
                "day": [day],
                "day_of_week": [
                    day_of_week_num
                ],
                "hour": [hour],
                "is_rushhour": [
                    is_rushhour
                ],
                "is_weekend": [
                    is_weekend
                ],
                "is_holiday": [
                    is_holiday
                ],
                "distance_in_km": [
                    distance_in_km
                ],
                "source_encoded": [
                    source_encoded
                ],
                "destination_encoded": [
                    destination_encoded
                ]
            }
        )

        # ----------------------------------------------------
        # Combine Features
        # ----------------------------------------------------

        prediction_data = pd.concat(
            [
                prediction_data,
                encoded_df
            ],
            axis=1
        )

        # Make sure feature order matches training
        prediction_data = prediction_data.reindex(
            columns=model_features,
            fill_value=0
        )

        # ----------------------------------------------------
        # Scaling
        # ----------------------------------------------------

        prediction_scaled = scaler.transform(
            prediction_data
        )

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        predicted_price = xgb_model.predict(
            prediction_scaled
        )[0]

        st.success(
            f"Predicted Ride Price: ${predicted_price:.2f}"
        )

        st.metric(
            "Expected Price",
            f"${predicted_price:.2f}"
        )

        st.write(
            f"Calculated Haversine Distance: "
            f"**{distance_in_km:.2f} km**"
        )


# ============================================================
# Mobility Analysis Page
# ============================================================

elif page == "🚦 Mobility Analysis":

    st.title("🚦 Urban Mobility Analysis")

    st.write(
        "KMeans was used to discover 10 different mobility patterns."
    )

    st.subheader("Mobility Profiles")

    st.dataframe(
        mobility_profiles,
        use_container_width=True
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Average Distance")

        st.bar_chart(
            mobility_profiles[
                "average_distance_km"
            ]
        )

    with col2:

        st.subheader("Average Price")

        st.bar_chart(
            mobility_profiles[
                "average_price"
            ]
        )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Most Common Hour")

        st.bar_chart(
            mobility_profiles[
                "most_common_hour"
            ]
        )

    with col2:

        st.subheader("Number of Rides")

        st.bar_chart(
            mobility_profiles[
                "number_of_rides"
            ]
        )


# ============================================================
# Geographic Analysis Page
# ============================================================

elif page == "🗺️ Geographic Analysis":

    st.title("🗺️ Geographic Analysis")

    st.write(
        "Pickup locations are shown based on the recorded ride volume."
    )

    geographic_data = (
        analysis_data
        .groupby("source")
        .agg(
            ride_count=("source", "count"),
            average_price=("price", "mean")
        )
        .reset_index()
    )

    geographic_data["latitude"] = geographic_data[
        "source"
    ].map(
        lambda x: location_coordinates[x][0]
    )

    geographic_data["longitude"] = geographic_data[
        "source"
    ].map(
        lambda x: location_coordinates[x][1]
    )

    map_data = geographic_data[
        [
            "latitude",
            "longitude"
        ]
    ]

    st.map(map_data)

    st.subheader("Top Pickup Locations")

    top_locations = geographic_data.sort_values(
        "ride_count",
        ascending=False
    ).head(10)

    st.dataframe(
        top_locations,
        use_container_width=True
    )


# ============================================================
# Temporal Analysis Page
# ============================================================

elif page == "⏰ Temporal Analysis":

    st.title("⏰ Temporal Analysis")

    # Rides by Hour
    hourly_rides = (
        analysis_data["hour"]
        .value_counts()
        .sort_index()
    )

    st.subheader("Rides by Hour")

    st.line_chart(
        hourly_rides
    )

    # Rides by Day of Week
    daily_rides = (
        analysis_data["day_of_week"]
        .value_counts()
        .sort_index()
    )

    daily_rides.index = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    st.subheader("Rides by Day of Week")

    st.bar_chart(
        daily_rides
    )

    # Rides by Month
    monthly_rides = (
        analysis_data["month"]
        .value_counts()
        .sort_index()
    )

    st.subheader("Rides by Month")

    st.bar_chart(
        monthly_rides
    )


# ============================================================
# Surge Analysis Page
# ============================================================

elif page == "📈 Surge Analysis":

    st.title("📈 Surge Analysis")

    st.write(
        "Analysis of surge multiplier patterns in the recorded rides."
    )

    # Surge distribution
    surge_distribution = (
        analysis_data[
            "surge_multiplier"
        ]
        .value_counts()
        .sort_index()
    )

    st.subheader("Surge Multiplier Distribution")

    st.bar_chart(
        surge_distribution
    )

    # Average surge by hour
    average_surge_hour = (
        analysis_data
        .groupby("hour")["surge_multiplier"]
        .mean()
    )

    st.subheader("Average Surge by Hour")

    st.line_chart(
        average_surge_hour
    )

    # Average surge by service
    average_surge_service = (
        analysis_data
        .groupby("cab_type")[
            "surge_multiplier"
        ]
        .mean()
    )

    st.subheader("Average Surge by Service")

    st.bar_chart(
        average_surge_service
    )