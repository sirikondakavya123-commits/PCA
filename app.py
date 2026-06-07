import streamlit as st
import pandas as pd
import joblib

# Page Config
st.set_page_config(
    page_title="PCA Dashboard",
    page_icon="📉",
    layout="wide"
)

# Load Data
pca_df = pd.read_csv("data/pca_transformed.csv")

pca_model = joblib.load("models/pca_model.pkl")

# Header
st.markdown(
    """
    <h1 style='text-align:center;color:#4CAF50;'>
    📉 Principal Component Analysis Dashboard
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <p style='text-align:center;font-size:18px;'>
    Dimensionality Reduction using Principal Component Analysis (PCA)
    </p>
    """,
    unsafe_allow_html=True
)

st.write("---")

# Sidebar
page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Overview",
        "📊 PCA Components",
        "📁 Transformed Data"
    ]
)

# Overview
if page == "🏠 Overview":

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Original Features",
            "12"
        )

    with col2:
        st.metric(
            "Reduced Features",
            "2"
        )

    with col3:
        st.metric(
            "Samples",
            len(pca_df)
        )

    st.info(
        """
        PCA reduces the number of features while
        retaining most of the important information.
        """
    )

# PCA Components
elif page == "📊 PCA Components":

    st.subheader("Explained Variance Ratio")

    variance = pca_model.explained_variance_ratio_

    variance_df = pd.DataFrame({
        "Component": ["PC1", "PC2"],
        "Variance Retained": variance
    })

    st.dataframe(
        variance_df,
        use_container_width=True
    )

    st.bar_chart(
        variance_df.set_index("Component")
    )

    st.success(
        f"Total Variance Retained: {variance.sum()*100:.2f}%"
    )

# Transformed Data
elif page == "📁 Transformed Data":

    st.subheader("PCA Reduced Dataset")

    st.dataframe(
        pca_df,
        use_container_width=True
    )

    st.download_button(
        label="⬇ Download PCA Dataset",
        data=pca_df.to_csv(index=False),
        file_name="pca_transformed.csv",
        mime="text/csv"
    )

st.write("---")

st.caption(
    "Built using Streamlit and Scikit-Learn PCA"
)