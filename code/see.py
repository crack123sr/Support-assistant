import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Support Ticket Results",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Support Ticket Analysis Results")

csv_file = st.file_uploader(
    "Upload Output CSV",
    type=["csv"]
)

if csv_file is not None:

    df = pd.read_csv(csv_file)

    st.success(f"Loaded {len(df)} tickets")

    st.subheader("Results")

    st.dataframe(
        df,
        use_container_width=True,
        height=500
    )

    st.subheader("Filters")

    col1, col2, col3 = st.columns(3)

    with col1:
        status_filter = st.multiselect(
            "Status",
            df["status"].unique()
            if "status" in df.columns
            else []
        )

    with col2:
        area_filter = st.multiselect(
            "Product Area",
            df["product_area"].unique()
            if "product_area" in df.columns
            else []
        )

    with col3:
        request_filter = st.multiselect(
            "Request Type",
            df["request_type"].unique()
            if "request_type" in df.columns
            else []
        )

    filtered_df = df.copy()

    if status_filter:
        filtered_df = filtered_df[
            filtered_df["status"].isin(
                status_filter
            )
        ]

    if area_filter:
        filtered_df = filtered_df[
            filtered_df["product_area"].isin(
                area_filter
            )
        ]

    if request_filter:
        filtered_df = filtered_df[
            filtered_df["request_type"].isin(
                request_filter
            )
        ]

    st.subheader("Filtered Results")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=500
    )

    st.subheader("Statistics")

    col1, col2, col3 = st.columns(3)

    with col1:
        if "status" in df.columns:
            st.bar_chart(
                df["status"].value_counts()
            )

    with col2:
        if "product_area" in df.columns:
            st.bar_chart(
                df["product_area"].value_counts()
            )

    with col3:
        if "request_type" in df.columns:
            st.bar_chart(
                df["request_type"].value_counts()
            )

else:

    st.info(
        "Upload output.csv to view results."
    )