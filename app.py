# Import Streamlit

import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from sklearn.metrics.pairwise import euclidean_distances

# Load the datasets
product_df = pd.read_csv("Mobile_Product_Deployment.csv")
reviews_df = pd.read_csv("Mobile_Reviews_Cleaned_Final.csv")

# Load recommendation artefacts

recommendation_scaler = joblib.load(
    "recommendation_scaler.pkl"
)

recommendation_features = joblib.load(
    "recommendation_features.pkl"
)

# Prepare scaled product features
recommendation_data = product_df[
    recommendation_features
]

recommendation_scaled = recommendation_scaler.transform(
    recommendation_data
)

# Calculate Euclidean distances between all products
euclidean_matrix = euclidean_distances(
    recommendation_scaled
)

# Configure the webpage
st.set_page_config(
    page_title="Mobile Product Intelligence",
    page_icon="📱",
    layout="wide"
)

# Main title
st.title("📱 Mobile Product Segmentation & Recommendation System")

# Project introduction
st.write(
    "An interactive machine learning application for mobile product "
    "analytics, segmentation, and personalised recommendations."
)

# Sidebar navigation

st.sidebar.title("📱 Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Executive Overview",
        "Market Analytics",
        "Product Segmentation",
        "Product Explorer",
        "Similar Product Finder",
        "Find a Mobile for Me",
        "Business Insights"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Mobile Product Intelligence | Machine Learning Project"
)


# Executive Overview Page

if page == "Executive Overview":

    st.header("Executive Overview")

    st.write(
        "A high-level view of the mobile review dataset, "
        "product portfolio, and machine learning segmentation."
    )

    # Calculate KPI values
    total_reviews = len(reviews_df)
    total_products = product_df["model"].nunique()
    total_brands = product_df["brand"].nunique()
    total_segments = product_df["segment_name"].nunique()

    # Create four KPI columns
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Reviews", f"{total_reviews:,}")

    with col2:
        st.metric("Unique Products", total_products)

    with col3:
        st.metric("Brands", total_brands)

    with col4:
        st.metric("Product Segments", total_segments)

    # Executive overview banner

    st.image(
        "mobile_dashboard_banner.png",
        width="stretch"
    )

# Market Analytics Page

elif page == "Market Analytics":

    st.header("📊 Market Analytics")

    st.write(
        "Explore customer review patterns, brand distribution, "
        "sentiment, pricing, and product performance."
    )

    # Review distribution by brand
    brand_counts = (
        reviews_df["brand"]
        .value_counts()
        .reset_index()
    )

    brand_counts.columns = ["brand", "review_count"]

    fig_brand = px.bar(
        brand_counts,
        x="brand",
        y="review_count",
        color="review_count",
        title="Review Distribution Across Mobile Brands",
        labels={
            "brand": "Mobile Brand",
            "review_count": "Number of Reviews"
        }
    )

    st.plotly_chart(
        fig_brand,
        use_container_width=True
    )

# Review distribution by country

    country_counts = (
        reviews_df["country"]
        .value_counts()
        .reset_index()
    )

    country_counts.columns = ["country", "review_count"]

    fig_country = px.bar(
        country_counts,
        x="country",
        y="review_count",
        color="review_count",
        title="Review Distribution Across Countries",
        labels={
            "country": "Country",
            "review_count": "Number of Reviews"
        }
    )

    st.plotly_chart(
        fig_country,
        use_container_width=True
    )


# Customer sentiment distribution

    sentiment_counts = (
        reviews_df["sentiment"]
        .value_counts()
        .reset_index()
    )

    sentiment_counts.columns = ["sentiment", "review_count"]

    fig_sentiment = px.bar(
        sentiment_counts,
        x="sentiment",
        y="review_count",
        color="sentiment",
        text="review_count",
        title="Customer Review Sentiment Distribution",
        labels={
            "sentiment": "Customer Sentiment",
            "review_count": "Number of Reviews"
        }
    )

# Display values above the bars
    fig_sentiment.update_traces(
        textposition="outside"
    )

    # Give space above the tallest bar
    fig_sentiment.update_yaxes(
        range=[0, 30000]
    )

    st.plotly_chart(
        fig_sentiment,
        use_container_width=True
    )

# Price vs customer rating analysis

    fig_price_rating = px.scatter(
        product_df,
        x="average_price_usd",
        y="average_rating",
        color="brand",
        size="review_count",
        hover_name="model",
        hover_data={
            "brand": True,
            "average_price_usd": ":.2f",
            "average_rating": ":.2f",
            "segment_name": True,
            "review_count": True
        },
        title="Average Mobile Price vs Average Customer Rating",
        labels={
            "average_price_usd": "Average Price (USD)",
            "average_rating": "Average Customer Rating",
            "brand": "Mobile Brand",
            "review_count": "Review Count"
        },
        height=600
    )

    st.plotly_chart(
        fig_price_rating,
        use_container_width=True
    )

# Product Segmentation Page

elif page == "Product Segmentation":

    st.header("🎯 Product Segmentation")

    st.write(
        "Explore the final K=4 product segments created using "
        "K-Means clustering based on price and feature ratings."
    )

    # Count products in each final segment
    segment_counts = (
        product_df["segment_name"]
        .value_counts()
        .reset_index()
    )

    segment_counts.columns = ["segment_name", "product_count"]

    # Create segment distribution chart
    fig_segments = px.bar(
        segment_counts,
        x="segment_name",
        y="product_count",
        color="segment_name",
        text="product_count",
        title="Product Distribution Across Final Segments",
        labels={
            "segment_name": "Product Segment",
            "product_count": "Number of Products"
        }
    )

    fig_segments.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        fig_segments,
        use_container_width=True
    )


# Calculate average feature ratings for each product segment

    segment_profile = (
        product_df.groupby("segment_name")
        [
            [
                "battery_rating",
                "camera_rating",
                "performance_rating",
                "design_rating",
                "display_rating"
            ]
        ]
        .mean()
        .reset_index()
    )

    # Convert the table into long format for the radar chart

    segment_radar = segment_profile.melt(
        id_vars="segment_name",
        var_name="feature",
        value_name="average_rating"
    )

    # Create interactive radar chart

    fig_radar = px.line_polar(
        segment_radar,
        r="average_rating",
        theta="feature",
        color="segment_name",
        line_close=True,
        markers=True,
        title="Feature Profile Comparison Across Product Segments"
    )

    fig_radar.update_traces(
        fill="toself",
        opacity=0.45
    )

    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[2.6, 2.8]
            )
        ),
        legend_title_text="Product Segment",
        height=650
    )

    st.plotly_chart(
        fig_radar,
        use_container_width=True
    )

    # Interactive segment explorer

    st.subheader("Explore Products by Segment")

    selected_segment = st.selectbox(
        "Select a product segment",
        sorted(product_df["segment_name"].unique())
    )

    # Filter products belonging to the selected segment
    segment_products = product_df[
        product_df["segment_name"] == selected_segment
    ].copy()

    # Display the number of products
    st.write(
        f"Products in this segment: {len(segment_products)}"
    )

    # Display useful product information
    st.dataframe(
        segment_products[
            [
                "brand",
                "model",
                "average_price_usd",
                "average_rating",
                "battery_rating",
                "camera_rating",
                "performance_rating",
                "design_rating",
                "display_rating"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

# Product Explorer Page

elif page == "Product Explorer":

    st.header("🔎 Product Explorer")

    st.write(
        "Select a mobile product to explore its pricing, "
        "customer rating, feature performance, and product segment."
    )

    # Create product selection dropdown
    selected_product = st.selectbox(
        "Select a mobile model",
        sorted(product_df["model"].unique())
    )

    # Get the selected product
    product_details = product_df[
        product_df["model"] == selected_product
    ].iloc[0]

    # Display key product metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Average Price",
            f"${product_details['average_price_usd']:.2f}"
        )

    with col2:
        st.metric(
            "Average Rating",
            f"{product_details['average_rating']:.2f} / 5"
        )

    with col3:
        st.metric(
            "Brand",
            product_details["brand"]
        )

    with col4:
        st.metric(
            "Review Count",
            f"{int(product_details['review_count']):,}"
        )

    # Display product segment
    st.info(
        f"Product Segment: {product_details['segment_name']}"
    )

    # Selected product feature profile

    st.subheader("Feature Profile")

    product_features = pd.DataFrame({
        "Feature": [
            "Battery",
            "Camera",
            "Performance",
            "Design",
            "Display"
        ],
        "Rating": [
            product_details["battery_rating"],
            product_details["camera_rating"],
            product_details["performance_rating"],
            product_details["design_rating"],
            product_details["display_rating"]
        ]
    })

    fig_product_features = px.bar(
        product_features,
        x="Feature",
        y="Rating",
        color="Feature",
        text="Rating",
        title=f"{selected_product} - Feature Ratings",
        labels={
            "Rating": "Average Feature Rating"
        }
    )

    fig_product_features.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside"
    )

    fig_product_features.update_yaxes(
        range=[0, 5]
    )

    st.plotly_chart(
        fig_product_features,
        use_container_width=True
    )

# Similar Product Finder Page

elif page == "Similar Product Finder":

    st.header("📱 Similar Product Finder")

    st.write(
        "Select a mobile product to discover the five closest alternatives "
        "based on price, battery, camera, performance, design, and display."
    )

    # Select a mobile model
    selected_model = st.selectbox(
        "Select a mobile model",
        sorted(product_df["model"].unique()),
        key="similar_product_model"
    )

    # Find the selected product's index
    selected_index = product_df[
        product_df["model"] == selected_model
    ].index[0]

    # Get distances from the selected product to all products
    distance_scores = list(
        enumerate(euclidean_matrix[selected_index])
    )

    # Sort from smallest distance to largest
    distance_scores = sorted(
        distance_scores,
        key=lambda item: item[1]
    )

    # Skip the selected product itself and keep Top 5
    nearest_products = distance_scores[1:6]

    # Get the indexes of recommended products
    recommended_indexes = [
        index for index, distance in nearest_products
    ]

    # Prepare recommendation results
    recommendations = product_df.loc[
        recommended_indexes,
        [
            "brand",
            "model",
            "average_price_usd",
            "average_rating",
            "battery_rating",
            "camera_rating",
            "performance_rating",
            "design_rating",
            "display_rating",
            "segment_name"
        ]
    ].copy()

    # Add Euclidean distance
    recommendations["distance"] = [
        round(distance, 4)
        for index, distance in nearest_products
    ]

    st.subheader("Top 5 Similar Products")

    st.dataframe(
        recommendations.rename(
            columns={
                "brand": "Brand",
                "model": "Model",
                "average_price_usd": "Average Price (USD)",
                "average_rating": "Average Rating",
                "battery_rating": "Battery Rating",
                "camera_rating": "Camera Rating",
                "performance_rating": "Performance Rating",
                "design_rating": "Design Rating",
                "display_rating": "Display Rating",
                "segment_name": "Product Segment",
                "distance": "Similarity Distance"
            }
        ),
        use_container_width=True,
        hide_index=True
    )

    # Find a Mobile for Me Page

elif page == "Find a Mobile for Me":

    st.header("⭐ Find a Mobile for Me")

    st.write(
        "Choose your maximum budget and minimum feature requirements "
        "to find mobile products that best match your preferences."
    )

    # User preference inputs
    max_budget = st.slider(
        "Maximum Budget (USD)",
        min_value=300,
        max_value=1200,
        value=600,
        step=50
    )

    min_battery = st.slider(
        "Minimum Battery Rating",
        min_value=1.0,
        max_value=5.0,
        value=2.70,
        step=0.05
    )

    min_camera = st.slider(
        "Minimum Camera Rating",
        min_value=1.0,
        max_value=5.0,
        value=2.70,
        step=0.05
    )

    min_performance = st.slider(
        "Minimum Performance Rating",
        min_value=1.0,
        max_value=5.0,
        value=2.70,
        step=0.05
    )

    # Filter products based on user requirements
    matching_products = product_df[
        (product_df["average_price_usd"] <= max_budget) &
        (product_df["battery_rating"] >= min_battery) &
        (product_df["camera_rating"] >= min_camera) &
        (product_df["performance_rating"] >= min_performance)
    ].copy()

    # Handle no matching products
    if matching_products.empty:

        st.warning(
            "No products matched all your requirements. "
            "Try increasing your budget or reducing one of the minimum ratings."
        )

    else:

        # Rank matching products
        matching_products = matching_products.sort_values(
            by=[
                "average_rating",
                "performance_rating",
                "camera_rating"
            ],
            ascending=False
        )

        top_matches = matching_products.head(5)

        st.subheader("Recommended Products")

        st.write(
            f"{len(matching_products)} products matched your requirements."
        )

        # Create a user-friendly recommendation table

        display_matches = top_matches[
            [
                "brand",
                "model",
                "average_price_usd",
                "average_rating",
                "battery_rating",
                "camera_rating",
                "performance_rating",
                "segment_name"
            ]
        ].rename(
            columns={
                "brand": "Brand",
                "model": "Model",
                "average_price_usd": "Average Price (USD)",
                "average_rating": "Average Rating",
                "battery_rating": "Battery Rating",
                "camera_rating": "Camera Rating",
                "performance_rating": "Performance Rating",
                "segment_name": "Product Segment"
            }
        )

        st.dataframe(
            display_matches,
            use_container_width=True,
            hide_index=True
        )

# Business Insights Page

elif page == "Business Insights":

    st.header("💡 Business Insights")

    st.write(
        "Key findings derived from exploratory analysis, product segmentation, "
        "and the recommendation system."
    )

    st.subheader("📊 Market & Customer Insights")

    st.markdown("""
    - Customer reviews are relatively balanced across the seven mobile brands.
    - Positive sentiment is the largest sentiment category in the review dataset.
    - Mobile prices vary considerably across brands, while average customer ratings remain within a narrow range.
    - Price shows little linear relationship with overall customer rating in this dataset.
    """)

    st.subheader("🎯 Product Segmentation Insights")

    st.markdown("""
    - **Premium - Higher Feature Ratings:** Premium-priced products with comparatively stronger feature evaluations.
    - **Premium - Lower Feature Ratings:** Premium-priced products with comparatively weaker feature evaluations.
    - **Strong and Balanced Features:** Products with consistently balanced battery, camera, performance, design, and display ratings across multiple price levels.
    - **Value - Moderate Features:** Comparatively affordable products with moderate feature performance.
    """)

    st.subheader("📱 Recommendation Insights")

    st.markdown("""
    - Similar-product recommendations use standardised price and feature ratings with Euclidean Distance.
    - Product similarity is based on price, battery, camera, performance, design, and display rather than brand identity alone.
    - Preference-based recommendations allow users to filter products by budget and minimum feature requirements.
    - When no product satisfies all selected preferences, the application provides guidance instead of displaying an empty result.
    """)

    st.subheader("⚠️ Project Limitations")

    st.markdown("""
    - Product-level segmentation is based on 22 unique mobile models, so cluster interpretations should be treated as exploratory.
    - K=4 was selected for richer business interpretation even though K=2 achieved a higher Silhouette Score.
    - The recommendation system is content-based and does not use user purchase histories or collaborative filtering.
    - Recommendations represent products available in this project dataset and should not be interpreted as current market availability.
    """)