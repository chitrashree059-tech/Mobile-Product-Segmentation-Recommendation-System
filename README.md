# Mobile Product Segmentation and Recommendation System

## Project Overview

The Mobile Product Segmentation and Recommendation System is an end-to-end machine learning project designed to analyse smartphone review data, identify meaningful product segments, and recommend suitable mobile products based on product characteristics and user preferences.

The project processes customer review data, performs exploratory data analysis, creates product-level features, applies K-Means clustering for product segmentation, and builds recommendation systems using structured mobile product information.

An interactive Streamlit application is included to provide market analytics, product segmentation insights, product exploration, similar-product recommendations, and preference-based mobile recommendations.

## Project Objective

The main objectives of this project are to:

- Clean and preprocess mobile review data.
- Perform exploratory data analysis to identify customer and market patterns.
- Transform review-level data into meaningful product-level information.
- Segment mobile products using K-Means clustering.
- Analyse and interpret the characteristics of each product segment.
- Build a similarity-based mobile recommendation system.
- Build a preference-based recommendation system using customer requirements.
- Provide interactive analytics and recommendations through a Streamlit application.
- Generate meaningful business insights from product and customer review data.


## Dataset Overview

The original dataset contains:

- **50,000 customer review records**
- **22 original columns**
- **22 unique mobile products**
- **7 mobile brands**

The dataset includes customer information, product information, pricing, ratings, sentiment, geographical details, purchase verification, feature-specific ratings, review engagement, and review source information.

### Key Features

Some of the important columns include:

- `brand`
- `model`
- `price_usd`
- `rating`
- `sentiment`
- `country`
- `verified_purchase`
- `battery_life_rating`
- `camera_rating`
- `performance_rating`
- `design_rating`
- `display_rating`
- `helpful_votes`

## Data Preprocessing

The preprocessing stage included:

- Checking dataset structure and data types
- Identifying and handling missing values
- Checking duplicate records
- Converting review dates into datetime format
- Preserving categorical information where appropriate
- Creating additional numerical and date-based features
- Preparing clean numerical features for machine learning

### Missing Value Handling

Missing values were handled according to the type and meaning of each feature:

- `price_usd` was filled using the median price.
- `rating` was filled using the median rating.
- Missing `sentiment` values were labelled as `Unknown`.
- Missing `source` values were labelled as `Unknown`.
- A complete numerical local-price feature was derived using USD price and exchange-rate information.

### Feature Engineering

The following additional features were created:

- `price_local_numeric`
- `review_year`
- `review_month`

After preprocessing and feature engineering, the final cleaned review dataset contains **50,000 rows and 25 columns**.

The review-level data was also aggregated into a product-level dataset so that each unique mobile model could be analysed and segmented as a single product.


## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand customer review behaviour, product pricing, brand distribution, sentiment patterns, feature ratings, and relationships between numerical variables.

Interactive visualisations were created using Plotly to support clearer interpretation of the data.

### EDA Analysis Performed

- Review distribution across mobile brands
- Review distribution across countries
- Customer sentiment distribution
- Top-rated and lowest-rated mobile products
- Average mobile price vs average customer rating
- Battery, camera, performance, design, and display rating comparison
- Verified vs non-verified purchase analysis
- Brand-wise price and rating comparison
- Correlation analysis between numerical features

## Key EDA Findings

- The review dataset is relatively balanced across the seven mobile brands.
- Positive sentiment is the largest sentiment category, with 26,282 review records.
- Mobile prices vary substantially across brands, while average product ratings remain within a narrow range.
- The highest average product rating observed was 3.18 for the iPhone 14, while the lowest was 3.07 for the Samsung Galaxy S24.
- Average battery, camera, performance, design, and display ratings are very similar across the complete review dataset.
- Price has approximately zero linear correlation with overall customer rating in this dataset.
- Overall rating has a strong positive correlation of approximately 0.74 with each of the five feature-specific ratings.
- Verified and non-verified purchase reviews show very similar average rating behaviour.
- Feature-specific ratings provide more useful product differentiation than price or overall rating alone.

### Business Interpretation

The analysis indicates that a higher product price does not automatically correspond to higher customer satisfaction. Product-level feature profiles provide more meaningful information for segmentation and recommendation than price alone.

These findings guided the selection of features used in the machine learning stages of the project.## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand customer review behaviour, product pricing, brand distribution, sentiment patterns, feature ratings, and relationships between numerical variables.

Interactive visualisations were created using Plotly to support clearer interpretation of the data.

### EDA Analysis Performed

- Review distribution across mobile brands
- Review distribution across countries
- Customer sentiment distribution
- Top-rated and lowest-rated mobile products
- Average mobile price vs average customer rating
- Battery, camera, performance, design, and display rating comparison
- Verified vs non-verified purchase analysis
- Brand-wise price and rating comparison
- Correlation analysis between numerical features

## Key EDA Findings

- The review dataset is relatively balanced across the seven mobile brands.
- Positive sentiment is the largest sentiment category, with 26,282 review records.
- Mobile prices vary substantially across brands, while average product ratings remain within a narrow range.
- The highest average product rating observed was 3.18 for the iPhone 14, while the lowest was 3.07 for the Samsung Galaxy S24.
- Average battery, camera, performance, design, and display ratings are very similar across the complete review dataset.
- Price has approximately zero linear correlation with overall customer rating in this dataset.
- Overall rating has a strong positive correlation of approximately 0.74 with each of the five feature-specific ratings.
- Verified and non-verified purchase reviews show very similar average rating behaviour.
- Feature-specific ratings provide more useful product differentiation than price or overall rating alone.

### Business Interpretation

The analysis indicates that a higher product price does not automatically correspond to higher customer satisfaction. Product-level feature profiles provide more meaningful information for segmentation and recommendation than price alone.

These findings guided the selection of features used in the machine learning stages of the project.

## Product Segmentation Using K-Means

Product segmentation was performed on the aggregated product-level dataset containing **22 unique mobile models**.

### Clustering Features

The final clustering model used the following six product characteristics:

- Average Price (USD)
- Battery Rating
- Camera Rating
- Performance Rating
- Design Rating
- Display Rating

`brand` and `model` were excluded because they identify products rather than describe measurable product characteristics.

Overall average rating was also excluded from the clustering feature set because the correlation analysis showed a strong relationship between overall rating and the five feature-specific ratings.

### Feature Scaling

StandardScaler was applied before K-Means clustering.

Scaling was necessary because product prices were measured in hundreds of dollars, while feature ratings were measured on a much smaller numerical scale. Standardisation prevented price from dominating the distance calculations simply because of its larger numerical range.

## Selecting the Number of Clusters

Multiple values of K were evaluated using both the **Elbow Method** and **Silhouette Score**.

### Silhouette Scores

- K = 2: **0.2960**
- K = 3: **0.2788**
- K = 4: **0.2080**
- K = 5: **0.2143**
- K = 6: **0.2255**
- K = 7: **0.1922**
- K = 8: **0.1632**

K=2 achieved the highest Silhouette Score. However, the two-cluster solution mainly produced a broad separation between products with stronger and weaker feature ratings.

The K=4 solution provided more detailed and business-interpretable product groups. Therefore, **K=4 was selected as the final clustering solution**, while recognising that its cluster separation is modest.

Because the product-level dataset contains only 22 unique models, the resulting segments are treated as exploratory business groups rather than definitive market segments.

## Final Product Segments

The final K=4 model produced four product segments:

### 1. Premium - Lower Feature Ratings

Premium-priced products with comparatively weaker average battery, camera, performance, design, and display ratings.

**Number of products:** 3

### 2. Premium - Higher Feature Ratings

Premium-priced products with comparatively stronger feature evaluations.

**Number of products:** 3

### 3. Strong and Balanced Features

Products with consistently strong and balanced feature ratings across battery, camera, performance, design, and display. This segment contains products across multiple price levels.

**Number of products:** 10

### 4. Value - Moderate Features

Products with comparatively lower prices and moderate feature ratings.

**Number of products:** 6

## Cluster Interpretation

The clustering results demonstrate that price alone does not determine product quality or customer feature evaluations.

Products at similar price levels can belong to different segments depending on their battery, camera, performance, design, and display profiles. This makes the segmentation useful for product positioning and recommendation scenarios where both price and feature priorities are important.


## Recommendation System

The project implements two recommendation approaches:

1. **Similar-Product Recommendation**
2. **Preference-Based Recommendation**

## Similar-Product Recommendation

The similar-product recommender identifies mobile products with comparable price and feature profiles.

### Recommendation Features

The recommendation system uses:

- Average Price (USD)
- Battery Rating
- Camera Rating
- Performance Rating
- Design Rating
- Display Rating

The features are standardised using `StandardScaler` so that price does not dominate the similarity calculation because of its larger numerical scale.

### Recommendation Method Evaluation

Two similarity approaches were evaluated:

- Cosine Similarity
- Euclidean Distance

Both approaches produced largely consistent recommendation candidates during testing.

For the iPhone 14 test case, the two methods returned the same five candidate products but ranked them differently. Euclidean Distance prioritised the similarly priced and similarly featured iPhone 13.

A second test using the lower-priced Realme 12 Pro also produced relevant alternatives using Euclidean Distance.

Based on these validation examples, **Euclidean Distance on standardised product features was selected as the final similar-product recommendation


## Streamlit Application

An interactive Streamlit application was developed to convert the data analysis, machine learning models, and recommendation logic into a user-friendly web application.

The application contains seven main sections.

### 1. Executive Overview

Provides a high-level summary of the project using key metrics:

- Total Reviews: 50,000
- Unique Products: 22
- Mobile Brands: 7
- Product Segments: 4

A visual project banner is included to provide a clear introduction to the analytics, segmentation, and recommendation capabilities.

### 2. Market Analytics

Provides interactive Plotly visualisations for exploring:

- Review distribution across mobile brands
- Review distribution across countries
- Customer sentiment distribution
- Average mobile price


## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Streamlit
- Joblib
- Jupyter Notebook
- Visual Studio Code

## Machine Learning Techniques

- Data preprocessing
- Feature engineering
- Feature scaling using StandardScaler
- K-Means clustering
- Elbow Method
- Silhouette Score
- Cluster profiling and interpretation
- Cosine Similarity evaluation
- Euclidean Distance recommendation
- Content-based recommendation
- Preference-based filtering

## Project Structure

Important Project Files
app.py - Main Streamlit application.
mobile_segmentation_recommendation.ipynb - Data preprocessing, EDA, clustering, recommendation development, and model evaluation.
Mobile Reviews Sentiment null.csv - Original raw dataset.
Mobile_Reviews_Cleaned_Final.csv - Final cleaned and feature-engineered review-level dataset.
Mobile_Product_Segmentation_Final.csv - Product-level segmentation results.
Mobile_Product_Deployment.csv - Clean product-level dataset used by the Streamlit application.
kmeans_model.pkl - Trained final K=4 K-Means model.
clustering_scaler.pkl - StandardScaler fitted for clustering.
recommendation_scaler.pkl - StandardScaler fitted for the recommendation pipeline.
recommendation_features.pkl - Ordered feature configuration used by the recommendation system.
mobile_dashboard_banner.png - Executive Overview dashboard visual.
requirements.txt - Required Python packages.
.gitignore - Files and folders excluded from Git version control.


How to Run the Project
1. Create a Virtual Environment
PowerShell
python -m venv .venv
2. Activate the Virtual Environment on Windows PowerShell
PowerShell
.\.venv\Scripts\Activate.ps1
3. Install the Required Packages
PowerShell
python -m pip install -r requirements.txt
4. Run the Streamlit Application
PowerShell
python -m streamlit run app.py

The Streamlit application will then be available through the local address displayed in the terminal.

### One important Markdown detail Because the README itself contains code fences, paste the whole section carefully and make sure each command block has both its opening and closing triple backticks.

## Key Business Insights

- Product price alone is not a strong indicator of customer satisfaction in this dataset.
- Feature-specific ratings provide more useful product differentiation than price alone.
- Premium-priced products do not automatically belong to the strongest product segment.
- Products with similar prices can belong to different segments because battery, camera, performance, design, and display ratings influence the clustering.
- The Strong and Balanced Features segment contains products across multiple price levels, indicating that balanced product performance is not limited to premium devices.
- Similar-product recommendations can identify alternatives across different brands when their price and feature profiles are comparable.
- Preference-based filtering allows recommendations to reflect customer budget and feature priorities rather than relying only on overall popularity or brand.

## Project Limitations

- The product-level clustering dataset contains only **22 unique mobile models**, so the identified clusters should be interpreted as exploratory product segments rather than broad smartphone-market conclusions.
- K=4 was selected primarily for its richer business interpretation, although K=2 achieved the highest Silhouette Score.
- Overall and feature-specific ratings are derived from customer reviews and therefore represent the characteristics of this dataset rather than objective hardware performance benchmarks.
- The similar-product recommender is content-based and does not incorporate individual user purchase histories.
- True collaborative filtering was not implemented because the available dataset does not provide sufficiently rich user-product interaction history for meaningful collaborative-filtering evaluation.
- Recommendation relevance was evaluated using feature similarity, price relevance, segment consistency, and manual test cases rather than a classification-style accuracy metric.
- The application recommends only products contained in the project dataset and does not represent current market availability or live pricing.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for mobile product analytics, segmentation, and recommendation.

The project transforms raw customer review data into structured analytical information, generates business insights through exploratory data analysis, and creates product segments using K-Means clustering.

A content-based recommendation system was developed and evaluated using both Cosine Similarity and Euclidean Distance, with Euclidean Distance selected for the final similar-product recommendation workflow. A separate preference-based recommendation system enables users to search for products according to budget and feature requirements.

The final Streamlit application brings together market analytics, product segmentation, product exploration, similar-product recommendations, preference-based recommendations, and business insights within a single interactive interface.

The project demonstrates how structured e-commerce review data can be transformed into explainable machine learning outputs that support product analysis and customer-facing recommendation scenarios.