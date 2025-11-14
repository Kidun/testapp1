import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from datetime import datetime
import pickle
import os

# Page configuration
st.set_page_config(
    page_title="Computer Prices Analysis",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load data with caching
@st.cache_data
def load_data():
    """Load the computer prices dataset"""
    try:
        df = pd.read_csv('all_computer_prices.csv')
        return df
    except FileNotFoundError:
        st.error("Dataset not found. Please download it from Kaggle and place it in the project directory.")
        return None

# Sidebar navigation
st.sidebar.title("💻 Computer Prices Explorer")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["📖 About", "📊 Data Visualization", "📈 Time Series Analysis",
     "❓ Q&A", "🗺️ Manufacturer Map", "🤖 Price Prediction", "💬 AI Chat"]
)

# Load data
df = load_data()

# ============================================================================
# PAGE 1: About / README
# ============================================================================
if page == "📖 About":
    st.title("Computer Prices Dataset Explorer")
    st.markdown("## Welcome to the Computer Prices Analysis Application")

    st.markdown("""
    ### 📋 Project Description

    This interactive application provides comprehensive analysis of computer prices from various manufacturers.
    The dataset contains detailed specifications and pricing information for computers, allowing users to:

    - **Visualize** pricing trends and specifications
    - **Analyze** temporal patterns in computer releases
    - **Predict** prices based on specifications
    - **Explore** manufacturer distributions globally
    - **Interact** with AI for insights

    ### 📊 Dataset Overview

    The dataset includes information about computer models with specifications such as:
    - Brand and model information
    - Processor specifications (CPU type, speed)
    - Memory and storage details
    - Display characteristics
    - Graphics card information
    - Operating system
    - Price in various currencies
    """)

    # Display two illustrative images
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Computer Evolution")
        st.image("https://images.unsplash.com/photo-1593642632823-8f785ba67e45?w=600",
                 caption="Source: Unsplash - Modern laptop computers")

    with col2:
        st.markdown("### Data Analysis")
        st.image("https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=600",
                 caption="Source: Unsplash - Data analytics and visualization")

    # Display sample data
    if df is not None:
        st.markdown("### 📑 Sample Data")
        st.markdown(f"**Dataset shape:** {df.shape[0]} rows × {df.shape[1]} columns")
        st.dataframe(df.head(10), use_container_width=True)

        st.markdown("### 📈 Quick Statistics")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            if 'Brand' in df.columns:
                st.metric("Brands", df['Brand'].nunique())
        with col3:
            if 'Price' in df.columns or 'Price (Euro)' in df.columns:
                price_col = 'Price' if 'Price' in df.columns else 'Price (Euro)'
                st.metric("Avg Price", f"${df[price_col].mean():.2f}")
        with col4:
            if 'Year' in df.columns or 'Release Year' in df.columns:
                year_col = 'Year' if 'Year' in df.columns else 'Release Year'
                st.metric("Year Range", f"{df[year_col].min()}-{df[year_col].max()}")

# ============================================================================
# PAGE 2: Data Visualization
# ============================================================================
elif page == "📊 Data Visualization":
    st.title("Data Visualization Dashboard")

    if df is None:
        st.error("Please load the dataset first")
    else:
        st.markdown("### Comprehensive Dataset Analysis")

        # Identify columns for visualization
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

        # Create tabs for different visualizations
        tab1, tab2, tab3 = st.tabs(["📊 Categorical Data", "📈 Numeric Distributions", "🔍 Correlations"])

        with tab1:
            st.subheader("Categorical Data Analysis")

            # Use columns for layout
            cat_cols_to_plot = [col for col in categorical_cols if df[col].nunique() < 50][:6]

            for i in range(0, len(cat_cols_to_plot), 2):
                col1, col2 = st.columns(2)

                with col1:
                    if i < len(cat_cols_to_plot):
                        col_name = cat_cols_to_plot[i]
                        value_counts = df[col_name].value_counts().head(10)
                        fig = px.pie(values=value_counts.values, names=value_counts.index,
                                    title=f"Distribution of {col_name}")
                        st.plotly_chart(fig, use_container_width=True)

                with col2:
                    if i + 1 < len(cat_cols_to_plot):
                        col_name = cat_cols_to_plot[i + 1]
                        value_counts = df[col_name].value_counts().head(10)
                        fig = px.bar(x=value_counts.index, y=value_counts.values,
                                    title=f"Top 10 {col_name}",
                                    labels={'x': col_name, 'y': 'Count'})
                        st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.subheader("Numeric Data Distributions")

            # Plot histograms for numeric columns
            for i in range(0, len(numeric_cols), 2):
                col1, col2 = st.columns(2)

                with col1:
                    if i < len(numeric_cols):
                        col_name = numeric_cols[i]
                        fig = px.histogram(df, x=col_name, title=f"Distribution of {col_name}",
                                         marginal="box")
                        st.plotly_chart(fig, use_container_width=True)

                with col2:
                    if i + 1 < len(numeric_cols):
                        col_name = numeric_cols[i + 1]
                        fig = px.histogram(df, x=col_name, title=f"Distribution of {col_name}",
                                         marginal="box")
                        st.plotly_chart(fig, use_container_width=True)

        with tab3:
            st.subheader("Correlation Analysis")

            if len(numeric_cols) > 1:
                # Correlation heatmap
                corr_matrix = df[numeric_cols].corr()
                fig = px.imshow(corr_matrix,
                               text_auto=True,
                               aspect="auto",
                               title="Correlation Heatmap",
                               color_continuous_scale="RdBu_r")
                st.plotly_chart(fig, use_container_width=True)

                # Scatter plots for highly correlated features
                st.subheader("Key Relationships")
                col1, col2 = st.columns(2)

                if len(numeric_cols) >= 2:
                    with col1:
                        fig = px.scatter(df, x=numeric_cols[0], y=numeric_cols[1],
                                       title=f"{numeric_cols[0]} vs {numeric_cols[1]}",
                                       trendline="ols")
                        st.plotly_chart(fig, use_container_width=True)

                if len(numeric_cols) >= 3:
                    with col2:
                        fig = px.scatter(df, x=numeric_cols[0], y=numeric_cols[2],
                                       title=f"{numeric_cols[0]} vs {numeric_cols[2]}",
                                       trendline="ols")
                        st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PAGE 3: Time Series Analysis
# ============================================================================
elif page == "📈 Time Series Analysis":
    st.title("Time Series Analysis")

    if df is None:
        st.error("Please load the dataset first")
    else:
        st.markdown("### Computer Release Dynamics by Year")

        # Find year column
        year_col = None
        for col in df.columns:
            if 'year' in col.lower():
                year_col = col
                break

        if year_col is None:
            st.warning("No year column found in the dataset")
        else:
            # Date range selection
            st.subheader("Select Time Range")
            col1, col2 = st.columns(2)

            min_year = int(df[year_col].min())
            max_year = int(df[year_col].max())

            with col1:
                start_year = st.number_input("Start Year (leave empty for all)",
                                            min_value=min_year,
                                            max_value=max_year,
                                            value=None,
                                            placeholder="Optional")

            with col2:
                end_year = st.number_input("End Year (leave empty for all)",
                                          min_value=min_year,
                                          max_value=max_year,
                                          value=None,
                                          placeholder="Optional")

            # Filter data
            filtered_df = df.copy()
            if start_year is not None:
                filtered_df = filtered_df[filtered_df[year_col] >= start_year]
            if end_year is not None:
                filtered_df = filtered_df[filtered_df[year_col] <= end_year]

            # Plot release dynamics
            st.subheader("Release Trends")

            # Total releases per year
            yearly_counts = filtered_df.groupby(year_col).size().reset_index(name='Count')
            fig1 = px.line(yearly_counts, x=year_col, y='Count',
                          title="Total Computer Releases by Year",
                          markers=True)
            st.plotly_chart(fig1, use_container_width=True)

            # Releases by brand over time
            if 'Brand' in df.columns or 'Manufacturer' in df.columns:
                brand_col = 'Brand' if 'Brand' in df.columns else 'Manufacturer'
                top_brands = filtered_df[brand_col].value_counts().head(5).index
                brand_yearly = filtered_df[filtered_df[brand_col].isin(top_brands)].groupby([year_col, brand_col]).size().reset_index(name='Count')

                fig2 = px.line(brand_yearly, x=year_col, y='Count', color=brand_col,
                              title=f"Top 5 {brand_col} Release Trends",
                              markers=True)
                st.plotly_chart(fig2, use_container_width=True)

            # Display code
            st.subheader("Code for Visualization")
            with st.expander("Show Code"):
                st.code("""
# Filter data based on year range
filtered_df = df.copy()
if start_year is not None:
    filtered_df = filtered_df[filtered_df[year_col] >= start_year]
if end_year is not None:
    filtered_df = filtered_df[filtered_df[year_col] <= end_year]

# Count releases per year
yearly_counts = filtered_df.groupby(year_col).size().reset_index(name='Count')

# Create line chart
fig = px.line(yearly_counts, x=year_col, y='Count',
              title="Total Computer Releases by Year",
              markers=True)
                """, language="python")

# ============================================================================
# PAGE 4: Q&A Form
# ============================================================================
elif page == "❓ Q&A":
    st.title("Dataset Q&A")

    if df is None:
        st.error("Please load the dataset first")
    else:
        st.markdown("### Interactive Questions About the Dataset")

        # Ready-made questions with buttons
        st.subheader("Quick Questions")

        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("📊 How many records?"):
                st.success(f"The dataset contains **{len(df):,} records**")

        with col2:
            if st.button("💰 What's the average price?"):
                price_col = None
                for col in df.columns:
                    if 'price' in col.lower():
                        price_col = col
                        break
                if price_col:
                    st.success(f"Average price: **${df[price_col].mean():.2f}**")

        with col3:
            if st.button("🏢 How many brands?"):
                brand_col = None
                for col in df.columns:
                    if 'brand' in col.lower() or 'manufacturer' in col.lower():
                        brand_col = col
                        break
                if brand_col:
                    st.success(f"**{df[brand_col].nunique()}** unique brands")

        st.markdown("---")

        # Custom questions with various input types
        st.subheader("Custom Queries")

        # Radio button question
        st.markdown("**1. Select a brand to view statistics:**")
        brand_col = None
        for col in df.columns:
            if 'brand' in col.lower() or 'manufacturer' in col.lower():
                brand_col = col
                break

        if brand_col:
            top_brands = df[brand_col].value_counts().head(5).index.tolist()
            selected_brand = st.radio("Choose brand:", top_brands, horizontal=True)

            if selected_brand:
                brand_data = df[df[brand_col] == selected_brand]
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Models", len(brand_data))
                with col2:
                    price_col = next((col for col in df.columns if 'price' in col.lower()), None)
                    if price_col:
                        st.metric("Avg Price", f"${brand_data[price_col].mean():.2f}")
                with col3:
                    st.metric("Market Share", f"{len(brand_data)/len(df)*100:.1f}%")

        # Slider question
        st.markdown("**2. Filter by price range:**")
        price_col = next((col for col in df.columns if 'price' in col.lower()), None)
        if price_col:
            min_price, max_price = float(df[price_col].min()), float(df[price_col].max())
            price_range = st.slider("Select price range:",
                                   min_value=min_price,
                                   max_value=max_price,
                                   value=(min_price, max_price))

            filtered = df[(df[price_col] >= price_range[0]) & (df[price_col] <= price_range[1])]
            st.info(f"Found **{len(filtered)}** computers in this price range")

        # Text input questions
        st.markdown("**3. Search for specific model:**")
        search_term = st.text_input("Enter model name or keyword:")
        if search_term:
            model_col = next((col for col in df.columns if 'model' in col.lower() or 'name' in col.lower()), None)
            if model_col:
                results = df[df[model_col].astype(str).str.contains(search_term, case=False, na=False)]
                st.write(f"Found {len(results)} matches")
                if len(results) > 0:
                    st.dataframe(results.head(10))

        # Number input question
        st.markdown("**4. Find computers by year:**")
        year_col = next((col for col in df.columns if 'year' in col.lower()), None)
        if year_col:
            min_year, max_year = int(df[year_col].min()), int(df[year_col].max())
            target_year = st.number_input("Enter year:",
                                         min_value=min_year,
                                         max_value=max_year,
                                         value=max_year)
            year_data = df[df[year_col] == target_year]
            st.info(f"**{len(year_data)}** computers released in {target_year}")

# ============================================================================
# PAGE 5: Manufacturer Map
# ============================================================================
elif page == "🗺️ Manufacturer Map":
    st.title("Manufacturer Global Presence")

    if df is None:
        st.error("Please load the dataset first")
    else:
        st.markdown("### Headquarters of Computer Manufacturers")

        # Extract manufacturers
        brand_col = None
        for col in df.columns:
            if 'brand' in col.lower() or 'manufacturer' in col.lower():
                brand_col = col
                break

        if brand_col:
            manufacturers = df[brand_col].unique()
            st.write(f"Found **{len(manufacturers)}** unique manufacturers in the dataset")

            # Display code for finding manufacturers
            with st.expander("Show Code for Manufacturer Extraction"):
                st.code(f"""
# Find brand/manufacturer column
brand_col = '{brand_col}'

# Extract unique manufacturers
manufacturers = df[brand_col].unique()
print(f"Found {{len(manufacturers)}} unique manufacturers")
print(manufacturers)
                """, language="python")

            # Manufacturer headquarters (manually curated for common brands)
            headquarters = {
                'Dell': {'city': 'Round Rock', 'country': 'USA', 'lat': 30.5083, 'lon': -97.6789},
                'HP': {'city': 'Palo Alto', 'country': 'USA', 'lat': 37.4419, 'lon': -122.1430},
                'Lenovo': {'city': 'Beijing', 'country': 'China', 'lat': 39.9042, 'lon': 116.4074},
                'Apple': {'city': 'Cupertino', 'country': 'USA', 'lat': 37.3318, 'lon': -122.0312},
                'Asus': {'city': 'Taipei', 'country': 'Taiwan', 'lat': 25.0330, 'lon': 121.5654},
                'Acer': {'city': 'New Taipei', 'country': 'Taiwan', 'lat': 25.0120, 'lon': 121.4655},
                'MSI': {'city': 'New Taipei', 'country': 'Taiwan', 'lat': 25.0120, 'lon': 121.4655},
                'Samsung': {'city': 'Seoul', 'country': 'South Korea', 'lat': 37.5665, 'lon': 126.9780},
                'Toshiba': {'city': 'Tokyo', 'country': 'Japan', 'lat': 35.6762, 'lon': 139.6503},
                'Sony': {'city': 'Tokyo', 'country': 'Japan', 'lat': 35.6762, 'lon': 139.6503},
                'Microsoft': {'city': 'Redmond', 'country': 'USA', 'lat': 47.6740, 'lon': -122.1215},
                'Huawei': {'city': 'Shenzhen', 'country': 'China', 'lat': 22.5431, 'lon': 114.0579},
                'Xiaomi': {'city': 'Beijing', 'country': 'China', 'lat': 39.9042, 'lon': 116.4074},
            }

            # Match manufacturers with headquarters
            map_data = []
            for mfr in manufacturers:
                mfr_clean = str(mfr).strip()
                for key, value in headquarters.items():
                    if key.lower() in mfr_clean.lower() or mfr_clean.lower() in key.lower():
                        count = len(df[df[brand_col] == mfr])
                        map_data.append({
                            'manufacturer': mfr,
                            'city': value['city'],
                            'country': value['country'],
                            'lat': value['lat'],
                            'lon': value['lon'],
                            'count': count
                        })
                        break

            if map_data:
                map_df = pd.DataFrame(map_data)

                # Create map
                fig = px.scatter_geo(map_df,
                                    lat='lat',
                                    lon='lon',
                                    hover_name='manufacturer',
                                    hover_data={'city': True, 'country': True, 'count': True,
                                              'lat': False, 'lon': False},
                                    size='count',
                                    color='country',
                                    title='Global Distribution of Computer Manufacturers',
                                    size_max=30)

                fig.update_layout(height=600)
                st.plotly_chart(fig, use_container_width=True)

                # Display table
                st.subheader("Manufacturer Details")
                display_df = map_df[['manufacturer', 'city', 'country', 'count']].sort_values('count', ascending=False)
                st.dataframe(display_df, use_container_width=True)
            else:
                st.warning("Could not match manufacturers with headquarters data")

# ============================================================================
# PAGE 6: Price Prediction
# ============================================================================
elif page == "🤖 Price Prediction":
    st.title("Price Prediction Model")

    if df is None:
        st.error("Please load the dataset first")
    else:
        st.markdown("### Machine Learning Price Predictor")

        # Check if model exists
        model_path = 'price_model.pkl'

        if not os.path.exists(model_path):
            st.warning("Model not found. Training a new model...")

            # Train a simple model
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.preprocessing import LabelEncoder
            from sklearn.model_selection import train_test_split

            # Prepare data
            df_model = df.copy()

            # Find price column
            price_col = next((col for col in df.columns if 'price' in col.lower()), None)

            if price_col:
                # Select features
                feature_cols = []
                label_encoders = {}

                for col in df.columns:
                    if col != price_col and df[col].dtype == 'object':
                        if df[col].nunique() < 100:
                            le = LabelEncoder()
                            df_model[col + '_encoded'] = le.fit_transform(df[col].astype(str))
                            feature_cols.append(col + '_encoded')
                            label_encoders[col] = le
                    elif col != price_col and df[col].dtype in ['int64', 'float64']:
                        feature_cols.append(col)

                # Train model
                if len(feature_cols) > 0:
                    X = df_model[feature_cols].fillna(0)
                    y = df_model[price_col].fillna(df_model[price_col].mean())

                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
                    model.fit(X_train, y_train)

                    # Save model
                    with open(model_path, 'wb') as f:
                        pickle.dump({'model': model, 'features': feature_cols, 'encoders': label_encoders}, f)

                    score = model.score(X_test, y_test)
                    st.success(f"Model trained successfully! R² Score: {score:.3f}")

        # Load model
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)

            model = model_data['model']
            feature_cols = model_data['features']
            label_encoders = model_data.get('encoders', {})

            st.success("Model loaded successfully!")

            # Create prediction form
            st.subheader("Enter Computer Specifications")

            user_input = {}

            # Create input fields based on dataset columns
            col1, col2 = st.columns(2)

            with col1:
                # Brand selection
                brand_col = next((col for col in df.columns if 'brand' in col.lower()), None)
                if brand_col and brand_col in label_encoders:
                    user_input[brand_col] = st.selectbox(f"Select {brand_col}",
                                                         options=df[brand_col].unique())

                # Year
                year_col = next((col for col in df.columns if 'year' in col.lower()), None)
                if year_col:
                    min_year = int(df[year_col].min())
                    max_year = int(df[year_col].max())
                    user_input[year_col] = st.slider("Year", min_year, max_year, max_year)

            with col2:
                # Other numeric features
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                price_col = next((col for col in df.columns if 'price' in col.lower()), None)

                for col in numeric_cols[:3]:
                    if col != price_col and col != year_col:
                        min_val = float(df[col].min())
                        max_val = float(df[col].max())
                        mean_val = float(df[col].mean())
                        user_input[col] = st.number_input(col, min_value=min_val, max_value=max_val, value=mean_val)

            # Predict button
            if st.button("🔮 Predict Price", type="primary"):
                try:
                    # Prepare input
                    input_data = {}

                    for feature in feature_cols:
                        if feature.endswith('_encoded'):
                            original_col = feature.replace('_encoded', '')
                            if original_col in user_input and original_col in label_encoders:
                                encoded_val = label_encoders[original_col].transform([str(user_input[original_col])])[0]
                                input_data[feature] = encoded_val
                            else:
                                input_data[feature] = 0
                        else:
                            input_data[feature] = user_input.get(feature, 0)

                    input_df = pd.DataFrame([input_data])[feature_cols]

                    # Make prediction
                    prediction = model.predict(input_df)[0]

                    st.balloons()
                    st.success(f"### Predicted Price: ${prediction:.2f}")

                except Exception as e:
                    st.error(f"Prediction error: {str(e)}")
        else:
            st.error("Could not train or load model")

# ============================================================================
# PAGE 7: AI Chat
# ============================================================================
elif page == "💬 AI Chat":
    st.title("AI Assistant Chat")

    st.markdown("""
    ### Interactive AI Dialogue

    Chat with an AI assistant about the computer prices dataset.
    """)

    # Initialize chat history in session state
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    st.subheader("Chat History")
    chat_container = st.container()

    with chat_container:
        for message in st.session_state.messages:
            if message['role'] == 'user':
                st.markdown(f"**You:** {message['content']}")
            else:
                st.markdown(f"**AI:** {message['content']}")

    # Input area
    st.markdown("---")
    user_question = st.text_input("Ask a question about the dataset:", key="user_input")

    col1, col2 = st.columns([1, 4])

    with col1:
        send_button = st.button("Send", type="primary")

    with col2:
        clear_button = st.button("Clear History")

    # Handle clear button
    if clear_button:
        st.session_state.messages = []
        st.rerun()

    # Handle send button
    if send_button and user_question:
        # Add user message
        st.session_state.messages.append({'role': 'user', 'content': user_question})

        # Simple rule-based responses (no external AI API needed)
        response = "I'm a simple AI assistant. "

        question_lower = user_question.lower()

        if df is not None:
            if 'how many' in question_lower or 'count' in question_lower:
                response += f"The dataset contains {len(df)} computer records."

            elif 'price' in question_lower and 'average' in question_lower:
                price_col = next((col for col in df.columns if 'price' in col.lower()), None)
                if price_col:
                    response += f"The average computer price is ${df[price_col].mean():.2f}."

            elif 'brand' in question_lower or 'manufacturer' in question_lower:
                brand_col = next((col for col in df.columns if 'brand' in col.lower() or 'manufacturer' in col.lower()), None)
                if brand_col:
                    top_brands = df[brand_col].value_counts().head(5)
                    response += f"Top brands: {', '.join(top_brands.index.tolist())}. "
                    response += f"Total brands: {df[brand_col].nunique()}"

            elif 'expensive' in question_lower or 'most expensive' in question_lower:
                price_col = next((col for col in df.columns if 'price' in col.lower()), None)
                if price_col:
                    max_price = df[price_col].max()
                    response += f"The most expensive computer costs ${max_price:.2f}."

            elif 'cheap' in question_lower or 'least expensive' in question_lower:
                price_col = next((col for col in df.columns if 'price' in col.lower()), None)
                if price_col:
                    min_price = df[price_col].min()
                    response += f"The cheapest computer costs ${min_price:.2f}."

            elif 'year' in question_lower or 'recent' in question_lower:
                year_col = next((col for col in df.columns if 'year' in col.lower()), None)
                if year_col:
                    recent_year = df[year_col].max()
                    oldest_year = df[year_col].min()
                    response += f"The dataset covers years from {oldest_year} to {recent_year}."

            else:
                response += "I can help you with questions about the dataset such as: number of records, average prices, brands, most/least expensive computers, and year ranges."
        else:
            response = "Please load the dataset first to ask questions about it."

        # Add AI response
        st.session_state.messages.append({'role': 'assistant', 'content': response})

        # Rerun to show updated chat
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info("Computer Prices Analysis Application\n\nBuilt with Streamlit")
