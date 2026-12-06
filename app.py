import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

st.set_page_config(page_title="Parcl Real Estate Market Intelligence", layout="wide")

st.title("AI-Driven Buyer Segmentation & Investment Profiling")
st.markdown("*Domain:* Financial Analytics & Real Estate Market Intelligence | *Client:* Parcl Co. Limited")

@st.cache_data
def load_and_clean_data():
    listings = pd.read_csv("listings.csv")
    clients = pd.read_csv("clients.csv")

    listings['sale_price'] = listings['sale_price'].replace(r'[\$,]', '', regex=True).astype(float)
    listings['floor_area_sqft'] = pd.to_numeric(listings['floor_area_sqft'], errors='coerce')
    
    sold_listings = listings[listings['listing_status'] == 'Sold']
    client_tx = sold_listings.groupby('client_ref').agg(
        total_spent=('sale_price', 'sum'),
        units_purchased=('listing_id', 'count'),
        avg_sqft=('floor_area_sqft', 'mean')
    ).reset_index()

    clients.drop_duplicates(subset=['client_id'], inplace=True)
    clients['date_of_birth'] = pd.to_datetime(clients['date_of_birth'], format='mixed', errors='coerce')
    clients['age'] = 2026 - clients['date_of_birth'].dt.year
    clients['age'] = clients['age'].fillna(clients['age'].median())
    clients['satisfaction_score'] = clients['satisfaction_score'].fillna(clients['satisfaction_score'].median())

    for col in ['client_type', 'gender', 'country', 'region', 'acquisition_purpose', 'loan_applied', 'referral_channel']:
        clients[col] = clients[col].astype(str).str.strip().str.title()

    df = pd.merge(clients, client_tx, left_on='client_id', right_on='client_ref', how='left')
    df['total_spent'] = df['total_spent'].fillna(0)
    df['units_purchased'] = df['units_purchased'].fillna(0)
    df['avg_sqft'] = df['avg_sqft'].fillna(0)

    return df

df = load_and_clean_data()

@st.cache_resource
def perform_clustering(data, n_clusters=4):
    num_features = ['age', 'satisfaction_score', 'total_spent', 'units_purchased']
    cat_features = ['client_type', 'acquisition_purpose', 'loan_applied', 'referral_channel', 'country', 'region']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), cat_features)
        ]
    )

    X_processed = preprocessor.fit_transform(data)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_processed)
    sil_score = silhouette_score(X_processed, clusters)

    hier = AgglomerativeClustering(n_clusters=n_clusters)
    hier_clusters = hier.fit_predict(X_processed)
    hier_sil = silhouette_score(X_processed, hier_clusters)

    inertias, sil_scores = [], []
    K_range = list(range(2, 8))
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbls = km.fit_predict(X_processed)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_processed, lbls))

    return clusters, sil_score, hier_sil, X_processed, K_range, inertias, sil_scores

st.sidebar.header("User Controls & Filters")
k_clusters = st.sidebar.slider("Select Number of Clusters (K)", min_value=2, max_value=6, value=4)

df['Cluster_ID'], km_sil, hier_sil, X_scaled, k_range, inertias, sil_scores = perform_clustering(df, k_clusters)

segment_names = {
    0: "C1: Global Investors",
    1: "C2: First-Time Buyers",
    2: "C3: Corporate Buyers",
    3: "C4: Luxury Investors",
    4: "C5: Emerging Segment",
    5: "C6: Niche Buyers"
}
df['Buyer_Segment'] = df['Cluster_ID'].map(segment_names)

selected_country = st.sidebar.multiselect("Country", options=sorted(df['country'].unique()), default=sorted(df['country'].unique()))
selected_region = st.sidebar.multiselect("Region", options=sorted(df['region'].unique()), default=sorted(df['region'].unique()))
selected_purpose = st.sidebar.multiselect("Acquisition Purpose", options=sorted(df['acquisition_purpose'].unique()), default=sorted(df['acquisition_purpose'].unique()))
selected_type = st.sidebar.multiselect("Client Type", options=sorted(df['client_type'].unique()), default=sorted(df['client_type'].unique()))

filtered_df = df[
    (df['country'].isin(selected_country)) &
    (df['region'].isin(selected_region)) &
    (df['acquisition_purpose'].isin(selected_purpose)) &
    (df['client_type'].isin(selected_type))
]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Filtered Buyers", f"{len(filtered_df):,}")
col2.metric("Total Investment Volume", f"${filtered_df['total_spent'].sum():,.2f}")
col3.metric("K-Means Silhouette Score", f"{km_sil:.3f}")
col4.metric("Hierarchical Silhouette Score", f"{hier_sil:.3f}")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Buyer Segmentation Overview",
    "2. Investor Behavior Dashboard",
    "3. Geographic Buyer Analysis",
    "4. Segment Insights Panel",
    "5. Model Validation"
])

with tab1:
    st.subheader("Cluster Distribution & Client Breakdown")
    c1, c2 = st.columns(2)
    with c1:
        seg_counts = filtered_df['Buyer_Segment'].value_counts().reset_index()
        seg_counts.columns = ['Buyer_Segment', 'Count']
        st.plotly_chart(px.pie(seg_counts, names='Buyer_Segment', values='Count', hole=0.4, title="Buyer Segment Share"), use_container_width=True)
    with c2:
        st.plotly_chart(px.bar(filtered_df.groupby(['Buyer_Segment', 'client_type']).size().reset_index(name='Count'), x='Buyer_Segment', y='Count', color='client_type', barmode='group', title="Individual vs Company Buyers per Segment"), use_container_width=True)

with tab2:
    st.subheader("Investment Patterns & Loan Dependency")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.histogram(filtered_df, x='Buyer_Segment', color='acquisition_purpose', barmode='group', title="Acquisition Purpose by Cluster"), use_container_width=True)
    with c2:
        st.plotly_chart(px.histogram(filtered_df, x='Buyer_Segment', color='loan_applied', barmode='group', title="Loan Behavior by Cluster"), use_container_width=True)
    st.plotly_chart(px.scatter(filtered_df, x='age', y='total_spent', color='Buyer_Segment', size='units_purchased', hover_data=['client_id', 'country'], title="Age vs Total Investment Spent"), use_container_width=True)

with tab3:
    st.subheader("Geographic Distribution of Buyer Segments")
    st.plotly_chart(px.choropleth(filtered_df.groupby('country').size().reset_index(name='Total_Buyers'), locations='country', locationmode='country names', color='Total_Buyers', color_continuous_scale='Blues', title="Global Buyer Density by Country"), use_container_width=True)
    st.plotly_chart(px.bar(filtered_df.groupby(['region', 'Buyer_Segment']).size().reset_index(name='Count'), x='region', y='Count', color='Buyer_Segment', title="Buyer Segments by Geographic Region"), use_container_width=True)

with tab4:
    st.subheader("Descriptive Statistics per Buyer Segment")
    summary_stats = filtered_df.groupby('Buyer_Segment').agg(
        Client_Count=('client_id', 'count'),
        Avg_Age=('age', 'mean'),
        Avg_Satisfaction=('satisfaction_score', 'mean'),
        Avg_Spent_USD=('total_spent', 'mean'),
        Total_Revenue_USD=('total_spent', 'sum'),
        Avg_Units=('units_purchased', 'mean'),
        Loan_Rate_Pct=('loan_applied', lambda x: (x == 'Yes').mean() * 100),
        Investment_Pct=('acquisition_purpose', lambda x: (x == 'Investment').mean() * 100)
    ).round(2).reset_index()
    st.dataframe(summary_stats, use_container_width=True)
    st.dataframe(filtered_df.head(50), use_container_width=True)

with tab5:
    st.subheader("Optimal Cluster Selection & Hierarchical Validation")
    c1, c2 = st.columns(2)
    with c1:
        fig_e = go.Figure(go.Scatter(x=k_range, y=inertias, mode='lines+markers'))
        fig_e.update_layout(title="Elbow Method (Optimal K)", xaxis_title="K", yaxis_title="Inertia")
        st.plotly_chart(fig_e, use_container_width=True)
    with c2:
        fig_s = go.Figure(go.Scatter(x=k_range, y=sil_scores, mode='lines+markers', line=dict(color='green')))
        fig_s.update_layout(title="Silhouette Score Analysis", xaxis_title="K", yaxis_title="Silhouette Score")
        st.plotly_chart(fig_s, use_container_width=True)

    fig_d, ax = plt.subplots(figsize=(10, 4))
    dendrogram(linkage(X_scaled[:100], method='ward'), ax=ax, truncate_mode='lastp', p=12)
    ax.set_title("Hierarchical Clustering Dendrogram")
    st.pyplot(fig_d)
