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

st.title("🏢 AI-Driven Buyer Segmentation & Investment Profiling")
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

st.sidebar.header("🎛️ User Controls & Filters")
k_clusters = st.sidebar.slider("Select Number of Clusters (K)", min_value=2, max_value=6, value=4)

df['Cluster_ID'], km_sil, hier_sil, X_scaled, k_range, inertias, sil_scores = perform_clustering(df, k_clusters)

segment_names = {
    0: "C1: Global Investors",
    1: "C2: First-Time Buyers",
    2: "C3: Corporate Buyers",
    3: "C4: …
