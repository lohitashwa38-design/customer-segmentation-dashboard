import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

st.title("Customer Segmentation & Behavioral Analytics")
st.markdown("Segment customers using **K-Means Clustering** and explore demographic and spending patterns.")

@st.cache_data
def generate_sample_data(n=250, seed=42):
    rng = np.random.default_rng(seed)
    profiles = [
        (25, 4, 25, 6, 78, 8, 55),
        (52, 8, 28, 7, 22, 7, 45),
        (36, 6, 56, 8, 50, 7, 65),
        (33, 5, 86, 9, 82, 8, 45),
        (44, 7, 88, 10, 18, 6, 40),
    ]
    rows = []
    cid = 1
    for age_m, age_s, inc_m, inc_s, spd_m, spd_s, count in profiles:
        ages = np.clip(rng.normal(age_m, age_s, count).astype(int), 18, 70)
        incomes = np.clip(rng.normal(inc_m, inc_s, count).round(1), 15, 140)
        scores = np.clip(rng.normal(spd_m, spd_s, count).astype(int), 1, 100)
        genders = rng.choice(["Female", "Male"], size=count)
        for g, a, inc, sc in zip(genders, ages, incomes, scores):
            rows.append([cid, g, a, inc, sc])
            cid += 1
    return pd.DataFrame(rows, columns=["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"])

st.sidebar.header("Configuration")
uploaded_file = st.sidebar.file_uploader("Upload Customer CSV (Optional)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = generate_sample_data()

numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if "id" not in c.lower()]
selected_features = st.sidebar.multiselect("Select Clustering Features", numeric_cols, default=numeric_cols[:3])
k_clusters = st.sidebar.slider("Number of Clusters (k)", min_value=2, max_value=10, value=5)

if len(selected_features) < 2:
    st.warning("Select at least two numeric features in the sidebar to run clustering.")
    st.stop()

clean_df = df.dropna(subset=selected_features).copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(clean_df[selected_features])

inertias = []
silhouettes = []
k_range = range(2, 11)
for k in k_range:
    km = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    lbls = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, lbls))

model = KMeans(n_clusters=k_clusters, init="k-means++", random_state=42, n_init=10)
clean_df["Cluster"] = model.fit_predict(X_scaled).astype(str)
sil_score = silhouette_score(X_scaled, clean_df["Cluster"].astype(int))

pca = PCA(n_components=2)
coords = pca.fit_transform(X_scaled)
clean_df["PCA1"] = coords[:, 0]
clean_df["PCA2"] = coords[:, 1]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Customers", len(clean_df))
c2.metric("Active Clusters", k_clusters)
c3.metric("Silhouette Score", f"{sil_score:.3f}")
c4.metric("Features Used", len(selected_features))

st.divider()

col_left, col_right = st.columns([3, 2])
with col_left:
    st.subheader("Cluster Visualization (PCA Projection)")
    fig_pca = px.scatter(
        clean_df,
        x="PCA1",
        y="PCA2",
        color="Cluster",
        hover_data=selected_features,
        template="plotly_dark",
    )
    st.plotly_chart(fig_pca, use_container_width=True)

with col_right:
    st.subheader("Cluster Size Distribution")
    counts = clean_df["Cluster"].value_counts().reset_index()
    counts.columns = ["Cluster", "Customers"]
    fig_bar = px.bar(counts, x="Cluster", y="Customers", color="Cluster", template="plotly_dark")
    st.plotly_chart(fig_bar, use_container_width=True)

st.subheader("Segment Profiles (Feature Averages)")
summary = clean_df.groupby("Cluster")[selected_features].mean().round(2)
summary["Count"] = clean_df["Cluster"].value_counts()
st.dataframe(summary, use_container_width=True)

col_e1, col_e2 = st.columns(2)
with col_e1:
    st.subheader("Elbow Method (Inertia)")
    fig_elbow = px.line(x=list(k_range), y=inertias, markers=True, labels={"x": "k", "y": "Inertia"}, template="plotly_dark")
    st.plotly_chart(fig_elbow, use_container_width=True)

with col_e2:
    st.subheader("Silhouette Score by k")
    fig_sil = px.line(x=list(k_range), y=silhouettes, markers=True, labels={"x": "k", "y": "Silhouette Score"}, template="plotly_dark")
    st.plotly_chart(fig_sil, use_container_width=True)

st.divider()
st.subheader("Predict Segment for a New Customer")
input_cols = st.columns(len(selected_features))
user_vals = []
for idx, feat in enumerate(selected_features):
    default_val = float(clean_df[feat].median())
    val = input_cols[idx].number_input(feat, value=default_val)
    user_vals.append(val)

if st.button("Assign Customer Segment"):
    scaled_input = scaler.transform([user_vals])
    pred_cluster = model.predict(scaled_input)[0]
    st.success(f"Assigned Segment: **Cluster {pred_cluster}**")
