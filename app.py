import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Country Clustering Dashboard",
    page_icon="🌍",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.stApp{
background:linear-gradient(135deg,#0f2027,#203a43,#2c5364);
color:white;
}

h1,h2,h3{
color:#ffffff;
text-align:center;
}

[data-testid="stMetricValue"]{
color:#00ff99;
}

div.stButton>button{
background:#00b894;
color:white;
border-radius:10px;
font-size:18px;
height:50px;
width:100%;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
df = pd.read_csv("Country-data.csv")
model = joblib.load("AgglomerativeClustering_model.pkl")

# ---------------- PREDICT CLUSTERS ----------------
features = df.drop("country", axis=1)

try:
    df["Cluster"] = model.labels_
except:
    st.warning("Model already trained labels not found.")

# ---------------- TITLE ----------------
st.title("🌍 Country Clustering Dashboard")

st.write("Analyze countries using Agglomerative Clustering")

# ---------------- METRICS ----------------
col1,col2,col3=st.columns(3)

col1.metric("Countries",len(df))

col2.metric("Features",len(df.columns)-2)

col3.metric("Clusters",df["Cluster"].nunique())

st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.title("Dashboard")

option=st.sidebar.radio(
"Select",
[
"Dataset",
"Cluster Analysis",
"Country Search"
]
)

# ---------------- DATASET ----------------
if option=="Dataset":

    st.subheader("Dataset Preview")

    st.dataframe(df,use_container_width=True)

# ---------------- CLUSTER ----------------
elif option=="Cluster Analysis":

    st.subheader("Countries per Cluster")

    fig=px.histogram(
        df,
        x="Cluster",
        color="Cluster",
        text_auto=True
    )

    st.plotly_chart(fig,use_container_width=True)

    st.subheader("Cluster Distribution")

    fig2=px.pie(
        df,
        names="Cluster",
        hole=0.5
    )

    st.plotly_chart(fig2,use_container_width=True)

# ---------------- COUNTRY SEARCH ----------------
elif option=="Country Search":

    country=st.selectbox(
        "Select Country",
        sorted(df["country"])
    )

    result=df[df["country"]==country]

    st.dataframe(result,use_container_width=True)

    st.success(f"Cluster : {result['Cluster'].values[0]}")

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
"<center>Developed using ❤️ Streamlit | Agglomerative Clustering</center>",
unsafe_allow_html=True
)