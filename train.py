"""Importing The Python tools For My 'train' Script"""
import json 
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import joblib 
from urllib.request import urlretrieve 
from sklearn.preprocessing import StandardScaler 
from sklearn.pipeline import Pipeline 
from sklearn.cluster import KMeans, AgglomerativeClustering 
from sklearn.metrics import silhouette_score 
from sklearn.decomposition import PCA 
from pathlib import Path 

"""My Project Folders & File Paths"""
BASE = Path(__file__).resolve().parent 
DATA = BASE / "data" 
ART = BASE / "artifacts" 
ART.mkdir(parents=True, exist_ok=True) 
DATA.mkdir(parents=True, exist_ok=True) 

"""My Dataset location and Selected My Data Features"""
URL="https://raw.githubusercontent.com/gakudo-ai/open-datasets/refs/heads/main/Mall_Customers.csv" 
FEATURES=["Age","Annual Income (k$)","Spending Score (1-100)"] 

"""Defining My 'load_data' Function"""
def load_data(): 
    path=DATA/"Mall_Customers.csv" 
    
    if not path.exists(): 
        try: urlretrieve(URL,path) 
        except Exception as exc: raise RuntimeError("Download Mall_Customers.csv from the Kaggle reference and put it in data/Mall_Customers.csv") from exc 
    
    df=pd.read_csv(path) 
    
    if "Genre" in df and "Gender" not in df: df=df.rename(columns={"Genre":"Gender"}) 
    
    for c in FEATURES: df[c]=pd.to_numeric(df[c],errors="coerce") 
    
    df=df.dropna(subset=FEATURES).drop_duplicates() 
    
    return df 

"""Defining My 'segment_name' Function"""
def segment_name(row): 
    age,income,spend=row 
    
    a="younger" if age<35 else "mature" 
    i="higher income" if income>=60 else "lower income" 
    s="higher spending" if spend>=50 else "lower spending" 
    
    return f"{a}, {i}, {s}" 

"""Defining My 'main' Function"""
def main(): 
    df=load_data();print("Shape:",df.shape,"\nMissing:\n",df.isna().sum().to_string()) 
    
    fig,ax=plt.subplots(figsize=(6,4));ax.scatter(df["Annual Income (k$)"],df["Spending Score (1-100)"],alpha=.8);ax.set(xlabel="Annual income (k$)",ylabel="Spending score",title="Mall customers before clustering");fig.tight_layout();fig.savefig(ART/"eda_income_spend.png",dpi=140);plt.close(fig) 
    
    x=df[FEATURES];scale=StandardScaler();z=scale.fit_transform(x) 
    
    inertia={};silhouettes={} 
    for k in range(2,11): 
        algo=KMeans(n_clusters=k,random_state=42,n_init=20).fit(z) 
        inertia[k]=float(algo.inertia_);silhouettes[k]=float(silhouette_score(z,algo.labels_)) 
    
    fig,ax=plt.subplots(figsize=(6,4));ax.plot(list(inertia),list(inertia.values()),"o-");ax.set(xlabel="Number of clusters (k)",ylabel="Inertia",title="Elbow method — choose k using the bend and silhouettes");fig.tight_layout();fig.savefig(ART/"elbow.png",dpi=140);plt.close(fig) 
    
    # Transparent automatic decision: select strongest silhouette among k=2..10; inspect elbow chart manually.
    
    best_k=max(silhouettes,key=silhouettes.get) 
    
    kmeans=KMeans(n_clusters=best_k,random_state=42,n_init=20).fit(z) 
    
    hierarchical=AgglomerativeClustering(n_clusters=best_k).fit_predict(z) 
    
    comparison={"kmeans_silhouette":float(silhouette_score(z,kmeans.labels_)),"agglomerative_silhouette":float(silhouette_score(z,hierarchical))} 
    
    pca=PCA(n_components=2,random_state=42);coords=pca.fit_transform(z) 
    
    fig,ax=plt.subplots(figsize=(7,5));plot=ax.scatter(coords[:,0],coords[:,1],c=kmeans.labels_,cmap="tab10",s=30);ax.set(xlabel="Principal component 1",ylabel="Principal component 2",title="K-Means clusters projected with PCA");fig.colorbar(plot,ax=ax,label="Cluster ID");fig.tight_layout();fig.savefig(ART/"pca_segments.png",dpi=140);plt.close(fig) 
    
    label_map={};summaries={} 
    for k in range(best_k): 
        center=df.loc[kmeans.labels_==k,FEATURES].mean();label_map[str(k)]=segment_name(center.values) 
        summaries[str(k)]={"name":label_map[str(k)],"count":int(sum(kmeans.labels_==k)),"mean_age":float(center["Age"]),"mean_income_kusd":float(center["Annual Income (k$)"]),"mean_spending_score":float(center["Spending Score (1-100)"])} 
        # "name": The descriptive segment name for the cluster, retrieved from the label_map dictionary using the string representation of the cluster label (str(k)).
        # "count": The number of customers in the cluster, calculated by summing the boolean array (kmeans.labels_ == k), which indicates which customers belong to the current cluster. The sum() function counts the number of True values, and the result is converted to an integer.
        # "mean_age": The mean age of the customers in the cluster, obtained from the center variable and converted to a float.
        # "mean_income_kusd": The mean annual income (in thousands of dollars) of the customers in the cluster, obtained from the center variable and converted to a float.
        # "mean_spending_score": The mean spending score (on a scale of 1 to 100) of the customers in the cluster, obtained from the center variable and converted to a float.
        # The summary dictionary for the current cluster is stored in the summaries dictionary, with the string representation of the cluster label (str(k)) as the key. This allows for easy access to the summary statistics for each cluster, facilitating reporting and analysis of the customer segmentation results.
    
    joblib.dump({"scaler":scale,"kmeans":kmeans,"features":FEATURES,"segments":label_map},ART/"model.joblib") 
    
    report={"dataset_rows":len(df),"features":FEATURES,"selected_k":int(best_k),"elbow_inertia":inertia,"silhouette_by_k":silhouettes,"model_comparison":comparison,"pca_explained_variance_ratio":pca.explained_variance_ratio_.tolist(),"segments":summaries,"limitations":"Cluster labels describe sample averages; there is no ground truth or causal interpretation. Elbow chart should be examined before final k choice."} 
    
    (ART/"metrics.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2)) 

"""Condition For The Main Entry Point Of My Script"""
if __name__=="__main__":
    main() 
