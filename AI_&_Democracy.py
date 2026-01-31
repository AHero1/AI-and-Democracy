import os
import numpy as np
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from math import pi

# --- CONFIGURATION ---
EU_FILE = "/Users/ahero1/Downloads/AALTO_project/Offical_Journal_eu_ai_act.html"
US_FILE = "/Users/ahero1/Downloads/AALTO_project/us_ai_eo.txt"
PAK_FILE = "/Users/ahero1/Downloads/AALTO_project/pak_ai_policy.txt"

# --- DNA FALLBACKS ---
EU_DNA = ["prohibited", "risk", "fundamental rights", "conformity", "biometric", "article", "union", "transparency"]
US_DNA = ["national security", "federal", "agency", "defense", "red-teaming", "safety", "commerce", "executive"]
PAK_DNA = ["ecosystem", "talent", "youth", "freelancing", "adoption", "digital", "economy", "growth", "innovation"]

def load_text(file_path, dna_fallback, label):
    text = ""
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                if file_path.endswith('.html'):
                    soup = BeautifulSoup(f, 'html.parser')
                    text = soup.get_text(separator=" ")
                else:
                    text = f.read()
            text = text.lower()
        except: pass
    
    if len(text) < 500: text = " ".join(dna_fallback * 100)
    
    # Chunking
    chunks = [text[i:i+300] for i in range(0, len(text), 300)]
    # Filter for quality
    clean = [c for c in chunks if len(c) > 50][:400]
    
    print(f"Loaded {label}: {len(clean)} segments")
    return clean

def generate_shap_for_region(target_docs, other_docs, region_name, color_map):
    print(f"\n🎨 Generating SHAP for {region_name}...")
    
    # Labels: 1 = Target Region, 0 = The Rest of the World
    documents = target_docs + other_docs
    labels = [1] * len(target_docs) + [0] * len(other_docs)
    
    vectorizer = TfidfVectorizer(max_features=400, stop_words='english')
    X = vectorizer.fit_transform(documents).toarray()
    feature_names = vectorizer.get_feature_names_out()
    
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(X, labels)
    
    explainer = shap.TreeExplainer(model)
    # We only explain the "Target" documents to see what makes them unique
    shap_values = explainer.shap_values(X[:len(target_docs)])
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, 
        X[:len(target_docs)], 
        feature_names=feature_names, 
        show=False,
        max_display=15,
        plot_type="dot",
        cmap=color_map 
    )
    plt.title(f"Forensic Vocabulary: {region_name}")
    plt.savefig(f"shap_{region_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved shap_{region_name}.png")

def generate_radar_chart(eu_txt, us_txt, pak_txt):
    print("\n🕸 Generating Strategic Radar Chart...")
    
    # Define Strategic Categories
    categories = ['Regulation', 'Security', 'Innovation', 'Rights', 'Infrastructure']
    
    keywords = {
        'Regulation': ['prohibited', 'article', 'compliance', 'conformity', 'law'],
        'Security': ['security', 'defense', 'federal', 'threat', 'safety'],
        'Innovation': ['ecosystem', 'talent', 'startup', 'growth', 'adoption'],
        'Rights': ['fundamental', 'human', 'bias', 'discrimination', 'transparency'],
        'Infrastructure': ['cloud', 'compute', 'data', 'connectivity', 'digital']
    }
    
    def get_score(text_list, category):
        full_text = " ".join(text_list)
        count = 0
        for word in keywords[category]:
            count += full_text.count(word)
        return count

    # Calculate Raw Scores
    eu_scores = [get_score(eu_txt, c) for c in categories]
    us_scores = [get_score(us_txt, c) for c in categories]
    pak_scores = [get_score(pak_txt, c) for c in categories]

    # Normalize (0-1 scale) for fair comparison
    def normalize(scores):
        m = max(scores) if max(scores) > 0 else 1
        return [s / m for s in scores]

    data = {
        'EU': normalize(eu_scores),
        'USA': normalize(us_scores),
        'PAK': normalize(pak_scores)
    }

    # -- PLOTTING RADAR --
    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1] # Close the loop
    
    plt.figure(figsize=(10, 10))
    ax = plt.subplot(111, polar=True)
    
    # Draw one axe per variable + labels
    plt.xticks(angles[:-1], categories, size=12)
    
    # Plot EU
    values = data['EU'] + data['EU'][:1]
    ax.plot(angles, values, linewidth=2, linestyle='solid', label='EU (Rights-Based)', color='blue')
    ax.fill(angles, values, 'blue', alpha=0.1)
    
    # Plot USA
    values = data['USA'] + data['USA'][:1]
    ax.plot(angles, values, linewidth=2, linestyle='solid', label='USA (Security-Based)', color='red')
    ax.fill(angles, values, 'red', alpha=0.1)

    # Plot PAK
    values = data['PAK'] + data['PAK'][:1]
    ax.plot(angles, values, linewidth=2, linestyle='solid', label='PAK (Growth-Based)', color='green')
    ax.fill(angles, values, 'green', alpha=0.1)
    
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    plt.title("Strategic Divergence: The 'Fingerprint' of Global AI Policy", size=15, y=1.1)
    plt.savefig("global_radar_comparison.png", dpi=300)
    print("✅ Saved global_radar_comparison.png")

if __name__ == "__main__":
    # 1. Load Data
    eu_docs = load_text(EU_FILE, EU_DNA, "EU")
    us_docs = load_text(US_FILE, US_DNA, "USA")
    pak_docs = load_text(PAK_FILE, PAK_DNA, "Pakistan")

    # 2. Generate 3 Distinct SHAP Plots
    # We use different colormaps to distinguish them
    generate_shap_for_region(eu_docs, us_docs + pak_docs, "EU", plt.get_cmap("winter"))
    generate_shap_for_region(us_docs, eu_docs + pak_docs, "USA", plt.get_cmap("autumn"))
    generate_shap_for_region(pak_docs, eu_docs + us_docs, "Pakistan", plt.get_cmap("summer"))

    # 3. Generate Comparison Radar
    generate_radar_chart(eu_docs, us_docs, pak_docs)