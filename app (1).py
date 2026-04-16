"""
Application Web — Analyse des Circonstances de Sinistres d'Assurance
========================================================================
Fonctionnalités :
  - Classification automatique (règles métier)
  - K optimal par CONSENSUS : Coude + Silhouette + Davies-Bouldin + GAP Statistic
  - Recherche de similarité cosinus (TF-IDF)
  - Enregistrement de nouveaux sinistres
  - Visualisations interactives Plotly (thème blanc / light)
  - API REST Flask complète
"""

import os
import re
import json
import uuid
import datetime
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Configuration ────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, 'data', 'Dataset_analyse_circonstances.xlsx')
K_MIN, K_MAX = 2, 10
N_REFS_GAP   = 5        # Nb de tirages aléatoires pour la GAP
SAMPLE_GAP   = 600      # Taille de l'échantillon aléatoire pour la GAP

app = Flask(__name__)

# ─── Palette couleurs (light) ─────────────────────────────────────────────────
COLORS = {
    'Bris de glace': '#1a5fb4',
    'Collision':     '#276749',
    'Vol':           '#9d174d',
    'Stationnement': '#92400e',
    'Incendie':      '#991b1b',
    'Projectile':    '#134e4a',
    'Autre':         '#374151',
}
COLORS_LIGHT = {
    'Bris de glace': '#dbeafe',
    'Collision':     '#dcfce7',
    'Vol':           '#fce7f3',
    'Stationnement': '#fef3c7',
    'Incendie':      '#fee2e2',
    'Projectile':    '#ccfbf1',
    'Autre':         '#f1f5f9',
}
PALETTE = list(COLORS.values())

# ─── Stop words & Règles ──────────────────────────────────────────────────────
STOP_WORDS_FR = {
    'le','la','les','un','une','des','de','du','et','en','au','aux','je','j',
    'il','elle','nous','vous','ils','elles','mon','ma','mes','son','sa','ses',
    'notre','votre','leur','leurs','ce','cet','cette','ces','que','qui','quand',
    'sur','sous','dans','par','pour','avec','sans','se','si','ne','pas','plus',
    'très','bien','mais','ou','est','sont','a','ont','été','à','ça','là','y',
    'me','te','lui','l','d','m','t','n','s','qu','alors','ainsi','dont','où',
    'lorsque','lorsqu','quant','afin','car','donc','or','ni','lors','meme',
    'même','voir','faire','avoir','être','aller','venir','moi','toi','soi',
}

RULES = [
    ('Bris de glace', ['pare-brise','pare brise','parebrise','fissure','vitre',
                       'glace','bris','cassé','casse','fissuré','brisé','craquelé']),
    ('Collision',     ['percuté','percute','collision','choc','heurté','heurte',
                       'tamponné','accrochage','adversaire','tiers','percution']),
    ('Vol',           ['vol','volé','volés','soustrait','effraction','serrure forcée',
                       'portière forcée','dérobé','cambriolage','disparus','pièces volées']),
    ('Stationnement', ['stationné','garé','gare','stationnement','parking',
                       'portail','garage','manœuvre','manoeuvre','marche arrière']),
    ('Incendie',      ['incendie','feu','brûlé','brulé','flamme','carbonisé']),
    ('Projectile',    ['projectile','caillou','pierre','objet','débris',
                       'nid de poule','nid-de-poule','impact','cailloux']),
]

# ─── NLP helpers ──────────────────────────────────────────────────────────────
def preprocess(text):
    if not isinstance(text, str) or not text.strip():
        return ''
    text = re.sub(r'_x000D_', ' ', text)
    text = text.lower()
    text = re.sub(r'[^a-zàâäéèêëîïôöùûüçœæ\s]', ' ', text)
    tokens = [w for w in text.split() if w not in STOP_WORDS_FR and len(w) > 2]
    return ' '.join(tokens)

def classify_rule(text):
    txt = str(text).lower()
    for cat, keywords in RULES:
        if any(kw in txt for kw in keywords):
            return cat
    return 'Autre'

# ─── Modèle global ────────────────────────────────────────────────────────────
class SinistreModel:

    def __init__(self):
        self.df             = None
        self.vectorizer     = None
        self.X              = None
        self.X_norm         = None
        self.X_dense        = None
        self.kmeans         = None
        self.k_optimal      = None
        self.pca            = None
        self.X_2d           = None
        self.cluster_labels = {}
        # Métriques pour les 4 méthodes
        self.k_range        = list(range(K_MIN, K_MAX + 1))
        self.inertias       = []
        self.silhouettes    = []
        self.db_scores      = []
        self.gap_vals       = []
        self.gap_stds       = []
        self.k_votes        = {}   # {'elbow':…,'silhouette':…,'db':…,'gap':…}
        self.load_and_train()

    # ── Chargement & entraînement complet ────────────────────────────────────
    def load_and_train(self):
        print("⏳ Chargement du dataset…")
        self.df = pd.read_excel(DATA_PATH)
        self.df = self.df.dropna(subset=['Circonstances']).reset_index(drop=True)
        self.df['texte_propre']     = self.df['Circonstances'].apply(preprocess)
        self.df['categorie_regles'] = self.df['Circonstances'].apply(classify_rule)
        self.df = self.df[self.df['texte_propre'].str.strip() != ''].reset_index(drop=True)
        print(f"✅ {len(self.df)} déclarations chargées")

        # Vectorisation TF-IDF
        self.vectorizer = TfidfVectorizer(
            max_features=3000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )
        self.X       = self.vectorizer.fit_transform(self.df['texte_propre'])
        self.X_dense = self.X.toarray()
        self.X_norm  = normalize(self.X, norm='l2')

        # Sélection du K optimal (4 méthodes + consensus)
        self._compute_all_metrics()
        self._consensus_k()

        # Entraînement K-Means final
        self.kmeans = KMeans(n_clusters=self.k_optimal, random_state=42,
                             n_init=10, max_iter=300)
        self.df['cluster'] = self.kmeans.fit_predict(self.X)
        self._label_clusters()

        # PCA 2D
        self.pca  = PCA(n_components=2, random_state=42)
        self.X_2d = self.pca.fit_transform(self.X_dense)
        print(f"✅ Modèle prêt — K optimal (consensus) = {self.k_optimal}")

    # ── Calcul des 4 métriques ────────────────────────────────────────────────
    def _compute_all_metrics(self):
        self.inertias, self.silhouettes, self.db_scores = [], [], []
        print("🔍 Calcul des métriques (Elbow + Silhouette + Davies-Bouldin + GAP)…")

        col_min = self.X_dense.min(axis=0)
        col_max = self.X_dense.max(axis=0)

        for k in self.k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=200)
            labels = km.fit_predict(self.X)
            self.inertias.append(float(km.inertia_))

            sil = silhouette_score(self.X, labels, sample_size=1000, random_state=42)
            self.silhouettes.append(float(sil))

            db = davies_bouldin_score(self.X_dense, labels)
            self.db_scores.append(float(db))

            print(f"   K={k:2d} | Inertie={km.inertia_:.0f} | Sil={sil:.4f} | DB={db:.4f}")

        # ── GAP Statistic ─────────────────────────────────────────────────────
        print("   Calcul GAP Statistic…")
        self.gap_vals, self.gap_stds = [], []
        for k in self.k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=3, max_iter=100)
            km.fit(self.X)
            W_k = np.log(km.inertia_)
            ref_logs = []
            for r in range(N_REFS_GAP):
                rng       = np.random.RandomState(r * 17)
                rand_data = rng.uniform(col_min, col_max,
                                         (min(SAMPLE_GAP, self.X_dense.shape[0]),
                                          self.X_dense.shape[1]))
                km_ref = KMeans(n_clusters=k, random_state=r, n_init=2, max_iter=80)
                km_ref.fit(rand_data)
                ref_logs.append(np.log(km_ref.inertia_))
            gap = float(np.mean(ref_logs) - W_k)
            std = float(np.std(ref_logs) * np.sqrt(1 + 1 / N_REFS_GAP))
            self.gap_vals.append(gap)
            self.gap_stds.append(std)
            print(f"   GAP K={k:2d}: {gap:.4f} ± {std:.4f}")

    # ── Consensus K ──────────────────────────────────────────────────────────
    def _consensus_k(self):
        # ① Coude : différence des dérivées secondes (point de courbure)
        diffs  = np.diff(self.inertias)
        diffs2 = np.diff(diffs)
        k_elbow = self.k_range[int(np.argmax(np.abs(diffs2))) + 1]

        # ② Silhouette : max
        k_sil = self.k_range[int(np.argmax(self.silhouettes))]

        # ③ Davies-Bouldin : min
        k_db = self.k_range[int(np.argmin(self.db_scores))]

        # ④ GAP : premier K tel que GAP(k) >= GAP(k+1) - std(k+1)
        k_gap = self.k_range[-1]
        for i in range(len(self.gap_vals) - 1):
            if self.gap_vals[i] >= self.gap_vals[i + 1] - self.gap_stds[i + 1]:
                k_gap = self.k_range[i]
                break

        self.k_votes = {
            'elbow':      k_elbow,
            'silhouette': k_sil,
            'db':         k_db,
            'gap':        k_gap,
        }

        vote_counter   = Counter(self.k_votes.values())
        self.k_optimal = vote_counter.most_common(1)[0][0]
        print(f"✅ Votes → {self.k_votes} → K consensus = {self.k_optimal}")

    # ── Labels des clusters ───────────────────────────────────────────────────
    def _label_clusters(self):
        feature_names = self.vectorizer.get_feature_names_out()
        order = self.kmeans.cluster_centers_.argsort()[:, ::-1]
        MAPPING = {
            'Bris de glace': ['pare brise','fissure','vitre','bris','glace','fissuré'],
            'Collision':     ['percuté','percute','collision','heurté','choc','adversaire'],
            'Vol':           ['vol','volé','effraction','serrure','dérobé','disparu'],
            'Stationnement': ['stationné','garé','parking','portail','garage','manœuvre'],
            'Incendie':      ['incendie','feu','brûlé','flamme','carbonisé'],
            'Projectile':    ['projectile','caillou','pierre','nid','impact'],
        }
        for i in range(self.k_optimal):
            top_kws = [feature_names[j] for j in order[i, :12]]
            scores  = {cat: sum(1 for kw in kws if any(kw in tk for tk in top_kws))
                       for cat, kws in MAPPING.items()}
            best = max(scores, key=scores.get)
            self.cluster_labels[i] = best if scores[best] > 0 else f'Cluster {i}'
        self.df['categorie_kmeans'] = self.df['cluster'].map(self.cluster_labels)

    # ── Re-entraînement ───────────────────────────────────────────────────────
    def retrain(self):
        print("🔄 Re-entraînement complet…")
        self.df['texte_propre']     = self.df['Circonstances'].apply(preprocess)
        self.df['categorie_regles'] = self.df['Circonstances'].apply(classify_rule)
        self.df = self.df[self.df['texte_propre'].str.strip() != ''].reset_index(drop=True)
        self.X       = self.vectorizer.fit_transform(self.df['texte_propre'])
        self.X_dense = self.X.toarray()
        self.X_norm  = normalize(self.X, norm='l2')
        self._compute_all_metrics()
        self._consensus_k()
        self.kmeans = KMeans(n_clusters=self.k_optimal, random_state=42,
                             n_init=10, max_iter=300)
        self.df['cluster'] = self.kmeans.fit_predict(self.X)
        self._label_clusters()
        self.X_2d = self.pca.fit_transform(self.X_dense)
        print("✅ Re-entraînement terminé")

    # ── Recherche de similarité ───────────────────────────────────────────────
    def search_similar(self, text, top_k=6):
        propre = preprocess(text)
        if not propre.strip():
            return []
        vec   = self.vectorizer.transform([propre])
        vnorm = normalize(vec, norm='l2')
        scores = cosine_similarity(vnorm, self.X_norm).flatten()
        top_idx = scores.argsort()[::-1][:top_k * 3]
        results = []
        for idx in top_idx:
            s = float(scores[idx])
            if s >= 0.05:
                results.append({
                    'reference':     str(self.df.iloc[idx]['Reference']),
                    'circonstances': str(self.df.iloc[idx]['Circonstances'])[:200],
                    'categorie':     str(self.df.iloc[idx]['categorie_regles']),
                    'score':         round(s, 4),
                })
            if len(results) >= top_k:
                break
        return results

    # ── Ajout de déclaration ──────────────────────────────────────────────────
    def add_declaration(self, circonstances):
        now = datetime.datetime.now()
        ref = f"DCL{now.strftime('%Y_%m%d%H_%M%S')}_{uuid.uuid4().hex[:4].upper()}"
        cat = classify_rule(circonstances)
        new_row = pd.DataFrame([{'Reference': ref, 'Circonstances': circonstances}])
        self.df = pd.concat([self.df, new_row], ignore_index=True)
        save_df = self.df[['Reference', 'Circonstances']].copy()
        save_df.to_excel(DATA_PATH, index=False)
        return ref, cat

    # ── Export des données pour l'API ─────────────────────────────────────────
    def get_cluster_data(self):
        feature_names = self.vectorizer.get_feature_names_out()
        order = self.kmeans.cluster_centers_.argsort()[:, ::-1]
        kws = [[feature_names[j] for j in order[i, :8]] for i in range(self.k_optimal)]
        sizes = [int((self.df['cluster'] == i).sum()) for i in range(self.k_optimal)]
        names = [self.cluster_labels.get(i, f'Cluster {i}') for i in range(self.k_optimal)]

        SAMPLE = min(800, len(self.df))
        idx_s  = np.random.RandomState(42).choice(len(self.df), SAMPLE, replace=False)
        centers_2d = self.pca.transform(self.kmeans.cluster_centers_)
        v = self.pca.explained_variance_ratio_

        return {
            'cluster_names':  names,
            'cluster_sizes':  sizes,
            'cluster_kws':    kws,
            'pca_points':     [[round(float(self.X_2d[i, 0]), 4), round(float(self.X_2d[i, 1]), 4)] for i in idx_s],
            'pca_labels':     [int(self.df['cluster'].iloc[i]) for i in idx_s],
            'centers_2d':     [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in centers_2d],
            'pca_var':        [round(float(v[0]) * 100, 1), round(float(v[1]) * 100, 1)],
        }


# ─── Démarrage ────────────────────────────────────────────────────────────────
print("=" * 58)
print("  DÉMARRAGE — Analyse des Circonstances d'Assurance")
print("=" * 58)
model = SinistreModel()


# ─── Générateurs de graphiques Plotly (thème light) ──────────────────────────
PLOTLY_LAYOUT = dict(
    plot_bgcolor  = '#ffffff',
    paper_bgcolor = '#ffffff',
    font          = dict(family="-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif",
                         color='#1e293b', size=12),
    margin        = dict(l=20, r=20, t=48, b=36),
)

def make_category_chart():
    counts = model.df['categorie_regles'].value_counts().reset_index()
    counts.columns = ['categorie', 'count']
    colors = [COLORS.get(c, '#374151') for c in counts['categorie']]
    fig = go.Figure(go.Bar(
        x=counts['count'], y=counts['categorie'],
        orientation='h', marker_color=colors,
        marker_line_width=0,
        text=[f"{v}  ({v/len(model.df)*100:.1f}%)" for v in counts['count']],
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>%{x} déclarations<extra></extra>'
    ))
    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text='Répartition par catégorie', font=dict(size=14, color='#0f172a')),
        xaxis=dict(showgrid=True, gridcolor='#f1f5f9', zeroline=False, title='Déclarations'),
        yaxis=dict(autorange='reversed', showgrid=False),
        height=360,
    )
    return fig.to_json()

def make_pie_chart():
    counts = model.df['categorie_regles'].value_counts()
    colors = [COLORS.get(c, '#374151') for c in counts.index]
    fig = go.Figure(go.Pie(
        labels=counts.index, values=counts.values,
        marker=dict(colors=colors, line=dict(color='#ffffff', width=2)),
        hole=0.45, textinfo='percent',
        hovertemplate='<b>%{label}</b><br>%{value} (%{percent})<extra></extra>'
    ))
    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text='Distribution des sinistres', font=dict(size=14, color='#0f172a')),
        showlegend=True,
        legend=dict(orientation='v', font=dict(size=11), bgcolor='#ffffff',
                    bordercolor='#e2e8f0', borderwidth=1),
        height=360,
    )
    return fig.to_json()

def make_selection_k_chart():
    """Graphique 4-en-1 : Elbow + Silhouette + Davies-Bouldin + GAP"""
    k = model.k_range
    k_opt = model.k_optimal

    fig = make_subplots(rows=2, cols=2,
        subplot_titles=['① Méthode du Coude (Inertie)',
                        '② Silhouette Score',
                        '③ Davies-Bouldin Index',
                        '④ GAP Statistic'],
        vertical_spacing=0.18, horizontal_spacing=0.12)

    pt_colors = lambda c1, c2: [c1 if ki == k_opt else c2 for ki in k]
    pt_sizes  = [10 if ki == k_opt else 5 for ki in k]

    # Elbow
    fig.add_trace(go.Scatter(x=k, y=model.inertias, mode='lines+markers',
        line=dict(color='#1a5fb4', width=2.5),
        marker=dict(size=pt_sizes, color=pt_colors('#1a5fb4', '#93c5fd')),
        name='Inertie', hovertemplate='K=%{x}<br>Inertie=%{y:.0f}<extra></extra>'),
        row=1, col=1)
    fig.add_vline(x=k_opt, line_dash='dot', line_color='#993556',
                  annotation_text=f'K={k_opt}', annotation_font_color='#993556', row=1, col=1)

    # Silhouette
    bar_colors = ['#276749' if ki == k_opt else '#86efac' for ki in k]
    fig.add_trace(go.Bar(x=k, y=model.silhouettes, marker_color=bar_colors,
        marker_line_width=0, name='Silhouette',
        hovertemplate='K=%{x}<br>Score=%{y:.4f}<extra></extra>'),
        row=1, col=2)

    # Davies-Bouldin
    fig.add_trace(go.Scatter(x=k, y=model.db_scores, mode='lines+markers',
        line=dict(color='#92400e', width=2.5),
        marker=dict(size=pt_sizes, color=pt_colors('#92400e', '#fcd34d')),
        name='DB Index', hovertemplate='K=%{x}<br>DB=%{y:.4f}<extra></extra>'),
        row=2, col=1)
    fig.add_vline(x=k_opt, line_dash='dot', line_color='#993556',
                  annotation_text=f'K={k_opt}', annotation_font_color='#993556', row=2, col=1)

    # GAP Statistic
    fig.add_trace(go.Scatter(x=k, y=model.gap_vals, mode='lines+markers',
        line=dict(color='#4c1d95', width=2.5),
        marker=dict(size=pt_sizes, color=pt_colors('#4c1d95', '#c4b5fd')),
        error_y=dict(type='data', array=model.gap_stds, color='rgba(76,29,149,0.3)',
                     thickness=1.5, width=4),
        name='GAP', hovertemplate='K=%{x}<br>GAP=%{y:.4f}<extra></extra>'),
        row=2, col=2)
    fig.add_vline(x=k_opt, line_dash='dot', line_color='#993556',
                  annotation_text=f'K={k_opt}', annotation_font_color='#993556', row=2, col=2)

    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text=f'Sélection du K optimal — 4 méthodes → K = {k_opt}',
                   font=dict(size=14, color='#0f172a')),
        showlegend=False, height=560,
    )
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=12, color='#475569'))
    fig.update_xaxes(showgrid=True, gridcolor='#f1f5f9', zeroline=False, tickvals=k)
    fig.update_yaxes(showgrid=True, gridcolor='#f1f5f9', zeroline=False)
    return fig.to_json()

def make_consensus_chart():
    methods = ['Elbow', 'Silhouette', 'Davies-Bouldin', 'GAP Statistic']
    vals    = [model.k_votes['elbow'], model.k_votes['silhouette'],
               model.k_votes['db'],   model.k_votes['gap']]
    colors  = ['#1a3c6e' if v == model.k_optimal else '#bfdbfe' for v in vals]
    text_c  = ['#ffffff'  if v == model.k_optimal else '#1a5fb4'  for v in vals]

    fig = go.Figure(go.Bar(
        y=methods, x=vals, orientation='h',
        marker_color=colors, marker_line_width=0,
        text=[f'K = {v}' for v in vals], textposition='outside',
        textfont=dict(color=['#1a3c6e' if c == '#bfdbfe' else '#fff' for c in colors], size=13),
        hovertemplate='<b>%{y}</b><br>K proposé = %{x}<extra></extra>'
    ))
    fig.add_vline(x=model.k_optimal, line_dash='dot', line_color='#993556',
                  annotation_text=f'Consensus K = {model.k_optimal}',
                  annotation_font_color='#993556')
    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text='Votes des 4 méthodes — Consensus', font=dict(size=14, color='#0f172a')),
        xaxis=dict(showgrid=True, gridcolor='#f1f5f9', range=[0, max(vals) + 2], dtick=1),
        yaxis=dict(showgrid=False, autorange='reversed'),
        height=240,
    )
    return fig.to_json()

def make_pca_chart():
    cd = model.get_cluster_data()
    fig = go.Figure()
    pts = cd['pca_points']
    lbs = cd['pca_labels']
    for i in range(model.k_optimal):
        xi = [pts[j][0] for j in range(len(pts)) if lbs[j] == i]
        yi = [pts[j][1] for j in range(len(pts)) if lbs[j] == i]
        lbl = cd['cluster_names'][i]
        c   = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scatter(x=xi, y=yi, mode='markers', name=lbl,
            marker=dict(color=c, size=4, opacity=0.45, line=dict(width=0)),
            hovertemplate=f'<b>{lbl}</b><extra></extra>'))
    cx = [c[0] for c in cd['centers_2d']]
    cy = [c[1] for c in cd['centers_2d']]
    fig.add_trace(go.Scatter(x=cx, y=cy, mode='markers+text',
        marker=dict(symbol='x', size=14, color='#0f172a', line=dict(width=2.5)),
        text=[str(i) for i in range(model.k_optimal)],
        textposition='top center', textfont=dict(size=10, color='#0f172a'),
        name='Centroïdes'))
    v1, v2 = cd['pca_var']
    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text=f'PCA 2D — {model.k_optimal} clusters', font=dict(size=14, color='#0f172a')),
        xaxis=dict(title=f'PC1 ({v1}% variance)', showgrid=True, gridcolor='#f1f5f9', zeroline=False),
        yaxis=dict(title=f'PC2 ({v2}% variance)', showgrid=True, gridcolor='#f1f5f9', zeroline=False),
        legend=dict(font=dict(size=10), bgcolor='#ffffff', bordercolor='#e2e8f0', borderwidth=1),
        height=460,
    )
    return fig.to_json()

def make_similarity_chart(results):
    if not results:
        return '{}'
    refs   = [r['reference'][-14:] + f"\n{r['categorie'][:14]}" for r in results]
    scores = [r['score'] for r in results]
    colors = ['#1a5fb4' if s >= 0.3 else '#92400e' if s >= 0.15 else '#9ca3af' for s in scores]
    fig = go.Figure(go.Bar(
        x=refs, y=scores, marker_color=colors, marker_line_width=0,
        text=[f"{s:.3f}" for s in scores], textposition='outside',
        hovertemplate='<b>%{x}</b><br>Score: %{y:.4f}<extra></extra>'
    ))
    fig.add_hline(y=0.3,  line_dash='dash', line_color='#1a5fb4',
                  annotation_text='Seuil élevé (0.30)', annotation_font_color='#1a5fb4')
    fig.add_hline(y=0.15, line_dash='dash', line_color='#92400e',
                  annotation_text='Seuil modéré (0.15)', annotation_font_color='#92400e')
    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text='Scores de Similarité Cosinus', font=dict(size=14, color='#0f172a')),
        yaxis=dict(range=[0, max(scores) * 1.35], title='Similarité Cosinus',
                   showgrid=True, gridcolor='#f1f5f9'),
        xaxis=dict(showgrid=False),
        height=320,
    )
    return fig.to_json()

def make_length_chart():
    lengths = model.df['Circonstances'].str.len()
    fig = go.Figure(go.Histogram(
        x=lengths, nbinsx=60,
        marker_color='#1a5fb4', marker_line_color='#ffffff', marker_line_width=1,
        opacity=0.85,
        hovertemplate='%{x} car. : %{y} déclarations<extra></extra>'
    ))
    fig.add_vline(x=lengths.mean(), line_dash='dash', line_color='#993556',
                  annotation_text=f'Moy. {lengths.mean():.0f} car.',
                  annotation_font_color='#993556')
    fig.update_layout(**PLOTLY_LAYOUT,
        title=dict(text='Distribution de la longueur des déclarations',
                   font=dict(size=14, color='#0f172a')),
        xaxis=dict(title='Nombre de caractères', showgrid=True, gridcolor='#f1f5f9', zeroline=False),
        yaxis=dict(title='Fréquence', showgrid=True, gridcolor='#f1f5f9', zeroline=False),
        height=300,
    )
    return fig.to_json()


# ─── Routes Flask ──────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/stats')
def api_stats():
    counts = model.df['categorie_regles'].value_counts().to_dict()
    accord = float((model.df['categorie_regles'] == model.df['categorie_kmeans']).mean() * 100)
    return jsonify({
        'total':        len(model.df),
        'k_optimal':    model.k_optimal,
        'categories':   counts,
        'k_votes':      model.k_votes,
        'k_range':      model.k_range,
        'accord_pct':   round(accord, 1),
        'last_updated': datetime.datetime.now().strftime('%d/%m/%Y %H:%M'),
    })

@app.route('/api/charts')
def api_charts():
    cd = model.get_cluster_data()
    return jsonify({
        'bar':        json.loads(make_category_chart()),
        'pie':        json.loads(make_pie_chart()),
        'selection_k':json.loads(make_selection_k_chart()),
        'consensus':  json.loads(make_consensus_chart()),
        'pca':        json.loads(make_pca_chart()),
        'histogram':  json.loads(make_length_chart()),
        'cluster_data': cd,
    })

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    data = request.get_json()
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'Texte vide'}), 400
    cat       = classify_rule(text)
    similars  = model.search_similar(text, top_k=6)
    sim_chart = json.loads(make_similarity_chart(similars))
    return jsonify({
        'categorie':  cat,
        'color':      COLORS.get(cat, '#374151'),
        'color_light':COLORS_LIGHT.get(cat, '#f1f5f9'),
        'similars':   similars,
        'sim_chart':  sim_chart,
    })

@app.route('/api/save', methods=['POST'])
def api_save():
    data = request.get_json()
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'Texte vide'}), 400
    if len(text) < 10:
        return jsonify({'error': 'Texte trop court (min 10 caractères)'}), 400
    ref, cat = model.add_declaration(text)
    model.df['texte_propre']     = model.df['Circonstances'].apply(preprocess)
    model.df['categorie_regles'] = model.df['Circonstances'].apply(classify_rule)
    return jsonify({
        'success':   True,
        'reference': ref,
        'categorie': cat,
        'total':     len(model.df),
        'message':   f'Déclaration enregistrée — référence : {ref}',
    })

@app.route('/api/retrain', methods=['POST'])
def api_retrain():
    try:
        model.retrain()
        return jsonify({
            'success':   True,
            'k_optimal': model.k_optimal,
            'k_votes':   model.k_votes,
            'total':     len(model.df),
            'message':   f'Modèle re-entraîné — K optimal = {model.k_optimal}',
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/recent')
def api_recent():
    tail = model.df.tail(10)[['Reference', 'Circonstances', 'categorie_regles']].copy()
    tail.columns = ['reference', 'circonstances', 'categorie']
    tail['circonstances'] = tail['circonstances'].str[:130]
    return jsonify(tail.iloc[::-1].to_dict(orient='records'))

@app.route('/api/cluster_stats')
def api_cluster_stats():
    cd = model.get_cluster_data()
    return jsonify({
        'k_optimal':     model.k_optimal,
        'cluster_names': cd['cluster_names'],
        'cluster_sizes': cd['cluster_sizes'],
        'cluster_kws':   cd['cluster_kws'],
    })

if __name__ == '__main__':
    app.run(debug=True, port=5050, host='0.0.0.0')
