# 🛡️ SinistreAnalyser — Guide de Démarrage

## Structure du projet

```
sinistre_app/
├── app.py                    ← Serveur Flask (backend)
├── projet_v2.ipynb           ← Notebook Jupyter amélioré
├── data/
│   └── Dataset_analyse_circonstances.xlsx
├── templates/
│   └── index.html            ← Interface web
└── README.md
```

## Installation des dépendances

```bash
pip install flask pandas numpy scikit-learn plotly openpyxl
```

## Lancement de l'application web

```bash
cd sinistre_app
python app.py
```

Ouvrir dans le navigateur : **http://localhost:5050**

## Fonctionnalités

### Interface Web
- 🔍 **Analyser** une nouvelle déclaration → catégorie + similarités
- 💾 **Sauvegarder** dans le dataset Excel (automatique)
- 🔄 **Re-entraîner** le modèle avec le nouveau bouton
- 📊 **graphiques interactifs** : barres, camembert, coude, PCA, histogramme
- 🎯 **K optimal automatique** affiché dans le header

### Notebook Jupyter
- Même logique, tout commenté, exportable
- Cellule dédiée pour saisir une déclaration et la sauvegarder

## Notes importantes
- Le dataset est mis à jour en temps réel à chaque sauvegarde
- Le K optimal est recalculé à chaque re-entraînement
