# YaneCode Academy - Formation d'été 2026

## Projet : Système de recommandation des films

**Prof : TAOUSSI Jamal**

Ce projet Streamlit permet de saisir le titre d'un film et d'afficher les 5 films les plus similaires avec leurs affiches.

## Structure du projet

Tous les fichiers sont dans le même dossier :

```text
app.py
requirements.txt
movies_metadata.csv
README.md
```

## Installation

Dans le terminal, placez-vous dans le dossier du projet puis exécutez :

```bash
pip install -r requirements.txt
```

## Lancement

```bash
streamlit run app.py
```

## Principe de fonctionnement

1. Charger le dataset `movies_metadata.csv`.
2. Nettoyer les colonnes nécessaires : titre, résumé, genres, affiche, note.
3. Transformer le texte des films en vecteurs numériques avec TF-IDF.
4. Calculer la similarité cosinus entre le film saisi et les autres films.
5. Afficher les 5 films les plus proches avec les posters.

## Exemples de recherche

- Toy Story
- Jumanji
- The Godfather
- Batman
- Avatar
