# Saisie automatisée des évaluations repère

Ce projet permet d’extraire automatiquement des informations depuis des feuilles d’évaluation numérisées : lecture OCR, détection OMR et génération CSV.

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/naisatlan/Saisie_automatisee_des_evaluations_repere
cd Saisie_automatisee_des_evaluations_repere
```

### 2. Installer Python 3.10

Assurez‑vous que Python **3.10** est installé. Vérifiez avec :

```bash
python --version
```

### 3. Créer un environnement virtuel

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 4. Installer les dépendances

```bash
pip install -r requirements.txt
```

Cette installation inclut PaddleOCR dans une version compatible.

## Lancer les tests

Les tests unitaires et d’intégration se lancent avec :

```bash
pytest --cov=src --cov-report=term-missing
```
Les tests d’intégration OCR utilisent PaddleOCR et nécessitent donc que celui‑ci soit correctement installé (ce que garantit le fichier `requirements.txt`).

Les tests manuels se lancent avec : 

```bash
python -m tests_manuels.debug
```
Ces tests manuels permettent de visualiser des images de debug.


## Utilisation de l’application

### 1. Construire le layout OCR/OMR

```bash
python main_layout.py
```

Ce script permet à l'utilisateur d'annoter une copie vierge et de générer un layout cartographiant les zones d'intérêt.

### 2. Lancer le traitement complet (OCR + OMR)

```bash
python main.py
```

Ce script lit les copies dans le dossier attendu, les convertit au bon format puis lance la lecture OMR et OCR.

### 3. Évaluer les performances

```bash
python main_accuracy.py
```

Ce script calcule la précision de l’OCR et de l’OMR par rapport aux données de référence.