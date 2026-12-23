# Descente de Gradient pour l'Apprentissage Automatique (From Scratch)

Implémentation « à la main » avec **NumPy** des principaux algorithmes d'optimisation et d'apprentissage automatique, sans recourir aux solveurs de `scikit-learn` (utilisé uniquement pour le chargement des jeux de données et la vérification des résultats).

## Jeux de données et tâches

| Partie | Jeu de données | Tâche / Algorithmes |
|---|---|---|
| **Exercice 1** | — | Descente de gradient à pas fixe & descente stochastique (mini-lots)[cite: 8] |
| **Problème (Parties 1 à 4)** | *Diabetes* (442 patients, 10 variables) | Régression linéaire (MCO), Ridge polynomial (65 variables), Lasso par lissage de Huber, Elastic Net[cite: 8] |
| **Exercice 2** | *Diabetes* | Régression non linéaire par noyaux[cite: 8] |
| **Exercices 3 et 4** | *Breast Cancer Wisconsin* (569 tumeurs, 30 variables) | Régression logistique, SVM[cite: 8] |
| **Exercice 5** | *Wine* (178 vins, 13 variables, 3 classes) | Régression softmax[cite: 8] |

## Contenu implémenté

* **Optimisation (`Exercice 1`)** : Fonctions génériques `descente_gradient` (pas fixe avec critère d'arrêt sur la norme du gradient) et `descente_stochastique` (SGD / mini-lots avec mélange à chaque époque)[cite: 8].
* **Régression linéaire (`Problème - Partie 1`)** : Calcul du hessien $H$, du conditionnement $\kappa$ et de la constante de Lipschitz $L$ ; étude de l'influence du pas ($0.1/L$, $1/L$, $1.9/L$, $2.05/L$) et comparaison avec les équations normales[cite: 8].
* **Ridge polynomial (`Problème - Partie 2`)** : Expansion en monômes de degré 2 (65 variables), validation croisée à 5 blocs pour le choix de $\lambda$, et vérification face à la solution exacte[cite: 8].
* **Lasso par lissage de Huber (`Problème - Partie 3`)** : Implémentation de la perte de Huber et de sa dérivée, étude de la convergence selon $\varepsilon$ ($1$, $0.1$, $0.01$, $0.001$) et comparaison avec `sklearn.linear_model.Lasso`[cite: 8].
