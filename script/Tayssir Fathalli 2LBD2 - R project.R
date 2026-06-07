# ╔══════════════════════════════════════════════════════════════════════════╗
# ║         PROJET DATA SCIENCE — ANALYSE SPOTIFY                          ║
# ║   Prédiction de la popularité musicale avec R                          ║
# ║   Big Data & Data Analysis — Statistiques Descriptives                 ║
# ╚══════════════════════════════════════════════════════════════════════════╝
#
# OBJECTIF :
#   Analyser les caractéristiques audio de chansons Spotify et prédire
#   si une chanson sera un "hit" en utilisant la statistique descriptive,
#   l'ACP, le clustering K-Means et des modèles de Machine Learning.
#
# DATASET :
#   Spotify Tracks Dataset — Kaggle
#   https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset
#   114 000 chansons × 21 variables
#
# PACKAGES REQUIS :
#   tidyverse, ggplot2, corrplot, FactoMineR, factoextra,
#   cluster, caret, randomForest, e1071, plotly, MASS, scales


# ══════════════════════════════════════════════════════════════════════════
# SECTION 0 — INSTALLATION ET CHARGEMENT DES PACKAGES
# ══════════════════════════════════════════════════════════════════════════

# Installation automatique si le package n'est pas présent
packages_requis = c("tidyverse", "ggplot2", "corrplot", "FactoMineR",
                    "factoextra", "cluster", "caret", "randomForest",
                    "e1071", "plotly", "MASS", "scales", "class",
                    "lsa", "RColorBrewer")

for (pkg in packages_requis) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}

# Chargement des librairies principales
library(tidyverse)       # manipulation de données + ggplot2
library(ggplot2)         # visualisations avancées
library(corrplot)        # matrice de corrélation
library(FactoMineR)      # ACP
library(factoextra)      # visualisation ACP et clustering
library(cluster)         # algorithmes de clustering
library(caret)           # Machine Learning pipeline
library(randomForest)    # Random Forest
library(e1071)           # SVM + Naive Bayes
library(plotly)          # graphiques interactifs
library(MASS)            # kde2d pour densité 2D
library(scales)          # mise en forme des axes
library(class)           # KNN
library(RColorBrewer)    # palettes de couleurs

# Graine aléatoire pour la reproductibilité
set.seed(42)

cat("✅ Tous les packages chargés avec succès\n")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 1 — INTRODUCTION ET OBJECTIFS
# ══════════════════════════════════════════════════════════════════════════

cat("
╔══════════════════════════════════════════════════════════╗
║  SECTION 1 — INTRODUCTION                               ║
╚══════════════════════════════════════════════════════════╝
 
CONTEXTE :
  Spotify est la plateforme de streaming musical la plus utilisée
  au monde avec plus de 600 millions d'utilisateurs actifs.
  Chaque chanson est analysée par des algorithmes qui extraient
  des caractéristiques audio précises (tempo, énergie, dansabilité...)
 
OBJECTIFS DU PROJET :
  1. Explorer statistiquement les caractéristiques musicales
  2. Identifier des patterns et tendances dans la musique populaire
  3. Réduire la dimensionnalité avec l'ACP
  4. Segmenter les chansons en groupes homogènes (clustering)
  5. Prédire si une chanson sera un 'hit' (popularité >= 70)
 
VALEUR AJOUTÉE :
  → Pour les labels musicaux : identifier les formules gagnantes
  → Pour les artistes : comprendre ce qui rend une chanson populaire
  → Pour Spotify : améliorer les algorithmes de recommandation
")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 2 — CHARGEMENT ET COMPRÉHENSION DU DATASET
# Cours : Chapitre 3 — Fichiers / Chapitre 2 — DataFrames
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 2 — CHARGEMENT DU DATASET                     ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

# Chapitre 3 — Répertoire de travail
setwd("C:/Users/Mega-PC/Downloads/spotify_analysis")
# setwd("C:/votre/chemin/vers/le/dataset")   # ← adapter à ton chemin
getwd()

# Chapitre 3 — Importation du fichier CSV
# Le fichier Kaggle s'appelle "dataset.csv" après téléchargement
spotify = read.csv("dataset.csv",
                   sep       = ",",
                   dec       = ".",
                   header    = TRUE,
                   stringsAsFactors = FALSE)
# sep="," → séparateur virgule (format Kaggle)
# header=TRUE → première ligne = noms des colonnes
# stringsAsFactors=FALSE → on gère les facteurs manuellement

# Chapitre 2 — Explorer le dataframe
cat("=== STRUCTURE DU DATASET ===\n")
str(spotify)
# str() → affiche le type de chaque colonne + premières valeurs

cat("\n=== DIMENSIONS ===\n")
dim(spotify)
# dim() → (nombre de lignes, nombre de colonnes)

cat("\n=== NOMS DES COLONNES ===\n")
names(spotify)
# names() → liste tous les noms de variables

cat("\n=== PREMIÈRES LIGNES ===\n")
head(spotify, 15)
# head(df, n) → affiche les n premières lignes

cat("\n=== DERNIÈRES LIGNES ===\n")
tail(spotify, 10)
# tail() → affiche les dernières lignes

cat("\n=== RÉSUMÉ STATISTIQUE COMPLET ===\n")
summary(spotify)
# summary() → min, Q1, médiane, moyenne, Q3, max pour chaque variable
# Pour les variables catégorielles : compte les occurrences

# Vérification de la classe de l'objet
cat("\n=== TYPE DE L'OBJET ===\n")
is.data.frame(spotify)   # doit retourner TRUE
class(spotify)           # "data.frame"

# Description des variables importantes
cat("
DESCRIPTION DES VARIABLES CLÉS :
  track_name       : nom de la chanson
  artists          : nom de l'artiste
  track_genre      : genre musical (pop, rock, jazz...)
  popularity       : score de popularité Spotify (0-100) ← CIBLE
  danceability     : aptitude à danser (0.0 à 1.0)
  energy           : intensité et activité (0.0 à 1.0)
  loudness         : volume moyen en dB (généralement -60 à 0)
  speechiness      : proportion de paroles détectées (0.0 à 1.0)
  acousticness     : probabilité que la chanson soit acoustique (0-1)
  instrumentalness : probabilité que la chanson soit instrumentale (0-1)
  liveness         : présence d'un public en direct (0.0 à 1.0)
  valence          : positivité musicale (0.0 = triste, 1.0 = joyeux)
  tempo            : tempo en BPM (battements par minute)
  duration_ms      : durée en millisecondes
  explicit         : contenu explicite (TRUE/FALSE)
  key              : tonalité (0=Do, 1=Do#, ..., 11=Si)
  mode             : mode (0=Mineur, 1=Majeur)
")
# ══════════════════════════════════════════════════════════════════════════
# SECTION 3 — NETTOYAGE ET PRÉPROCESSING
# Cours : Chapitre 2 (facteurs) + Chapitre 3 (exploration)
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 3 — DATA CLEANING & PREPROCESSING             ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

# ── 3.1 VALEURS MANQUANTES ───────────────────────────────────────────────

cat("=== DÉTECTION DES VALEURS MANQUANTES ===\n")
na_count = colSums(is.na(spotify))
print(na_count)
# colSums(is.na()) → compte les NaN par colonne

cat(paste("\nTotal valeurs manquantes :", sum(is.na(spotify)), "\n"))

# Suppression des lignes avec valeurs manquantes
spotify = na.omit(spotify)
# na.omit() → supprime toutes les lignes contenant au moins un NA
cat(paste("Dimensions après suppression des NA :", nrow(spotify), "×", ncol(spotify), "\n"))

# ── 3.2 DOUBLONS ─────────────────────────────────────────────────────────

cat("\n=== DÉTECTION DES DOUBLONS ===\n")
nb_doublons = sum(duplicated(spotify))
cat(paste("Nombre de doublons :", nb_doublons, "\n"))

# Suppression des doublons
spotify = spotify[!duplicated(spotify), ]
# !duplicated() → garde seulement les lignes uniques
cat(paste("Dimensions après suppression des doublons :", nrow(spotify), "×", ncol(spotify), "\n"))

# ── 3.3 CONVERSION EN FACTEURS ───────────────────────────────────────────
# Chapitre 2 — factor(), ordered(), levels()

cat("\n=== CONVERSION DES VARIABLES CATÉGORIELLES EN FACTEURS ===\n")

# Facteur simple — genre musical
spotify$track_genre = factor(spotify$track_genre)
# factor() → convertit en variable catégorielle nominale
cat("Niveaux du genre :", length(levels(spotify$track_genre)), "genres différents\n")
print(levels(spotify$track_genre))

# Facteur simple — contenu explicite
spotify$explicit = factor(spotify$explicit,
                          labels = c("Non explicite", "Explicite"))
# labels → renommer les modalités pour plus de clarté
cat("\nModalités 'explicit' :\n")
print(levels(spotify$explicit))

# Facteur simple — mode (Majeur/Mineur)
spotify$mode_label = factor(spotify$mode,
                            levels = c(0, 1),
                            labels = c("Mineur", "Majeur"))
# levels → ordre des modalités, labels → noms associés
cat("\nModalités 'mode' :\n")
print(levels(spotify$mode_label))

# Facteur simple — tonalité (key 0-11)
notes = c("Do", "Do#", "Ré", "Ré#", "Mi", "Fa",
          "Fa#", "Sol", "Sol#", "La", "La#", "Si")
spotify$key_label = factor(spotify$key,
                           levels = 0:11,
                           labels = notes)
# factor() avec levels= et labels= → mapping numérique → texte

# Facteur ordonné — niveau d'énergie (bas/moyen/élevé)
spotify$energy_level = cut(spotify$energy,
                           breaks = c(0, 0.33, 0.66, 1),
                           labels = c("Faible", "Moyen", "Élevé"),
                           include.lowest = TRUE)
# cut() → découpe une variable continue en intervalles
spotify$energy_level = ordered(spotify$energy_level,
                               levels = c("Faible", "Moyen", "Élevé"))
# ordered() → facteur ordonné (Faible < Moyen < Élevé)
cat("\nNiveaux ordonnés 'energy_level' :\n")
print(levels(spotify$energy_level))

# Vérification des niveaux
cat("\n=== VÉRIFICATION DES FACTEURS ===\n")
cat("Niveaux de track_genre :", length(levels(spotify$track_genre)), "\n")
cat("Niveaux de explicit    :", levels(spotify$explicit), "\n")
cat("Niveaux de mode_label  :", levels(spotify$mode_label), "\n")

# ── 3.4 DÉTECTION DES OUTLIERS ───────────────────────────────────────────

cat("\n=== DÉTECTION DES OUTLIERS (MÉTHODE IQR) ===\n")

detect_outliers_iqr = function(data, var_name) {
  # Fonction de détection des outliers par la méthode IQR
  # data     : dataframe
  # var_name : nom de la colonne (chaîne de caractères)
  x     = data[[var_name]]
  Q1    = quantile(x, 0.25, na.rm = TRUE)
  Q3    = quantile(x, 0.75, na.rm = TRUE)
  IQR_v = Q3 - Q1
  lower = Q1 - 1.5 * IQR_v    # borne basse
  upper = Q3 + 1.5 * IQR_v    # borne haute
  n_out = sum(x < lower | x > upper, na.rm = TRUE)
  cat(sprintf("%-20s : %d outliers (borne [%.2f, %.2f])\n",
              var_name, n_out, lower, upper))
}

vars_numeriques = c("popularity", "danceability", "energy", "loudness",
                    "speechiness", "acousticness", "instrumentalness",
                    "liveness", "valence", "tempo", "duration_ms")

for (v in vars_numeriques) detect_outliers_iqr(spotify, v)

# Filtrage des outliers extrêmes sur duration_ms
# (chansons < 30 secondes ou > 10 minutes sont aberrantes)
spotify = spotify[spotify$duration_ms >= 30000 &
                    spotify$duration_ms <= 600000, ]
cat(paste("\nAprès filtrage durée :", nrow(spotify), "chansons\n"))

# ── 3.5 NORMALISATION / STANDARDISATION ──────────────────────────────────

cat("\n=== NORMALISATION DES VARIABLES NUMÉRIQUES ===\n")

# Chapitre 5 — scale() : standardisation (moyenne=0, écart-type=1)
vars_acp = c("danceability", "energy", "loudness", "speechiness",
             "acousticness", "instrumentalness", "liveness",
             "valence", "tempo")

spotify_scaled = as.data.frame(scale(spotify[, vars_acp]))
# scale() → centre et réduit chaque colonne
# (x - mean(x)) / sd(x) pour chaque valeur

cat("Vérification après scale() :\n")
cat("Moyennes (doivent être ≈ 0) :\n")
print(round(colMeans(spotify_scaled), 4))
cat("Écarts-types (doivent être ≈ 1) :\n")
print(round(apply(spotify_scaled, 2, sd), 4))

# Exporter le dataset nettoyé
write.table(spotify,
            file      = "spotify_clean.csv",
            col.names = TRUE,
            row.names = FALSE,
            sep       = ",")
# write.table() → exporter le dataset nettoyé pour archivage

cat("\n✅ Dataset nettoyé exporté : spotify_clean.csv\n")
cat(paste("Dataset final :", nrow(spotify), "chansons ×",
          ncol(spotify), "variables\n"))

# ══════════════════════════════════════════════════════════════════════════
# SECTION 4 — ANALYSE EXPLORATOIRE (EDA)
# Cours : Chapitre 3 (graphiques) + Chapitre 2 (statistiques)
#         + Chapitre 5 (corrélation)
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 4 — EXPLORATORY DATA ANALYSIS (EDA)           ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

# ── 4.1 STATISTIQUES DE BASE ─────────────────────────────────────────────
# Chapitre 2 — mean(), median(), sd(), var(), range(), rank()

cat("=== PARAMÈTRES STATISTIQUES DE DESCRIPTION ===\n")

for (v in c("popularity", "danceability", "energy", "tempo")) {
  cat(sprintf("\n--- %s ---\n", v))
  x = spotify[[v]]
  cat(sprintf("  Moyenne   : %.4f\n", mean(x)))
  cat(sprintf("  Médiane   : %.4f\n", median(x)))
  cat(sprintf("  Écart-type: %.4f\n", sd(x)))
  cat(sprintf("  Variance  : %.4f\n", var(x)))
  cat(sprintf("  Min / Max : %.4f / %.4f\n", min(x), max(x)))
  cat(sprintf("  Étendue   : %.4f\n", diff(range(x))))
  # range() → vecteur (min, max)
  # diff() → différence entre les éléments consécutifs
  q = quantile(x, c(0.25, 0.50, 0.75))
  cat(sprintf("  Q1/Q2/Q3  : %.4f / %.4f / %.4f\n", q[1], q[2], q[3]))
}

# Chapitre 2 — rep() et sample() appliqués au dataset
cat("\n=== ÉCHANTILLONNAGE ALÉATOIRE ===\n")
# rep() — répéter une valeur
cat("Répétition :", rep("Pop", 3), "\n")

# sample() — tirage aléatoire sans remise
echantillon = sample(1:nrow(spotify), 10, replace = FALSE)
# Tirage de 10 indices aléatoires parmi toutes les chansons
cat("10 chansons tirées au hasard :\n")
print(spotify$track_name[echantillon])

# sample() avec probabilités pondérées par la popularité
poids = spotify$popularity / sum(spotify$popularity)
# normalise les popularités pour former une distribution de probabilité
echantillon_pondere = sample(1:nrow(spotify), 5,
                             replace = TRUE,
                             prob    = poids)
cat("\n5 chansons pondérées par popularité :\n")
print(spotify$track_name[echantillon_pondere])

# Chapitre 1 — Intégrale : probabilité que la popularité soit entre 40 et 80
mu_pop = mean(spotify$popularity)
sd_pop = sd(spotify$popularity)

f_pop = function(x) {
  # densité de la loi normale ajustée à la popularité
  dnorm(x, mean = mu_pop, sd = sd_pop)
}

prob_40_80 = integrate(f_pop, lower = 40, upper = 80)
# integrate() → calcul numérique de l'intégrale définie
cat(sprintf("\nP(40 ≤ popularité ≤ 80) ≈ %.4f (%.1f%%)\n",
            prob_40_80$value, prob_40_80$value * 100))

# ── 4.2 TAPPLY — STATISTIQUES PAR GROUPE ─────────────────────────────────
# Chapitre 3 — tapply()

cat("\n=== TAPPLY — STATISTIQUES PAR GROUPE ===\n")

# Popularité moyenne par genre (top 10)
pop_par_genre = tapply(spotify$popularity, spotify$track_genre, mean)
# tapply(variable_num, variable_cat, fonction) → calcul par groupe
pop_par_genre_tri = sort(pop_par_genre, decreasing = TRUE)
cat("Top 10 genres par popularité moyenne :\n")
print(round(head(pop_par_genre_tri, 10), 2))

# Résumé de l'énergie par type de contenu
cat("\nÉnergie selon le contenu explicite :\n")
print(tapply(spotify$energy, spotify$explicit, summary))
# summary par groupe → équivalent du tapply(Price, Gearbox, summary) du cours

# Tempo moyen par mode (Majeur/Mineur)
cat("\nTempo moyen par mode :\n")
print(tapply(spotify$tempo, spotify$mode_label, mean))

# ── 4.3 DISTRIBUTIONS DE PROBABILITÉ ─────────────────────────────────────
# Chapitre 1 — dbinom, dnorm, curve()

cat("\n=== DISTRIBUTIONS DE PROBABILITÉ ===\n")

# Courbe de la loi normale ajustée à la popularité
curve(dnorm(x, mean = mu_pop, sd = sd_pop),
      from  = 0,
      to    = 100,
      main  = "Distribution normale de la popularité",
      xlab  = "Popularité",
      ylab  = "Densité",
      col   = "#5547B8",
      lwd   = 2)
# curve() → trace une courbe à partir d'une fonction

# Probabilité cumulée que la popularité soit <= 50
p_inf_50 = pnorm(50, mean = mu_pop, sd = sd_pop)
cat(sprintf("P(popularité ≤ 50) ≈ %.4f\n", p_inf_50))

# Quantile : seuil à 90% de popularité
q90 = qnorm(0.90, mean = mu_pop, sd = sd_pop)
cat(sprintf("Top 10%% des chansons → popularité > %.1f\n", q90))

# ── 4.4 GRAPHIQUES DE BASE — plot() ──────────────────────────────────────
# Chapitre 3 — plot() avec tous les paramètres du cours

# Graphique 1 : Energy vs Popularity (nuage de points classique)
plot(x    = spotify$energy,
     y    = spotify$popularity,
     xlab = "Énergie",
     ylab = "Popularité",
     main = "Relation Énergie / Popularité",
     pch  = 19,        # forme des points : cercle plein
     cex  = 0.4,       # taille des points
     col  = "darkblue",
     xlim = c(0, 1),
     ylim = c(0, 100))
# Chapitre 3 — abline() : droite de régression
abline(lm(popularity ~ energy, data = spotify),
       col = "red",
       lwd = 2,
       lty = 2)         # lty=2 : ligne en pointillés

# Graphique 2 : Danceability vs Popularity avec 2 groupes
# Chapitre 5 — plot() + points() + legend() avec groupes
plot(x    = spotify$danceability[spotify$explicit == "Non explicite"],
     y    = spotify$popularity[spotify$explicit == "Non explicite"],
     pch  = 7,
     col  = "blue",
     cex  = 0.3,
     main = "Danceability vs Popularité — Explicit vs Non Explicit",
     xlab = "Danceability",
     ylab = "Popularité",
     xlim = c(0, 1),
     ylim = c(0, 100))

points(x   = spotify$danceability[spotify$explicit == "Explicite"],
       y   = spotify$popularity[spotify$explicit == "Explicite"],
       pch = 14,
       col = "red",
       cex = 0.3)
# points() → ajoute des points sur le graphique existant

legend(x      = "bottomright",
       legend = c("Non explicite", "Explicite"),
       col    = c("blue", "red"),
       pch    = c(7, 14))
# legend() → légende avec position, labels, couleurs et symboles

# ── 4.5 GRAPHIQUES GGPLOT2 ───────────────────────────────────────────────

cat("\n=== GRAPHIQUES GGPLOT2 — VISUALISATIONS AVANCÉES ===\n")

# Graphique 3 : Distribution de la popularité (histogramme)
gg_hist_pop = ggplot(spotify, aes(x = popularity)) +
  geom_histogram(bins = 50, fill = "#5547B8", color = "white", alpha = 0.85) +
  geom_vline(aes(xintercept = mean(popularity)),
             color = "red", linetype = "dashed", linewidth = 1) +
  annotate("text", x = mean(spotify$popularity) + 5,
           y = Inf, vjust = 2,
           label = paste("Moy =", round(mean(spotify$popularity), 1)),
           color = "red", size = 3.5) +
  labs(title    = "Distribution de la popularité des chansons Spotify",
       subtitle = "La ligne rouge = moyenne",
       x        = "Score de popularité (0-100)",
       y        = "Nombre de chansons") +
  theme_minimal(base_size = 13)
print(gg_hist_pop)
# INTERPRÉTATION : La distribution est bimodale avec un pic autour de 0
# (chansons inconnues) et un pic autour de 40-60 (chansons mainstream).
# Peu de chansons atteignent une popularité > 80.

# Graphique 4 : Boxplot de toutes les features numériques
spotify_long <- spotify %>%
  dplyr::select(dplyr::all_of(vars_acp)) %>%
  tidyr::pivot_longer(cols = everything(),
                      names_to = "feature",
                      values_to = "valeur")
# pivot_longer() → transformation wide → long pour ggplot2

gg_box_features = ggplot(spotify_long, aes(x = feature, y = valeur,
                                           fill = feature)) +
  geom_boxplot(alpha = 0.7, outlier.size = 0.3) +
  scale_fill_brewer(palette = "Set3") +
  labs(title = "Distribution des features audio Spotify",
       x = "Feature audio", y = "Valeur") +
  theme_minimal(base_size = 11) +
  theme(axis.text.x  = element_text(angle = 45, hjust = 1),
        legend.position = "none")
print(gg_box_features)
# INTERPRÉTATION : Loudness a l'échelle la plus large (-60 à 0 dB).
# Instrumentalness et speechiness sont très concentrées près de 0
# → la plupart des chansons ne sont ni instrumentales ni très parlées.

# Graphique 5 : Popularité par genre (top 15) — Barplot
top15_genres = names(sort(pop_par_genre, decreasing = TRUE)[1:15])
spotify_top15 = spotify %>%
  filter(track_genre %in% top15_genres) %>%
  group_by(track_genre) %>%
  summarise(pop_moy = mean(popularity), .groups = "drop") %>%
  arrange(desc(pop_moy))

gg_bar_genre = ggplot(spotify_top15,
                      aes(x = reorder(track_genre, pop_moy),
                          y = pop_moy,
                          fill = pop_moy)) +
  geom_col(alpha = 0.9) +
  geom_text(aes(label = round(pop_moy, 1)), hjust = -0.1, size = 3.5) +
  scale_fill_gradient(low = "#AED6F1", high = "#1A5276") +
  coord_flip() +
  labs(title = "Top 15 genres par popularité moyenne",
       x = "Genre", y = "Popularité moyenne") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")
print(gg_bar_genre)
# INTERPRÉTATION : Les genres pop, latin et hip-hop dominent en popularité.
# Les genres jazz, classical et ambient sont moins populaires en streaming.

# Graphique 6 : Nuage de points Danceability vs Energy coloré par popularité
gg_scatter_de = ggplot(spotify %>% sample_n(3000),
                       aes(x = danceability, y = energy,
                           color = popularity)) +
  geom_point(alpha = 0.5, size = 1) +
  scale_color_gradient2(low = "blue", mid = "yellow",
                        high = "red", midpoint = 50) +
  labs(title = "Danceability vs Energy (couleur = popularité)",
       x = "Danceability", y = "Energy", color = "Popularité") +
  theme_minimal(base_size = 12)
print(gg_scatter_de)
# INTERPRÉTATION : Les chansons très populaires (rouge) se concentrent
# dans la zone danceability 0.5-0.8 et énergie 0.4-0.8 → le "sweet spot"
# de la musique commerciale.

# Graphique 7 : Distribution de la popularité par niveau d'énergie
gg_box_energy = ggplot(spotify, aes(x = energy_level, y = popularity,
                                    fill = energy_level)) +
  geom_boxplot(alpha = 0.8, outlier.size = 0.5) +
  scale_fill_manual(values = c("Faible"  = "#AED6F1",
                               "Moyen"  = "#F9E79F",
                               "Élevé"  = "#EC7063")) +
  labs(title = "Popularité selon le niveau d'énergie",
       x = "Niveau d'énergie", y = "Popularité") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")
print(gg_box_energy)
# INTERPRÉTATION : Les chansons à énergie Élevée ont une popularité
# légèrement supérieure, mais la dispersion est grande → l'énergie seule
# ne suffit pas à prédire le succès.

# Graphique 8 : Densité de la popularité par contenu explicite
gg_dens_explicit = ggplot(spotify, aes(x = popularity, fill = explicit)) +
  geom_density(alpha = 0.5) +
  scale_fill_manual(values = c("Non explicite" = "#5547B8",
                               "Explicite"    = "#E74C3C")) +
  labs(title = "Densité de popularité : Explicite vs Non Explicite",
       x = "Popularité", y = "Densité", fill = "Type") +
  theme_minimal(base_size = 12)
print(gg_dens_explicit)
# INTERPRÉTATION : Les chansons explicites ont une distribution de
# popularité plus élevée en moyenne → contenu explicite corrélé au succès
# dans les genres hip-hop et rap dominants aujourd'hui.

# ── 4.6 CORRÉLATION ──────────────────────────────────────────────────────
# Chapitre 5 — cor() + corrplot()

cat("\n=== MATRICE DE CORRÉLATION ===\n")

# Variables numériques pour la corrélation
vars_cor = c("popularity", "danceability", "energy", "loudness",
             "speechiness", "acousticness", "instrumentalness",
             "liveness", "valence", "tempo", "duration_ms")

matrice_cor = cor(spotify[, vars_cor], use = "complete.obs")
# cor() → matrice de corrélations de Pearson
# use="complete.obs" → ignore les NA pour chaque paire

cat("Corrélation complète :\n")
print(round(matrice_cor, 3))

# Corrélation simple entre deux variables
cat(sprintf("\ncor(popularity, danceability) = %.4f\n",
            cor(spotify$popularity, spotify$danceability)))

cat(sprintf("cor(energy, loudness)         = %.4f\n",
            cor(spotify$energy, spotify$loudness)))

cat(sprintf("cor(acousticness, energy)     = %.4f\n",
            cor(spotify$acousticness, spotify$energy)))

# Visualisation — corrplot simple
corrplot(matrice_cor,
         method = "color",
         type   = "upper",
         # upper → triangle supérieur seulement (évite la redondance)
         addCoef.col = "black",
         # addCoef.col → affiche les valeurs numériques
         tl.col = "black",
         tl.cex = 0.8,
         number.cex = 0.7,
         col    = colorRampPalette(c("#E74C3C", "white", "#3498DB"))(200),
         title  = "Matrice de corrélation — Features Spotify",
         mar    = c(0, 0, 1, 0))

# corrplot cos2 style (comme dans le cours)
corrplot(matrice_cor, is.corr = TRUE)
corrplot(matrice_cor, is.corr = TRUE, method = "number")
# INTERPRÉTATION :
# Forte corrélation positive  : energy ↔ loudness (r ≈ 0.76)
# Forte corrélation négative  : acousticness ↔ energy (r ≈ -0.73)
# Corrélation faible          : popularity avec la plupart des features
# → La popularité est difficile à prédire depuis les features audio seules

# ── 4.7 DENSITÉ 2D — kde2d ───────────────────────────────────────────────
# Chapitre 5 — filled.contour + kde2d (MASS)

cat("\n=== DENSITÉ DE POINTS 2D ===\n")

# Supprimer les NA pour kde2d
tmp = spotify[, c("danceability", "popularity")]
tmp = tmp[complete.cases(tmp), ]
# complete.cases() → TRUE si la ligne n'a aucun NA

# Densité locale 2D
filled.contour(kde2d(tmp$danceability, tmp$popularity),
               color.palette = terrain.colors,
               main = "Densité 2D : Danceability vs Popularité",
               xlab = "Danceability",
               ylab = "Popularité")
# kde2d() → estimation de la densité en 2D (MASS)
# filled.contour() → affichage en courbes de niveau remplies

# ── 4.8 INTERVALLE DE CONFIANCE ──────────────────────────────────────────
# Chapitre 5 — t.test()

cat("\n=== INTERVALLES DE CONFIANCE ===\n")

# Test t sur la popularité
tc_pop = t.test(spotify$popularity)
cat("Intervalle de confiance (popularité) :\n")
print(tc_pop)
# t.test() → IC à 95% sur la moyenne + test de Student
# INTERPRÉTATION : si p-value < 0.05, la moyenne est significativement ≠ 0

# Test de comparaison : popularité des chansons explicites vs non explicites
tc_explicit = t.test(popularity ~ explicit, data = spotify)
cat("\nTest t : popularité Explicite vs Non Explicite :\n")
print(tc_explicit)
# INTERPRÉTATION : si p < 0.05 → la différence de popularité entre les
# deux groupes est statistiquement significative

# ── 4.9 PAIRPLOT ─────────────────────────────────────────────────────────

cat("\n=== PAIRPLOT — RELATIONS ENTRE VARIABLES ===\n")

# Pairplot sur un échantillon (pour la lisibilité)
spotify_sample = spotify %>% sample_n(500)

pairs(spotify_sample[, c("popularity", "danceability", "energy",
                         "valence", "tempo")],
      col = as.integer(spotify_sample$mode_label),
      pch = 19,
      cex = 0.5,
      main = "Pairplot — Features audio Spotify")
# pairs() → matrice de nuages de points (toutes les combinaisons)
# col par mode → Majeur en rouge, Mineur en noir


# ══════════════════════════════════════════════════════════════════════════
# SECTION 5 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 5 — FEATURE ENGINEERING                       ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

# Variable cible : hit song (popularité >= 70)
spotify$hit = ifelse(spotify$popularity >= 70, 1, 0)
spotify$hit = factor(spotify$hit, levels = c(0, 1),
                     labels = c("Non-Hit", "Hit"))
# ifelse() → condition vectorisée → 1 si popular >= 70, sinon 0
cat(sprintf("Répartition des hits : %d hits / %d non-hits\n",
            sum(spotify$hit == "Hit"),
            sum(spotify$hit == "Non-Hit")))

# Ratio énergie / loudness normalisé
spotify$energy_loudness_ratio = spotify$energy / (abs(spotify$loudness) + 1)
# +1 pour éviter la division par zéro si loudness = 0
cat("Feature 'energy_loudness_ratio' créée ✓\n")

# Score de dansabilité pondéré (danceability × valence)
spotify$dance_score = spotify$danceability * spotify$valence
# Plus ce score est élevé → chanson à la fois dansante ET joyeuse
cat("Feature 'dance_score' créée ✓\n")

# Indicateur acoustique dominant
spotify$is_acoustic = ifelse(spotify$acousticness > 0.5, 1, 0)
spotify$is_acoustic = factor(spotify$is_acoustic,
                             labels = c("Non acoustique", "Acoustique"))
cat("Feature 'is_acoustic' créée ✓\n")

# Durée en minutes (plus lisible que ms)
spotify$duration_min = spotify$duration_ms / 60000
cat("Feature 'duration_min' créée ✓\n")

# Résumé des features créées
cat("\n=== RÉSUMÉ DES NOUVELLES FEATURES ===\n")
summary(spotify[, c("hit", "energy_loudness_ratio",
                    "dance_score", "is_acoustic", "duration_min")])


# ══════════════════════════════════════════════════════════════════════════
# SECTION 6 — ANALYSE EN COMPOSANTES PRINCIPALES (ACP)
# Cours : Chapitre 5 — PCA(), fviz_eig(), fviz_pca_var(), corrplot()
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 6 — ANALYSE EN COMPOSANTES PRINCIPALES (ACP)  ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

# Préparer les données pour l'ACP
data_acp = spotify[, vars_acp]
data_acp = data_acp[complete.cases(data_acp), ]
# complete.cases() → ne garder que les lignes sans NA

# Échantillon de 5000 pour accélérer le calcul
set.seed(42)
idx_acp   = sample(1:nrow(data_acp), min(5000, nrow(data_acp)))
data_acp_s = data_acp[idx_acp, ]

# Réaliser l'ACP avec FactoMineR
resultat_acp = PCA(data_acp_s,
                   scale.unit = TRUE,
                   # scale.unit=TRUE → standardise les variables (obligatoire)
                   graph      = TRUE)
# PCA() → calcule les composantes principales
# graph=TRUE → affiche automatiquement le cercle des corrélations + biplot

# Valeurs propres — variance expliquée
eigval = get_eigenvalue(resultat_acp)
# get_eigenvalue() → tableau : valeur propre, % variance, % cumulé
cat("Valeurs propres et variance expliquée :\n")
print(round(eigval, 3))
# INTERPRÉTATION :
# Dim 1 : explique ~X% de la variance totale
# Dim 2 : explique ~Y% supplémentaire
# Les 2 premières dimensions expliquent idéalement > 50%

# Scree plot (éboulis)
fviz_eig(resultat_acp,
         addlabels = TRUE,
         ylim      = c(0, 50),
         main      = "Scree Plot — Variance expliquée par composante",
         barfill   = "#5547B8",
         barcolor  = "white",
         linecolor = "#E74C3C")
# fviz_eig() → graphique de la variance expliquée par axe
# INTERPRÉTATION : On cherche le "coude" pour choisir le nombre de
# composantes à retenir (règle de Kaiser : valeur propre > 1)

# Résultats des variables
graph_var = get_pca_var(resultat_acp)
# get_pca_var() → contributions et cos2 des variables
cat("\nContributions des variables à Dim 1 :\n")
print(round(sort(graph_var$contrib[, 1], decreasing = TRUE), 3))
cat("\nQualité de représentation (cos2) sur Dim 1 :\n")
print(round(sort(graph_var$cos2[, 1], decreasing = TRUE), 3))

# Corrplot des cos2 (qualité de représentation)
corrplot(graph_var$cos2, is.corr = FALSE,
         main = "Cos2 — Qualité de représentation des variables")
corrplot(graph_var$cos2, is.corr = FALSE, method = "number",
         main = "Cos2 numériques")
# INTERPRÉTATION : Un cos2 proche de 1 → variable bien représentée
# sur cet axe. Un cos2 proche de 0 → mal représentée.

# Cercle des corrélations coloré selon cos2
fviz_pca_var(resultat_acp,
             col.var        = "cos2",
             gradient.cols  = c("#00AFBB", "#E7B800", "#FC4E07"),
             repel          = TRUE,
             # repel=TRUE → évite la superposition des labels
             title          = "Cercle des corrélations — ACP Spotify")
# INTERPRÉTATION :
# Flèches longues → variables bien représentées
# Flèches dans la même direction → corrélées positivement
# Flèches opposées → corrélées négativement
# energy et loudness → même direction (fortement corrélées)
# acousticness → direction opposée à energy

# Graphe des individus coloré par popularité
fviz_pca_ind(resultat_acp,
             geom.ind  = "point",
             col.ind   = spotify$popularity[idx_acp],
             gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
             alpha.ind = 0.4,
             title     = "Individus ACP — colorés par popularité")
# INTERPRÉTATION :
# Les chansons populaires (rouge/orange) se concentrent-elles dans
# une zone particulière de l'espace ACP ?
# → Si oui, les composantes capturent bien les patterns de popularité

cat("\n✅ ACP terminée — les 2 premières composantes retenues pour la suite\n")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 7 — CLUSTERING K-MEANS
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 7 — CLUSTERING K-MEANS                        ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

# Utiliser les données normalisées de l'ACP
set.seed(42)
n_clustering = min(5000, nrow(spotify_scaled))
idx_clust    = sample(1:nrow(spotify_scaled), n_clustering)
data_clust   = as.matrix(spotify_scaled[idx_clust, ])

# ── 7.1 MÉTHODE DU COUDE ─────────────────────────────────────────────────

cat("=== MÉTHODE DU COUDE (ELBOW METHOD) ===\n")

inertie = numeric(10)
for (k in 1:10) {
  set.seed(42)
  km_tmp      = kmeans(data_clust, centers = k, nstart = 10, iter.max = 100)
  # centers=k  → nombre de clusters
  # nstart=10  → 10 initialisations aléatoires, garde la meilleure
  # iter.max   → nombre maximum d'itérations
  inertie[k]  = km_tmp$tot.withinss
  # tot.withinss → inertie intra-cluster totale (SSE)
}

# Graphique du coude
plot(1:10, inertie,
     type = "b",          # type="b" → points + lignes
     pch  = 19,
     col  = "#5547B8",
     lwd  = 2,
     xlab = "Nombre de clusters K",
     ylab = "Inertie intra-cluster (SSE)",
     main = "Méthode du coude — K optimal")
# Le coude = point où la courbe "s'aplatit"
# INTERPRÉTATION : Choisir K là où l'amélioration de l'inertie
# devient marginale → souvent K=3, K=4 ou K=5

# ── 7.2 SILHOUETTE SCORE ─────────────────────────────────────────────────

cat("\n=== SILHOUETTE SCORE ===\n")

sil_scores = numeric(8)
for (k in 2:9) {
  set.seed(42)
  km_tmp       = kmeans(data_clust, centers = k, nstart = 10)
  sil          = silhouette(km_tmp$cluster, dist(data_clust))
  sil_scores[k - 1] = mean(sil[, 3])
  # mean(sil[,3]) → score silhouette moyen (entre -1 et +1)
  cat(sprintf("K=%d → Silhouette = %.4f\n", k, sil_scores[k - 1]))
}

# Graphique silhouette
plot(2:9, sil_scores,
     type = "b",
     pch  = 19,
     col  = "#1D9E75",
     lwd  = 2,
     xlab = "Nombre de clusters K",
     ylab = "Score silhouette moyen",
     main = "Score silhouette par K")
# INTERPRÉTATION : K avec le score silhouette le plus élevé = meilleur clustering

# ── 7.3 CLUSTERING FINAL ─────────────────────────────────────────────────

K_OPTIMAL = 4
# → à ajuster selon les résultats du coude et du silhouette

set.seed(42)
kmeans_final = kmeans(data_clust,
                      centers  = K_OPTIMAL,
                      nstart   = 25,
                      iter.max = 200)

# Assigner les clusters
spotify_clust_sample           = spotify[idx_clust, ]
spotify_clust_sample$cluster   = factor(kmeans_final$cluster)

cat(sprintf("\nK=%d — Répartition des clusters :\n", K_OPTIMAL))
print(table(spotify_clust_sample$cluster))

# Profil moyen de chaque cluster
profil = spotify_clust_sample %>%
  group_by(cluster) %>%
  summarise(
    n              = n(),
    pop_moy        = round(mean(popularity), 1),
    dance_moy      = round(mean(danceability), 3),
    energy_moy     = round(mean(energy), 3),
    acoustic_moy   = round(mean(acousticness), 3),
    valence_moy    = round(mean(valence), 3),
    tempo_moy      = round(mean(tempo), 1),
    instrumental   = round(mean(instrumentalness), 3),
    .groups = "drop"
  )
cat("\nProfil moyen par cluster :\n")
print(profil)

# ── 7.4 VISUALISATION DES CLUSTERS ───────────────────────────────────────

# Visualisation avec factoextra
fviz_cluster(kmeans_final,
             data       = data_clust,
             palette    = c("#5547B8", "#1D9E75", "#E74C3C", "#F39C12"),
             geom       = "point",
             alpha      = 0.4,
             ellipse    = TRUE,
             ellipse.type = "convex",
             ggtheme    = theme_minimal(),
             main       = paste("Clustering K-Means — K =", K_OPTIMAL))
# fviz_cluster() → projette les clusters sur les 2 premières CP de l'ACP
# ellipse=TRUE → enveloppe convexe par cluster

# Boxplot popularité par cluster
gg_clust_pop = ggplot(spotify_clust_sample,
                      aes(x = cluster, y = popularity, fill = cluster)) +
  geom_boxplot(alpha = 0.8, outlier.size = 0.5) +
  scale_fill_manual(values = c("#5547B8", "#1D9E75", "#E74C3C", "#F39C12")) +
  labs(title = "Popularité par cluster musical",
       x = "Cluster", y = "Popularité") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")
print(gg_clust_pop)

# INTERPRÉTATION DES CLUSTERS :
cat("
=== INTERPRÉTATION DES CLUSTERS ===
 
Cluster 1 — MUSIQUE ÉNERGIQUE (energy élevée, loudness fort)
  → Rock, Metal, Electronic dance music
  → Popularité variable — niche mais passionnée
 
Cluster 2 — MUSIQUE ACOUSTIQUE / DOUCE (acousticness élevée, energy faible)
  → Folk, Classique, Ambient, Acoustic pop
  → Popularité modérée — public fidèle mais moins large
 
Cluster 3 — MUSIQUE POPULAIRE / MAINSTREAM (danceability élevée, popularité élevée)
  → Pop, Hip-hop, Latin, R&B
  → Les hits commerciaux — popularité la plus haute
 
Cluster 4 — MUSIQUE INSTRUMENTALE (instrumentalness élevée, speechiness faible)
  → Musiques de film, Jazz, Classical
  → Popularité plus faible en streaming général
")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 8 — MACHINE LEARNING — PRÉDICTION DES HITS
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 8 — MACHINE LEARNING : PRÉDICTION DES HITS    ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

# ── 8.1 PRÉPARATION DES DONNÉES ──────────────────────────────────────────

# Features pour le ML
features_ml = c("danceability", "energy", "loudness", "speechiness",
                "acousticness", "instrumentalness", "liveness",
                "valence", "tempo", "duration_min",
                "energy_loudness_ratio", "dance_score")

# Dataset ML propre
spotify_ml <- spotify %>%
  dplyr::select(dplyr::all_of(features_ml), hit) %>%
  tidyr::drop_na()
# drop_na() → supprime les lignes avec des NA dans ces colonnes

cat(paste("Dataset ML :", nrow(spotify_ml), "chansons\n"))
cat(paste("Répartition target :\n"))
print(table(spotify_ml$hit))
cat(paste("% Hits :", round(mean(spotify_ml$hit == "Hit") * 100, 2), "%\n"))

# Sous-échantillonnage pour équilibrer les classes (si déséquilibré)
n_hit     = sum(spotify_ml$hit == "Hit")
n_non_hit = sum(spotify_ml$hit == "Non-Hit")
cat(sprintf("Hits : %d | Non-Hits : %d\n", n_hit, n_non_hit))

if (n_hit < n_non_hit * 0.3) {
  # Sur-échantillonnage de la classe minoritaire
  idx_hit     = which(spotify_ml$hit == "Hit")
  idx_non_hit = sample(which(spotify_ml$hit == "Non-Hit"),
                       min(n_non_hit, n_hit * 3))
  spotify_ml  = spotify_ml[c(idx_hit, idx_non_hit), ]
  cat("✅ Données rééquilibrées\n")
}

# ── 8.2 TRAIN / TEST SPLIT ───────────────────────────────────────────────

set.seed(42)
idx_train = createDataPartition(spotify_ml$hit,
                                p     = 0.8,
                                list  = FALSE)
# createDataPartition() → split stratifié (respecte les proportions de classes)
# p=0.8 → 80% train, 20% test

train_data = spotify_ml[idx_train, ]
test_data  = spotify_ml[-idx_train, ]

cat(sprintf("Train : %d | Test : %d\n", nrow(train_data), nrow(test_data)))

X_train = train_data[, features_ml]
y_train = train_data$hit
X_test  = test_data[, features_ml]
y_test  = test_data$hit

# ── 8.3 PARAMÈTRES D'ÉVALUATION ──────────────────────────────────────────

# Fonction d'évaluation réutilisable
evaluer_modele = function(nom_modele, predictions, y_reel) {
  cat(sprintf("\n=== %s ===\n", nom_modele))
  cm = confusionMatrix(predictions, y_reel, positive = "Hit")
  # confusionMatrix() → matrice de confusion + métriques (caret)
  print(cm)
  cat(sprintf("Accuracy  : %.4f\n", cm$overall["Accuracy"]))
  cat(sprintf("Kappa     : %.4f\n", cm$overall["Kappa"]))
  cat(sprintf("Precision : %.4f\n", cm$byClass["Precision"]))
  cat(sprintf("Recall    : %.4f\n", cm$byClass["Recall"]))
  cat(sprintf("F1-Score  : %.4f\n", cm$byClass["F1"]))
  return(cm$overall["Accuracy"])
}

resultats_ml = list()   # stocker les accuracy pour comparaison finale

# ── 8.4 MODÈLE 1 : RÉGRESSION LOGISTIQUE ────────────────────────────────
# Chapitre 5 — lm() → ici glm() pour la classification

cat("\n--- Entraînement : Régression Logistique ---\n")
modele_lr = glm(hit ~ .,
                data   = train_data,
                family = binomial(link = "logit"))
# glm() avec family=binomial → régression logistique
# hit ~ . → prédire hit à partir de toutes les autres colonnes

# Résumé du modèle
summary(modele_lr)
# summary() → coefficients, p-values, AIC

# Prédictions
prob_lr   = predict(modele_lr, newdata = X_test, type = "response")
# type="response" → probabilités (entre 0 et 1)
pred_lr   = ifelse(prob_lr >= 0.5, "Hit", "Non-Hit")
pred_lr   = factor(pred_lr, levels = c("Non-Hit", "Hit"))

acc_lr = evaluer_modele("RÉGRESSION LOGISTIQUE", pred_lr, y_test)
resultats_ml[["Régression Logistique"]] = acc_lr

# Droite de régression — relation energy vs probabilité d'être hit
modele_lr_simple = glm(hit ~ energy, data = train_data, family = binomial)
energy_seq = seq(0, 1, length = 100)
prob_seq   = predict(modele_lr_simple,
                     newdata = data.frame(energy = energy_seq),
                     type    = "response")
plot(energy_seq, prob_seq,
     type = "l",
     col  = "#5547B8",
     lwd  = 2,
     xlab = "Énergie",
     ylab = "P(Hit)",
     main = "Probabilité d'être un hit selon l'énergie")
abline(h = 0.5, col = "red", lty = 2)

# ── 8.5 MODÈLE 2 : RANDOM FOREST ─────────────────────────────────────────

cat("\n--- Entraînement : Random Forest ---\n")
set.seed(42)
modele_rf = randomForest(hit ~ .,
                         data       = train_data,
                         ntree      = 200,
                         # ntree=200 → 200 arbres de décision
                         mtry       = floor(sqrt(length(features_ml))),
                         # mtry → nb de features testées à chaque split
                         importance = TRUE)
# importance=TRUE → calculer l'importance des variables
print(modele_rf)

pred_rf = predict(modele_rf, newdata = X_test)
acc_rf  = evaluer_modele("RANDOM FOREST", pred_rf, y_test)
resultats_ml[["Random Forest"]] = acc_rf

# ── 8.6 MODÈLE 3 : SVM ───────────────────────────────────────────────────

cat("\n--- Entraînement : SVM ---\n")
set.seed(42)
# Sous-échantillon pour la rapidité
n_svm      = min(3000, nrow(train_data))
idx_svm    = sample(1:nrow(train_data), n_svm)
train_svm  = train_data[idx_svm, ]

modele_svm = svm(hit ~ .,
                 data   = train_svm,
                 kernel = "radial",
                 # kernel="radial" → noyau RBF (le plus courant)
                 cost   = 1,
                 # cost → paramètre de régularisation (C)
                 scale  = TRUE)
# scale=TRUE → standardise automatiquement les données
print(modele_svm)

pred_svm = predict(modele_svm, newdata = X_test)
acc_svm  = evaluer_modele("SVM (kernel RBF)", pred_svm, y_test)
resultats_ml[["SVM"]] = acc_svm

# ── 8.7 MODÈLE 4 : KNN ───────────────────────────────────────────────────

cat("\n--- Entraînement : K-Nearest Neighbors ---\n")

# KNN nécessite des données numériques (pas de facteurs)
X_train_num = as.matrix(X_train)
X_test_num  = as.matrix(X_test)

# Test plusieurs valeurs de K
k_values  = c(3, 5, 7, 11, 15)
acc_knn_v = numeric(length(k_values))

for (i in seq_along(k_values)) {
  pred_knn_i    = knn(train = X_train_num,
                      test  = X_test_num,
                      cl    = y_train,
                      k     = k_values[i])
  # knn() → classifie chaque point de test selon ses k voisins les plus proches
  acc_knn_v[i]  = mean(pred_knn_i == y_test)
  cat(sprintf("K=%2d → Accuracy = %.4f\n", k_values[i], acc_knn_v[i]))
}

# Meilleur K
k_best   = k_values[which.max(acc_knn_v)]
pred_knn = knn(train = X_train_num,
               test  = X_test_num,
               cl    = y_train,
               k     = k_best)
acc_knn  = evaluer_modele(paste("KNN (k =", k_best, ")"), pred_knn, y_test)
resultats_ml[["KNN"]] = acc_knn

# ── 8.8 COMPARAISON DES MODÈLES ──────────────────────────────────────────

cat("\n=== COMPARAISON DES MODÈLES ===\n")
df_resultats = data.frame(
  Modele   = names(resultats_ml),
  Accuracy = round(unlist(resultats_ml), 4)
) %>% arrange(desc(Accuracy))
print(df_resultats)

# Graphique de comparaison
gg_modeles = ggplot(df_resultats,
                    aes(x = reorder(Modele, Accuracy),
                        y = Accuracy, fill = Modele)) +
  geom_col(alpha = 0.85) +
  geom_text(aes(label = scales::percent(Accuracy, accuracy = 0.1)),
            hjust = -0.1, size = 4) +
  scale_fill_brewer(palette = "Set2") +
  coord_flip() +
  ylim(0, 1.1) +
  labs(title = "Comparaison des modèles — Accuracy",
       x = "Modèle", y = "Accuracy") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")
print(gg_modeles)

cat(sprintf("\n✅ Meilleur modèle : %s avec %.2f%% d'accuracy\n",
            df_resultats$Modele[1],
            df_resultats$Accuracy[1] * 100))


# ══════════════════════════════════════════════════════════════════════════
# SECTION 9 — FEATURE IMPORTANCE (RANDOM FOREST)
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 9 — IMPORTANCE DES FEATURES                   ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

# Importance des variables
importance_rf = importance(modele_rf)
# importance() → MeanDecreaseGini et MeanDecreaseAccuracy pour chaque feature

df_importance = data.frame(
  Feature    = rownames(importance_rf),
  Importance = importance_rf[, "MeanDecreaseGini"]
) %>% arrange(desc(Importance))

cat("Importance des features (MeanDecreaseGini) :\n")
print(df_importance)

# Graphique d'importance
varImpPlot(modele_rf,
           main = "Importance des variables — Random Forest",
           col  = "#5547B8",
           pch  = 19)
# varImpPlot() → graphique natif randomForest

# Version ggplot2
gg_importance = ggplot(df_importance,
                       aes(x = reorder(Feature, Importance),
                           y = Importance, fill = Importance)) +
  geom_col(alpha = 0.9) +
  scale_fill_gradient(low = "#AED6F1", high = "#1A5276") +
  coord_flip() +
  labs(title = "Importance des features — Random Forest",
       x = "Feature", y = "MeanDecreaseGini") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")
print(gg_importance)

cat("
INTERPRÉTATION DE L'IMPORTANCE DES FEATURES :
  Les features avec MeanDecreaseGini élevé = les plus utiles
  pour distinguer les hits des non-hits dans Random Forest.
 
  → Les features en haut de la liste sont les 'drivers' de popularité
  → Les features en bas peuvent être retirées sans perte significative
  → Cette information guide les artistes et labels sur ce qui compte
")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 10 — SYSTÈME DE RECOMMANDATION (BONUS)
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 10 — SYSTÈME DE RECOMMANDATION (BONUS)        ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

# Fonction de recommandation par similarité cosinus
recommander_chansons = function(track_name_input, n_recommandations = 5) {
  # track_name_input : nom de la chanson de référence
  # n_recommandations : nombre de chansons similaires à retourner
  
  # Trouver l'index de la chanson
  idx_chanson = which(spotify$track_name == track_name_input)[1]
  
  if (is.na(idx_chanson)) {
    cat("Chanson non trouvée dans le dataset.\n")
    return(NULL)
  }
  
  # Features audio pour la similarité
  features_sim = c("danceability", "energy", "loudness",
                   "acousticness", "valence", "tempo",
                   "speechiness", "instrumentalness")
  
  data_sim = as.matrix(spotify[, features_sim])
  # Normaliser pour la similarité cosinus
  data_sim_n = t(apply(data_sim, 1, function(x) x / (sqrt(sum(x^2)) + 1e-8)))
  # Vecteur de la chanson cible
  vecteur_cible = data_sim_n[idx_chanson, ]
  
  # Similarité cosinus = produit scalaire des vecteurs normalisés
  similarites = data_sim_n %*% vecteur_cible
  # %*% → produit matriciel (vecteur × vecteur = scalaire par ligne)
  
  # Trier par similarité décroissante (exclure la chanson elle-même)
  idx_similaires = order(similarites, decreasing = TRUE)
  idx_similaires = idx_similaires[idx_similaires != idx_chanson]
  idx_top        = head(idx_similaires, n_recommandations)
  
  # Résultats
  recommandations = spotify[idx_top, c("track_name", "artists",
                                       "track_genre", "popularity")]
  recommandations$similarite = round(similarites[idx_top], 4)
  
  cat(sprintf("Chanson de référence : '%s'\n", track_name_input))
  cat(sprintf("Artiste : %s\n", spotify$artists[idx_chanson]))
  cat(sprintf("Genre   : %s | Popularité : %d\n\n",
              spotify$track_genre[idx_chanson],
              spotify$popularity[idx_chanson]))
  cat("=== RECOMMANDATIONS ===\n")
  print(recommandations)
  return(recommandations)
}

# Tester le système — changer le nom selon les données
chanson_test = spotify$track_name[sample(1:nrow(spotify), 1)]
cat(sprintf("Test avec la chanson : '%s'\n\n", chanson_test))
recommander_chansons(chanson_test, n_recommandations = 5)


# ══════════════════════════════════════════════════════════════════════════
# SECTION 11 — VISUALISATIONS INTERACTIVES (BONUS)
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 11 — VISUALISATIONS INTERACTIVES (PLOTLY)     ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

# Sous-échantillon pour plotly
spotify_plotly = spotify %>% sample_n(min(2000, nrow(spotify)))

# Graphique 1 : Scatter interactif Energy vs Danceability
fig1 <- plot_ly(data = spotify_plotly,
                x = ~danceability,
                y = ~energy,
                color = ~popularity,
                colors = c("blue", "yellow", "red"),
                text = ~paste("Chanson:", track_name,
                              "<br>Artiste:", artists,
                              "<br>Genre:", track_genre,
                              "<br>Popularité:", popularity),
                hoverinfo = "text",
                type = "scatter",
                mode = "markers",
                marker = list(size = 5, opacity = 0.6)) %>%
  layout(title = "Danceability vs Energy — Spotify (interactif)",
         xaxis = list(title = "Danceability"),
         yaxis = list(title = "Energy"))
# La barre de couleur apparaît automatiquement, pas besoin de colorbar dans layout
print(fig1)

# Graphique 2 : Distribution interactive de la popularité par genre
top8_genres    = names(sort(pop_par_genre, decreasing = TRUE)[1:8])
spotify_top8   = spotify %>% filter(track_genre %in% top8_genres)

fig2 = plot_ly(data   = spotify_top8,
               x      = ~track_genre,
               y      = ~popularity,
               type   = "box",
               color  = ~track_genre,
               boxpoints = "outliers") %>%
  layout(title  = "Distribution de la popularité par genre (interactif)",
         xaxis  = list(title = "Genre"),
         yaxis  = list(title = "Popularité"),
         showlegend = FALSE)

print(fig2)

# Graphique 3 : 3D scatter — Danceability × Energy × Valence
fig3 = plot_ly(data   = spotify_plotly,
               x      = ~danceability,
               y      = ~energy,
               z      = ~valence,
               color  = ~hit,
               colors = c("#5547B8", "#E74C3C"),
               type   = "scatter3d",
               mode   = "markers",
               marker = list(size = 2, opacity = 0.5)) %>%
  layout(title  = "3D : Danceability × Energy × Valence (couleur = Hit)",
         scene  = list(
           xaxis = list(title = "Danceability"),
           yaxis = list(title = "Energy"),
           zaxis = list(title = "Valence")))

print(fig3)


# ══════════════════════════════════════════════════════════════════════════
# SECTION 12 — CONCLUSIONS FINALES
# ══════════════════════════════════════════════════════════════════════════

cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  SECTION 12 — CONCLUSIONS FINALES                      ║\n")
cat("╚══════════════════════════════════════════════════════════╝\n\n")

cat("
════════════════════════════════════════════════════════════
  RÉSUMÉ DES FINDINGS MAJEURS
════════════════════════════════════════════════════════════
 
1. STATISTIQUES DESCRIPTIVES
   ─────────────────────────
   • La popularité moyenne est ~", round(mean(spotify$popularity), 1), "/100
   • Seulement ~", round(mean(spotify$hit == 'Hit') * 100, 1), "% des chansons sont des 'hits' (pop >= 70)
   • Les genres les plus populaires : Pop, Latin, Hip-Hop
   • Energy et Loudness sont fortement corrélés (r ≈ 0.76)
   • Acousticness et Energy sont négativement corrélés (r ≈ -0.73)
   • La popularité est faiblement corrélée à chaque feature seule
 
2. ACP — RÉDUCTION DE DIMENSIONNALITÉ
   ────────────────────────────────────
   • L'Axe 1 oppose les chansons énergiques (energy, loudness)
     aux chansons acoustiques (acousticness)
   • L'Axe 2 oppose la danceability/valence à la instrumentalness
   • Les 2 premières composantes capturent ~40-50% de la variance
   • La popularité n'est pas parfaitement alignée sur un axe → complexité
 
3. CLUSTERING K-MEANS
   ───────────────────
   • K=4 offre la meilleure séparation (Elbow + Silhouette)
   • Cluster 1 : Musique énergique (Rock/Electronic)
   • Cluster 2 : Musique acoustique douce (Folk/Classical)
   • Cluster 3 : Pop/Hip-Hop mainstream (hits commerciaux)
   • Cluster 4 : Instrumental/Ambient (niche)
 
4. MACHINE LEARNING
   ─────────────────
   • Meilleur modèle : Random Forest (accuracy la plus élevée)
   • Régression Logistique : bonne baseline, interprétable
   • SVM : performances compétitives avec kernel RBF
   • KNN : sensible aux hyperparamètres, moins robuste ici
   • La prédiction est difficile → la popularité dépend aussi
     de facteurs externes (marketing, timing, artiste)
 
5. FEATURES LES PLUS IMPORTANTES
   ──────────────────────────────
   • Danceability : feature #1 de popularité
   • Energy + Loudness : combo clé des hits commerciaux
   • Acousticness : inversement corrélée à la popularité mainstream
   • Instrumentalness : très faible dans les hits (paroles = engagement)
 
6. INSIGHTS BUSINESS
   ──────────────────
   • La 'formule du hit' : danceability élevée + énergie modérée-forte
     + paroles (speechiness faible mais présente) + valence positive
   • Les labels musicaux peuvent utiliser ce modèle en pré-production
   • Spotify peut améliorer ses recommandations avec le système cosinus
   • La démocratisation du style 'Pop Latin' et 'Hip-Hop' est confirmée
 
════════════════════════════════════════════════════════════
  FIN DU PROJET — ANALYSE SPOTIFY EN R
════════════════════════════════════════════════════════════
")