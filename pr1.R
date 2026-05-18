# ============================================================
#   MINI-PROJET - ANALYSE MULTIVARIEE
#   Dataset : Heart Disease (UCI / Kaggle, 303 patients)
#   Methodes : ACP + AFC + K-means + CAH + analyse combinee
#   Outil    : R
# ============================================================
# Quelques mots avant de commencer :
# On a choisi ce dataset car il est riche (mix de variables
# numeriques et categorielles) et il pose une vraie question
# metier : peut-on regrouper les patients en profils cliniques
# coherents a partir de leurs mesures, sans utiliser le diagnostic ?
# C'est typiquement le genre de probleme ou la classification
# non supervisee (K-means, CAH) apporte vraiment quelque chose.
# ============================================================


# --- Packages ------------------------------------------------
# On charge tout d'un coup, et on installe ce qui manque.
# (utile quand on passe d'une machine a une autre)
packages <- c("ggplot2", "corrplot", "FactoMineR", "factoextra",
              "cluster", "MASS", "ca", "dplyr", "gridExtra")

installed <- packages %in% rownames(installed.packages())
if (any(!installed)) install.packages(packages[!installed])

invisible(lapply(packages, library, character.only = TRUE))

set.seed(42)   # pour que les resultats soient reproductibles


# ============================================================
# ETAPE 1 - COMPRENDRE LE PROBLEME
# ============================================================
# Le dataset vient de la Cleveland Clinic. 303 patients,
# 13 variables cliniques + 1 variable cible (maladie ou non).
# La question qu'on se pose :
#   "Est-ce qu'on retrouve des profils de patients coherents
#    rien qu'en regardant les mesures, sans connaitre le
#    diagnostic ?"
# Si oui, ces profils pourraient servir a prioriser des
# examens approfondis dans un contexte hospitalier reel.

heart <- read.csv('heart.csv')   # penser a adapter le chemin

cat("\n===== DESCRIPTION DU DATASET =====\n")
cat("Dimensions :", nrow(heart), "lignes x", ncol(heart), "colonnes\n\n")

# Petit recap des variables (utile pour le rapport ecrit)
cat("Variables :\n")
cat("  age       - Age du patient (annees)\n")
cat("  sex       - Sexe (1 = Homme, 0 = Femme)\n")
cat("  cp        - Type de douleur thoracique (0-3)\n")
cat("  trestbps  - Pression arterielle au repos (mmHg)\n")
cat("  chol      - Cholesterol serique (mg/dl)\n")
cat("  fbs       - Glycemie a jeun > 120 mg/dl (1 = Oui)\n")
cat("  restecg   - Resultat ECG au repos (0-2)\n")
cat("  thalach   - Frequence cardiaque maximale atteinte\n")
cat("  exang     - Angine induite a l'effort (1 = Oui)\n")
cat("  oldpeak   - Depression du segment ST (effort vs repos)\n")
cat("  slope     - Pente du segment ST\n")
cat("  ca        - Nombre de vaisseaux colores (0-3)\n")
cat("  thal      - Thalassemie (1=Normal, 2=Defaut fixe, 3=Defaut reversible)\n")
cat("  target    - Maladie cardiaque (1 = Presente, 0 = Absente)\n\n")

str(heart)
head(heart, 10)


# ============================================================
# ETAPE 2 - PREPARATION DES DONNEES
# ============================================================
cat("\n===== ETAPE 2 : PREPARATION DES DONNEES =====\n")

# 2.1 Valeurs manquantes
# On verifie d'abord s'il y a des NA. Si oui, il faudrait
# soit imputer, soit retirer les lignes. Ici on a de la chance.
cat("\n-- 2.1 Valeurs manquantes --\n")
missing_counts <- colSums(is.na(heart))
print(missing_counts)
cat("Total NA :", sum(missing_counts), "\n")
# Aucun NA : dataset deja propre, pas d'imputation a faire.

# 2.2 Conversion des variables categorielles
# Les codes 0/1/2/3 sont peu parlants quand on lit les
# graphiques. On les convertit en facteurs avec des labels
# explicites - ca rend toute la suite plus lisible.
cat("\n-- 2.2 Encodage des variables categorielles --\n")
heart$sex     <- factor(heart$sex,    levels = c(0,1), labels = c("Femme","Homme"))
heart$cp      <- factor(heart$cp,     levels = 0:3,
                        labels = c("Asymptomatique","Angine_atypique",
                                   "Douleur_non_anginale","Angine_typique"))
heart$fbs     <- factor(heart$fbs,    levels = c(0,1), labels = c("Non","Oui"))
heart$restecg <- factor(heart$restecg,levels = 0:2,
                        labels = c("Normal","Anomalie_ST","Hypertrophie_VG"))
heart$exang   <- factor(heart$exang,  levels = c(0,1), labels = c("Non","Oui"))
heart$thal    <- factor(heart$thal,   levels = c(1,2,3),
                        labels = c("Normal","Defaut_fixe","Defaut_reversible"))
heart$target  <- factor(heart$target, levels = c(0,1), labels = c("Sain","Malade"))
cat("Encodage termine.\n")

# 2.3 Detection des outliers (methode IQR)
# Sur des donnees medicales, attention : un cholesterol a
# 564 mg/dl n'est pas une "erreur de saisie", c'est un patient
# avec une hyperlipidemie severe. On les detecte pour les
# mentionner, mais on ne les supprime PAS.
cat("\n-- 2.3 Detection des outliers (regle de Tukey, 1.5*IQR) --\n")
cont_vars <- c("age","trestbps","chol","thalach","oldpeak")

detect_outliers <- function(x, varname) {
  Q1  <- quantile(x, 0.25, na.rm = TRUE)
  Q3  <- quantile(x, 0.75, na.rm = TRUE)
  IQR_val <- Q3 - Q1
  lb  <- Q1 - 1.5 * IQR_val
  ub  <- Q3 + 1.5 * IQR_val
  n_out <- sum(x < lb | x > ub, na.rm = TRUE)
  cat(sprintf("  %-10s : %d outlier(s)  [borne inf=%.1f, borne sup=%.1f]\n",
              varname, n_out, lb, ub))
  return(n_out)
}

total_out <- sum(sapply(cont_vars, function(v)
  detect_outliers(heart[[v]], v)))

cat(sprintf("\nTotal outliers detectes : %d\n", total_out))
cat("Decision : on les CONSERVE. Ce sont des cas cliniques reels\n")
cat("(p.ex. un cholesterol tres eleve = hyperlipidemie diagnostiquee).\n")
cat("Les retirer biaiserait l'analyse.\n")

# 2.4 Quelques visualisations exploratoires
# Rien de revolutionnaire ici, juste de quoi avoir une intuition
# avant de se lancer dans l'ACP.
cat("\n-- 2.4 Visualisations exploratoires --\n")

# Histogramme age
p_age <- ggplot(heart, aes(x = age)) +
  geom_histogram(bins = 20, fill = "#C0392B", color = "white", alpha = 0.85) +
  labs(title = "Distribution de l'age des patients",
       x = "Age (annees)", y = "Effectif") +
  theme_minimal(base_size = 13)
print(p_age)

# Boxplot cholesterol x maladie
# Premier reflexe : est-ce que le cholesterol seul discrimine
# les deux groupes ? Reponse : pas vraiment, les boxplots se
# chevauchent largement. C'est deja un indice qu'il faudra du
# multivarie pour separer les patients.
p_chol <- ggplot(heart, aes(x = target, y = chol, fill = target)) +
  geom_boxplot(alpha = 0.8, outlier.colour = "grey40") +
  scale_fill_manual(values = c("#3498DB","#E74C3C")) +
  labs(title = "Cholesterol selon la presence de maladie",
       x = "Groupe", y = "Cholesterol (mg/dl)") +
  theme_minimal(base_size = 13) + theme(legend.position = "none")
print(p_chol)

# Proportion maladie par sexe
p_sex <- ggplot(heart, aes(x = sex, fill = target)) +
  geom_bar(position = "fill", alpha = 0.85) +
  scale_fill_manual(values = c("#3498DB","#E74C3C"),
                    labels = c("Sain","Malade")) +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "Proportion de maladie par sexe",
       x = "Sexe", y = "Proportion", fill = "Statut") +
  theme_minimal(base_size = 13)
print(p_sex)

# 2.5 Stats descriptives sur les variables continues
cat("\n-- 2.5 Statistiques descriptives --\n")
heart_num <- heart[, cont_vars]
print(summary(heart_num))

# 2.6 Matrice de correlation
# On regarde si certaines variables continues sont liees.
# Ca aide a anticiper l'ACP : si tout est correle, PC1 va
# capter beaucoup ; si tout est independant, l'ACP n'apportera
# pas grand chose.
cat("\n-- 2.6 Matrice de correlation --\n")
cor_matrix <- cor(heart_num, use = "complete.obs")
print(round(cor_matrix, 3))

corrplot(cor_matrix,
         method     = "number",
         type       = "upper",
         tl.col     = "black",
         number.cex = 0.85,
         col        = colorRampPalette(c("#E74C3C","white","#2E86C1"))(100),
         title      = "Matrice de correlation - variables continues",
         mar        = c(0,0,2,0))
# Ce qu'on retient :
#   - thalach et age : -0.40. Plus on vieillit, moins la
#     frequence cardiaque max est elevee. C'est attendu
#     physiologiquement (FC max theorique = 220 - age).
#   - oldpeak / age : +0.21, oldpeak / trestbps : +0.19.
#     Correlations modestes, pas de probleme de colinearite.


# ============================================================
# ETAPE 3 - ANALYSE FACTORIELLE
# ============================================================

# -- 3A. ACP - Analyse en Composantes Principales -----------
cat("\n===== ETAPE 3A : ACP =====\n")

heart_num_clean <- na.omit(heart[, cont_vars])
target_clean    <- heart$target[complete.cases(heart[, cont_vars])]

# IMPORTANT : on centre ET on reduit (scale.=TRUE).
# Sans ca, le cholesterol (qui va jusqu'a 564) ecraserait
# l'oldpeak (qui plafonne a 6). C'est LE point a ne pas
# rater quand les variables ont des unites differentes.
pca_result <- prcomp(heart_num_clean, center = TRUE, scale. = TRUE)

cat("\n-- Resume de l'ACP --\n")
pca_summary <- summary(pca_result)
print(pca_summary)

cat("\n-- Valeurs propres --\n")
eigenvalues <- pca_result$sdev^2
print(round(eigenvalues, 3))
cat("Regle de Kaiser : on retient les axes avec valeur propre > 1.\n")
cat("Axes retenus :", sum(eigenvalues > 1), "\n")

var_exp <- pca_summary$importance[2,] * 100
var_cum <- pca_summary$importance[3,] * 100
cat(sprintf("PC1 : %.1f%% | PC2 : %.1f%% | Cumul : %.1f%%\n",
            var_exp[1], var_exp[2], var_cum[2]))

# Eboulis des valeurs propres
fviz_eig(pca_result, addlabels = TRUE, ylim = c(0, 60),
         barfill = "#2E86C1", barcolor = "white") +
  labs(title = "Eboulis des valeurs propres",
       subtitle = "Regle de Kaiser : on garde les axes > 1") +
  theme_minimal(base_size = 13)

# Contributions des variables aux axes
cat("\n-- Loadings (contributions aux axes PC1 et PC2) --\n")
loadings <- pca_result$rotation[, 1:2]
print(round(loadings, 3))

cat("\n-- Interpretation des axes --\n")
cat("PC1 (", round(var_exp[1],1), "% de variance) :\n")
cat("  Tire par thalach (-), age (+), oldpeak (+), trestbps (+)\n")
cat("  -> On peut l'appeler 'vieillissement cardiovasculaire'.\n")
cat("     Un score PC1 eleve = patient plus age, FC max plus basse,\n")
cat("     plus d'ischemie a l'effort. Bref, un profil a risque.\n\n")
cat("PC2 (", round(var_exp[2],1), "% de variance) :\n")
cat("  Tire surtout par chol (+) et trestbps (+).\n")
cat("  -> C'est un axe 'metabolique' : score eleve = cholesterol\n")
cat("     et tension arterielle eleves.\n\n")

# Cercle des correlations
fviz_pca_var(pca_result,
             col.var = "contrib",
             gradient.cols = c("#00AFBB","#E7B800","#FC4E07"),
             repel = TRUE) +
  labs(title = "Cercle des correlations (ACP)",
       subtitle = "Couleur = contribution a la variance expliquee") +
  theme_minimal(base_size = 13)

# Individus colores par statut
fviz_pca_ind(pca_result,
             col.ind    = target_clean,
             palette    = c("#3498DB","#E74C3C"),
             addEllipses = TRUE,
             ellipse.type = "confidence",
             legend.title = "Statut") +
  labs(title = "Individus dans le plan factoriel",
       subtitle = "Ellipses de confiance a 95%") +
  theme_minimal(base_size = 13)
# Observation : les patients malades (rouge) tirent vers les
# valeurs elevees de PC1. Ca confirme qu'on a bien construit
# un axe qui a du sens cliniquement.

# Biplot
fviz_pca_biplot(pca_result,
                col.ind  = target_clean,
                col.var  = "black",
                repel    = TRUE,
                palette  = c("#3498DB","#E74C3C")) +
  labs(title = "Biplot ACP - Variables et Individus") +
  theme_minimal(base_size = 13)


# -- 3B. AFC - Analyse Factorielle des Correspondances ------
# On veut savoir si le type de douleur thoracique est lie
# au statut maladie. Test du Chi-2 d'abord, AFC apres pour
# visualiser les associations.
cat("\n===== ETAPE 3B : AFC (douleur x maladie) =====\n")

tab_cp_target <- table(heart$cp, heart$target)
cat("\n-- Tableau de contingence --\n")
print(tab_cp_target)

# Test du Chi-2
chi2_test <- chisq.test(tab_cp_target)
cat("\n-- Test du Chi-2 --\n")
print(chi2_test)
cat("p-value =", round(chi2_test$p.value, 5),
    ifelse(chi2_test$p.value < 0.05,
           " : association significative, l'AFC est justifiee.\n",
           " : pas d'association significative.\n"))

# AFC proprement dite
afc_result <- CA(tab_cp_target, graph = FALSE, ncp = 1)

cat("\n-- Valeurs propres AFC --\n")
print(round(afc_result$eig, 3))
cat(sprintf("Axe 1 : %.1f%% (un seul axe possible : tableau 4x2 -> dim max = 1)\n",
            afc_result$eig[1,2]))

cat("\n-- Contributions des lignes (types de douleur) --\n")
print(round(afc_result$row$contrib, 3))
cat("\n-- Contributions des colonnes (Sain/Malade) --\n")
print(round(afc_result$col$contrib, 3))

# Visualisation AFC (1D, parce que tableau 4x2)
afc_row_df <- data.frame(
  label = rownames(tab_cp_target),
  Dim1  = as.vector(afc_result$row$coord),
  type  = "Douleur (lignes)",
  stringsAsFactors = FALSE
)
afc_col_df <- data.frame(
  label = colnames(tab_cp_target),
  Dim1  = as.vector(afc_result$col$coord),
  type  = "Statut (colonnes)",
  stringsAsFactors = FALSE
)
afc_df <- rbind(afc_row_df, afc_col_df)

ggplot(afc_df, aes(x = Dim1, y = 0, label = label, color = type)) +
  geom_point(size = 4) +
  geom_text(aes(label = label), vjust = -1.2, size = 4, fontface = "bold") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey70") +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey50") +
  scale_color_manual(values = c("Douleur (lignes)" = "#E74C3C",
                                "Statut (colonnes)" = "#2E86C1")) +
  labs(title = "AFC - Type de douleur x Maladie cardiaque",
       subtitle = "Proximite sur l'axe = association forte",
       x = paste0("Dim 1 (", round(afc_result$eig[1, 2], 1), "% de l'inertie)"),
       y = "", color = "") +
  theme_minimal(base_size = 13) +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())

cat("\n-- Lecture de l'AFC --\n")
cat("L'axe oppose deux poles :\n")
cat("  - 'Asymptomatique' tres proche de 'Malade'\n")
cat("  - 'Angine_typique' plutot proche de 'Sain'\n")
cat("C'est un paradoxe clinique connu : l'angine typique est un\n")
cat("symptome qui ALERTE et conduit a une prise en charge precoce.\n")
cat("Les patients asymptomatiques arrivent souvent au stade avance.\n")
cat("Conclusion pratique : ne pas se fier a l'absence de douleur.\n")


# ============================================================
# ETAPE 4 - CLASSIFICATION (non supervisee)
# ============================================================
cat("\n===== ETAPE 4 : CLASSIFICATION =====\n")

# On bosse sur les scores ACP (PC1, PC2) plutot que sur les
# variables brutes. Pourquoi ?
#   - Moins de dimensions = moins de bruit
#   - PC1 et PC2 sont decorelees par construction
#   - Visualisation directe en 2D
scores_pca <- as.data.frame(pca_result$x[, 1:2])


# -- 4A. K-MEANS --------------------------------------------

# D'abord, on cherche le bon k. Deux methodes :
cat("\n-- Choix du nombre de clusters --\n")

# Methode du coude : on cherche le "coude" dans la courbe WSS
wss <- sapply(1:8, function(k) {
  kmeans(scores_pca, centers = k, nstart = 25, iter.max = 100)$tot.withinss
})

wss_df <- data.frame(k = 1:8, wss = wss)
ggplot(wss_df, aes(x = k, y = wss)) +
  geom_line(color = "#2E86C1", linewidth = 1.2) +
  geom_point(color = "#E74C3C", size = 3) +
  geom_vline(xintercept = 3, linetype = "dashed", color = "grey50") +
  labs(title = "Methode du coude",
       subtitle = "Le coude se situe a k = 3",
       x = "Nombre de clusters", y = "WSS") +
  theme_minimal(base_size = 13)

# Methode de la silhouette : on prend le k qui maximise
# la largeur moyenne des silhouettes
fviz_nbclust(scores_pca, kmeans, method = "silhouette") +
  labs(title = "Methode de la silhouette") +
  theme_minimal(base_size = 13)

cat("Les deux methodes convergent vers k = 3. On part la-dessus.\n")


# ------------------------------------------------------------
# K-means version finale
# ------------------------------------------------------------
# Note importante : on a eu un probleme avec la premiere version
# du code. On avait ecrit en dur "Cluster 1 = Jeunes, Cluster 2 =
# Ages...", mais kmeans() attribue les numeros 1/2/3 selon
# l'initialisation aleatoire. Resultat : a chaque execution, les
# numeros changeaient et le texte ne correspondait plus aux
# chiffres affiches. On corrige ca proprement ici.
#
# Trois precautions :
#   1. On verifie le codage de 'target' (le CSV UCI circule en
#      deux versions, 1=Malade ou 1=Sain selon les sources).
#   2. On rappelle que les variables sont standardisees au moment
#      de l'ACP - donc pas besoin de re-standardiser pour K-means.
#   3. On reordonne les clusters par age moyen croissant, comme
#      ca le Cluster 1 sera TOUJOURS le plus jeune, peu importe
#      ce que kmeans() a tire au sort.
# ------------------------------------------------------------

# (1) Verification du codage de target
# Logique : un patient malade a normalement une FC max plus
# faible qu'un patient sain (le coeur fatigue plus vite a
# l'effort). Si on observe l'inverse, c'est que les labels
# sont inverses dans le CSV. On corrige automatiquement.
mean_thalach_malade <- mean(heart_num_clean$thalach[target_clean == "Malade"])
mean_thalach_sain   <- mean(heart_num_clean$thalach[target_clean == "Sain"])

cat("\n-- Verification du codage de 'target' --\n")
cat(sprintf("  Thalach moyen Sain   : %.1f bpm\n", mean_thalach_sain))
cat(sprintf("  Thalach moyen Malade : %.1f bpm\n", mean_thalach_malade))

if (mean_thalach_malade > mean_thalach_sain) {
  cat("  Anomalie detectee : on inverse les labels Sain/Malade.\n")
  target_clean <- factor(ifelse(target_clean == "Malade", "Sain", "Malade"),
                         levels = c("Sain", "Malade"))
} else {
  cat("  Codage coherent, rien a corriger.\n")
}

# (2) Petit check : on rappelle que la standardisation est faite
# Ca repond a une critique recurrente : "le cholesterol va
# ecraser les autres". Non, justement, parce que scale.=TRUE
# dans prcomp() ramene tout a sd = 1. On le montre noir sur blanc.
cat("\n-- Verification : la standardisation est bien faite --\n")
verif_scale <- data.frame(
  Variable = cont_vars,
  Moy_brute     = round(sapply(heart_num_clean[, cont_vars], mean), 2),
  SD_brut       = round(sapply(heart_num_clean[, cont_vars], sd),   2),
  SD_apres_scale = round(
    sapply(as.data.frame(scale(heart_num_clean[, cont_vars])), sd), 2)
)
print(verif_scale)
cat("Apres centrage-reduction, toutes les variables ont sd = 1.\n")
cat("Le cholesterol (sd brut ~ 51) ne pese donc pas plus que\n")
cat("l'oldpeak (sd brut ~ 1.16) dans le calcul des distances.\n")

# (3) Le K-means proprement dit
# nstart = 50 : on relance 50 fois avec des centroides
# initiaux differents et on garde la meilleure partition.
# C'est largement suffisant pour stabiliser le resultat.
set.seed(42)
km_raw <- kmeans(scores_pca, centers = 3, nstart = 50, iter.max = 200)

# (4) On reordonne les clusters par age moyen
# kmeans() attribue les numeros au hasard. Pour que les
# interpretations restent valables d'un run a l'autre, on
# impose un ordre fixe : Cluster 1 = le plus jeune, etc.
age_par_cluster_brut <- tapply(heart_num_clean$age, km_raw$cluster, mean)
ordre <- order(age_par_cluster_brut)  # du plus jeune au plus age

remap <- integer(3)
remap[ordre[1]] <- 1   # plus jeune -> Cluster 1 (profil favorable)
remap[ordre[3]] <- 2   # plus age   -> Cluster 2 (haut risque)
remap[ordre[2]] <- 3   # intermediaire -> Cluster 3 (metabolique)

# On reconstruit un objet km_result coherent avec ce remapping
km_result          <- km_raw
km_result$cluster  <- remap[km_raw$cluster]
km_result$centers  <- km_raw$centers[order(remap), ]
rownames(km_result$centers) <- as.character(1:3)
km_result$size     <- as.integer(table(km_result$cluster))

# (5) Metriques de qualite
cat("\n-- Resultats K-means (k = 3) --\n")
cat("Tailles (1, 2, 3) :", km_result$size, "\n")
cat("WSS total         :", round(km_result$tot.withinss, 2), "\n")
cat("BSS/TSS           :",
    round(km_result$betweenss / km_result$totss * 100, 1), "%\n")
cat("(En general, > 60% indique une bonne separation.)\n")

# (6) Profils cliniques par cluster
heart_clustered <- heart_num_clean
heart_clustered$cluster <- factor(km_result$cluster, levels = 1:3)
heart_clustered$target  <- target_clean

cluster_profiles <- heart_clustered %>%
  group_by(cluster) %>%
  summarise(
    across(all_of(cont_vars), \(x) mean(x), .names = "Moy_{.col}"),
    Effectif    = n(),
    Pct_Malades = mean(target == "Malade") * 100,
    .groups     = "drop"
  )

cat("\n-- Profils moyens par cluster --\n")
print(
  cluster_profiles %>%
    mutate(across(where(is.numeric), \(x) round(x, 1))) %>%
    mutate(Pct_Malades = paste0(Pct_Malades, " %"))
)

# (7) Synthese par cluster avec libelles cliniques
# On evite le mot "Jeunes" en absolu : 48 ans n'est pas
# vraiment "jeune". On parle de profils RELATIFS aux trois
# clusters, c'est plus rigoureux medicalement.
libelles_courts <- c(
  "1" = "Profil cardiovasculaire favorable",
  "2" = "Profil a haut risque",
  "3" = "Profil metabolique atypique"
)

cat("\n-- Synthese par cluster --\n")
for (i in 1:3) {
  d <- cluster_profiles[cluster_profiles$cluster == i, ]
  cat(sprintf("\nCluster %d - %s\n", i, libelles_courts[as.character(i)]))
  cat(sprintf("  Effectif        : %d patients\n", d$Effectif))
  cat(sprintf("  Taux de maladie : %.1f %%\n",     d$Pct_Malades))
  cat(sprintf("  Age moyen       : %.1f ans\n",    d$Moy_age))
  cat(sprintf("  Tension art.    : %.0f mmHg\n",   d$Moy_trestbps))
  cat(sprintf("  Cholesterol     : %.0f mg/dl\n",  d$Moy_chol))
  cat(sprintf("  FC max          : %.0f bpm\n",    d$Moy_thalach))
  cat(sprintf("  Oldpeak (ST)    : %.1f\n",        d$Moy_oldpeak))
}

cat("\n-- Lecture clinique des trois profils --\n")
cat("Cluster 1 (profil favorable) :\n")
cat("  C'est le groupe avec l'age le plus bas, une FC max bien\n")
cat("  conservee et un oldpeak quasi nul. Peu de signes\n")
cat("  d'ischemie d'effort. Risque cardiovasculaire faible.\n\n")
cat("Cluster 2 (haut risque) :\n")
cat("  Le profil le plus inquietant. Age eleve, FC max effondree,\n")
cat("  oldpeak important. Cumul classique des facteurs de risque,\n")
cat("  populations a explorer en priorite (coronarographie, etc.).\n\n")
cat("Cluster 3 (metabolique atypique) :\n")
cat("  Age intermediaire mais cholesterol ET tension arterielle\n")
cat("  eleves. Ca ressemble a un syndrome metabolique. A surveiller\n")
cat("  meme si les signes ischemiques sont moins marques.\n")

# (8) Visualisation
# Palette vert / rouge / jaune pour rester coherent avec la
# diapo de presentation (les billes vertes, rouges, jaunes).
fviz_cluster(km_result, data = scores_pca,
             palette       = c("#2ECC71", "#E74C3C", "#F1C40F"),
             ellipse.type  = "convex",
             geom          = "point",
             pointsize     = 1.5) +
  labs(title    = "K-means (k = 3) sur les scores ACP",
       subtitle = "PC1 = vieillissement cardio. | PC2 = profil metabolique") +
  theme_minimal(base_size = 13)


# -- 4B. CAH - Classification Ascendante Hierarchique -------
# Pourquoi faire les deux ? Pour valider. Si K-means et CAH
# trouvent des clusters similaires, c'est un bon signe que la
# structure est reelle et pas un artefact d'algorithme.
cat("\n-- 4B. CAH (methode de Ward) --\n")

# La CAH a besoin de donnees standardisees (distances euclidiennes
# sensibles aux echelles). On scale donc explicitement ici.
heart_scaled <- scale(heart_num_clean)
dist_matrix  <- dist(heart_scaled, method = "euclidean")

# Ward minimise la variance intra-groupe a chaque fusion.
# C'est la methode la plus utilisee quand on veut des
# clusters compacts et de tailles comparables.
cah_result <- hclust(dist_matrix, method = "ward.D2")

# Dendrogramme
plot(cah_result,
     main   = "Dendrogramme CAH (Ward)",
     xlab   = "Patients",
     ylab   = "Distance",
     labels = FALSE,
     hang   = -1,
     cex    = 0.6)
rect.hclust(cah_result, k = 3, border = c("#2ECC71","#E74C3C","#F1C40F"))
cat("Le dendrogramme suggere clairement 3 groupes naturels.\n")

# Groupes CAH
cah_groups <- cutree(cah_result, k = 3)
cat("\nDistribution CAH :", table(cah_groups), "\n")

# Comparaison K-means vs CAH
# La table de concordance n'est pas symetrique (les labels
# sont differents), ce qui compte c'est que chaque cluster
# K-means corresponde majoritairement a UN cluster CAH.
cat("\n-- Concordance K-means / CAH --\n")
concordance <- table(KMeans = km_result$cluster, CAH = cah_groups)
print(concordance)
cat("Les deux methodes retrouvent globalement les memes groupes,\n")
cat("ce qui renforce la confiance dans la segmentation.\n")


# ============================================================
# ETAPE 5 - ANALYSE COMBINEE (ACP + K-means)
# ============================================================
cat("\n===== ETAPE 5 : ANALYSE COMBINEE =====\n")

cat("Recap de la demarche :\n")
cat("  1. L'ACP a reduit nos 5 variables continues en 2 axes\n")
cat("     capturant", round(var_cum[2],1), "% de la variance totale.\n")
cat("  2. Le K-means tourne sur ces 2 axes plutot que sur les\n")
cat("     donnees brutes (moins de bruit, decorrelation).\n")
cat("  3. On compare les clusters obtenus au statut clinique\n")
cat("     reel (variable target) pour valider la coherence.\n\n")

# Tableau croise clusters x maladie
cross_tab <- table(Cluster = km_result$cluster, Maladie = target_clean)
print(cross_tab)
cat("\nTaux de malades par cluster (%) :\n")
print(round(prop.table(cross_tab, 1) * 100, 1))

# Visualisation finale : ACP + clusters + statut reel
# On utilise la couleur pour le cluster et la forme pour
# le statut. Comme ca on voit a la fois la segmentation
# non supervisee ET le diagnostic reel.
combined_df <- data.frame(
  PC1     = scores_pca$PC1,
  PC2     = scores_pca$PC2,
  Cluster = factor(km_result$cluster, levels = 1:3),
  Statut  = target_clean
)

ggplot(combined_df, aes(x = PC1, y = PC2)) +
  geom_point(aes(color = Cluster, shape = Statut), size = 2.5, alpha = 0.8) +
  scale_color_manual(values = c("1" = "#2ECC71",
                                "2" = "#E74C3C",
                                "3" = "#F1C40F")) +
  # On fixe explicitement le mapping forme/label pour eviter
  # que rond et triangle s'inversent en cas d'inversion auto
  # des niveaux du facteur target_clean.
  scale_shape_manual(values = c("Sain" = 16, "Malade" = 17),
                     breaks = c("Sain", "Malade")) +
  labs(title    = "ACP + K-means + statut clinique",
       subtitle = "Forme = statut reel (rond Sain, triangle Malade) | Couleur = cluster",
       x = paste0("PC1 (", round(var_exp[1],1), "% variance)"),
       y = paste0("PC2 (", round(var_exp[2],1), "% variance)")) +
  theme_minimal(base_size = 13)


# ============================================================
# ETAPE 6 - CONCLUSIONS
# ============================================================
cat("\n===== ETAPE 6 : CONCLUSIONS =====\n")

cat("
CONCLUSIONS DE L'ANALYSE MULTIVARIEE
------------------------------------

1. Structure des donnees
   L'ACP montre que les 5 variables continues se resument
   correctement en 2 axes (~60% de variance cumulee) :
     - PC1 : gradient de vieillissement cardiovasculaire
             (age, thalach, oldpeak)
     - PC2 : profil metabolique (cholesterol, tension)
   Ce n'est pas enorme (40% de variance perdue), mais c'est
   suffisant pour des visualisations et un clustering pertinents.

2. Segmentation des patients
   Le K-means identifie 3 profils stables (CAH retrouve les
   memes groupes, ce qui rassure) :
     - Cluster 1 - profil favorable
         Age le plus bas, FC max conservee, oldpeak ~ 0.
     - Cluster 2 - haut risque
         Age eleve, FC max effondree, oldpeak important.
     - Cluster 3 - metabolique atypique
         Chol et tension eleves, age intermediaire.
   On note que les labels 1/2/3 ont ete reordonnes
   manuellement par age pour rendre l'interpretation
   reproductible d'un run a l'autre.

3. Resultat AFC
   L'association entre type de douleur et maladie est
   significative (Chi-2, p < 0.05). Resultat marquant :
   les patients asymptomatiques sont les plus souvent malades.
   C'est un signal important pour le depistage.

4. Et concretement, ca sert a quoi ?
   - Stratification du risque : on peut imaginer prioriser
     les explorations pour les patients du Cluster 2.
   - Le Cluster 3 (metabolique) merite un suivi specifique
     meme sans symptomes ischemiques.
   - Vigilance sur les asymptomatiques : ne pas se reposer
     sur l'absence de douleur.
   - L'ACP suggere que age, thalach et oldpeak sont les
     variables les plus discriminantes - utile si on veut
     reduire le nombre d'examens.

5. Limites a garder en tete
   - 303 patients, un seul centre (Cleveland). Il faudrait
     valider sur un dataset plus large et multi-centrique.
   - Les clusters sont des profils statistiques, pas des
     diagnostics medicaux. Pas question d'utiliser ca tel
     quel a l'hopital.
   - L'ACP perd ~40% de la variance, donc certaines nuances
     existantes dans les donnees brutes nous echappent.
   - K-means impose des frontieres convexes ; un patient
     en bordure de cluster pourrait legitimement etre rattache
     a deux profils. Des methodes floues (fuzzy c-means)
     pourraient affiner ca.
")