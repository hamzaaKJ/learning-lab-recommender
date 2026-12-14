from pathlib import Path

from .embeddings import Embeddings
from .embeddings_mmr import EmbeddingsMMR
from .hybrid_content_mmr import HybridContentMMR
from .legacy import LegacyContent
from .popular import Popular
from .semantic import encoder
from .tfidf import Tfidf
from .tfidf_mmr import TfidfMMR

FAMILIES = [
    {
        'id': 'content',
        'name': 'Basés sur le contenu',
        'description': 'Comparer les intérêts aux métadonnées des ressources.',
    },
    {
        'id': 'collaborative',
        'name': 'Collaboratifs',
        'description': 'Apprendre des interactions entre utilisateurs, ressources et prérequis.',
    },
    {
        'id': 'filtering',
        'name': 'Filtres et règles',
        'description': 'Sélectionner ou reclasser selon des contraintes pédagogiques et contextuelles.',
    },
    {
        'id': 'hybrid',
        'name': 'Hybrides',
        'description': 'Combiner contenu, collaboratif, sémantique ou règles pédagogiques.',
    },
    {
        'id': 'baselines',
        'name': 'Références',
        'description': 'Méthodes simples conservées pour comparaison.',
    },
]

MMR = {
    'lambda': {
        'default': 0.7,
        'min': 0,
        'max': 1,
        'label': 'λ MMR',
        'help': '1 privilégie la pertinence ; une valeur plus faible pénalise davantage la redondance.',
    },
    'candidate_pool': {
        'default': 50,
        'min': 1,
        'max': 200,
        'label': 'Candidats MMR',
        'help': 'MMR sélectionne dans les meilleurs candidats ; ce nombre doit être au moins égal à K.',
    },
}

TOP_K = {
    'top_k': {
        'default': 10,
        'min': 1,
        'max': 100,
        'label': 'Top K',
        'help': 'Nombre de ressources retournées après filtrage ou classement.',
    }
}


class _BaseRecommenderStub:
    """Stub léger compatible avec describe() en attendant l'implémentation dédiée."""

    def recommend(self, *args, **kwargs):
        raise NotImplementedError(f"{self.__class__.__name__}.recommend() n'est pas encore implémenté.")


# --- Content-based stubs ---
class BM25Recommender(_BaseRecommenderStub): pass
class TFIDFUserHistoryRecommender(_BaseRecommenderStub): pass
class KeywordTagOverlapRecommender(_BaseRecommenderStub): pass
class EmbeddingsCentroidRecommender(_BaseRecommenderStub): pass
class EmbeddingsMMRDiversityBoost(_BaseRecommenderStub): pass

# --- Collaborative filtering stubs ---
class UserKNNRecommender(_BaseRecommenderStub): pass
class ItemKNNRecommender(_BaseRecommenderStub): pass
class MatrixFactorizationSVDRecommender(_BaseRecommenderStub): pass
class ALSImplicitRecommender(_BaseRecommenderStub): pass
class BPRMFRecommender(_BaseRecommenderStub): pass
class SessionBasedRecommender(_BaseRecommenderStub): pass
class CoOccurrenceTransitionRecommender(_BaseRecommenderStub): pass

# --- Filtering & pedagogical rules stubs ---
class PrerequisiteGraphFilter(_BaseRecommenderStub): pass
class DifficultyProgressionFilter(_BaseRecommenderStub): pass
class DurationBudgetFilter(_BaseRecommenderStub): pass
class FormatDiversityRule(_BaseRecommenderStub): pass
class FreshnessRecencyBoost(_BaseRecommenderStub): pass
class MasteryGapPrioritizer(_BaseRecommenderStub): pass

# --- Hybrid stubs ---
class WeightedContentCollabHybrid(_BaseRecommenderStub): pass
class SwitchingColdStartHybrid(_BaseRecommenderStub): pass
class CascadeContentThenCollabHybrid(_BaseRecommenderStub): pass
class SemanticCollabMMRHybrid(_BaseRecommenderStub): pass
class PedagogicalRerankHybrid(_BaseRecommenderStub): pass

# --- Baseline stubs ---
class RandomBaseline(_BaseRecommenderStub): pass
class MostRecentResourceBaseline(_BaseRecommenderStub): pass
class TrendingInteractionsBaseline(_BaseRecommenderStub): pass


def entry(
    id_,
    name,
    algorithm,
    summary,
    steps,
    formula,
    limitations,
    parameters=None,
    semantic=False,
    family='content',
):
    return {
        'id': id_,
        'name': name,
        'algorithm': algorithm,
        'summary': summary,
        'steps': steps,
        'formula': formula,
        'limitations': limitations,
        'parameters': parameters or {},
        'semantic': semantic,
        'family': family,
        'version': '1.0.0',
    }


ENTRIES = [
    # =========================================================================
    # 1. BASÉS SUR LE CONTENU (content)
    # =========================================================================
    entry(
        'tfidf',
        'TF-IDF + cosinus',
        Tfidf(),
        'Une référence lexicale pondérant les mots distinctifs du catalogue.',
        [
            'Construire un texte par ressource : titre (deux fois), thème, mots-clés, description.',
            'Apprendre TF-IDF sur le catalogue actif : mots et bigrammes, normalisation L2.',
            'Transformer les intérêts déclarés avec le même vocabulaire.',
            'Trier par similarité cosinus, puis identifiant en cas d’égalité.',
        ],
        'score(u, i) = cosinus(TF-IDF(intérêts), TF-IDF(ressource))',
        [
            'Les synonymes sans mot commun restent difficiles.',
            'Profil vide ou vocabulaire sans recouvrement : repli explicite sur la popularité.',
        ],
        family='content',
    ),
    entry(
        'tfidf_mmr',
        'TF-IDF + MMR',
        TfidfMMR(),
        'Diversifier les meilleurs résultats lexicaux.',
        [
            'Calculer les scores TF-IDF.',
            'Retenir les meilleurs candidats.',
            'Choisir progressivement le contenu qui combine pertinence et faible similarité avec les contenus déjà sélectionnés.',
        ],
        'MMR(i) = λ × pertinence(i) − (1 − λ) × max(similarité(i, sélection))',
        [
            'MMR est un réordonnancement, pas un encodeur.',
            'Une diversité plus forte peut diminuer la pertinence.',
            'λ = 1 reproduit le classement de pertinence.',
        ],
        parameters=MMR,
        family='content',
    ),
    entry(
        'bm25_content',
        'BM25 (Okapi BM25)',
        BM25Recommender(),
        'Pondération lexicale saturée par la longueur des descriptions de ressources.',
        [
            'Tokeniser et normaliser les métadonnées des ressources et les mots-clés du profil.',
            'Calculer l’IDF de chaque terme et la longueur moyenne des documents.',
            'Scorer chaque ressource avec saturation de fréquence (k1) et normalisation de longueur (b).',
            'Trier par score BM25 décroissant.',
        ],
        'score(q, d) = Σ IDF(t) × [f(t, d) × (k1 + 1)] / [f(t, d) + k1 × (1 − b + b × |d|/avgdl)]',
        [
            'Sensible aux variations morphologiques sans lemmatisation ou stemming.',
            'Ne capture pas la sémantique latente sans expansion de requête.',
        ],
        parameters={
            'k1': {'default': 1.5, 'min': 0.5, 'max': 3.0, 'label': 'k1 saturation', 'help': 'Contrôle la saturation de la fréquence d’un terme.'},
            'b': {'default': 0.75, 'min': 0.0, 'max': 1.0, 'label': 'b longueur', 'help': '0 ignore la longueur du texte ; 1 applique une normalisation complète.'},
        },
        family='content',
    ),
    entry(
        'tfidf_history',
        'TF-IDF + historique utilisateur',
        TFIDFUserHistoryRecommender(),
        'Enrichir le profil lexical avec les ressources déjà consultées ou validées.',
        [
            'Construire le vecteur TF-IDF des intérêts déclarés.',
            'Agréger les vecteurs TF-IDF des ressources consommées avec un poids α.',
            'Calculer la similarité cosinus avec les ressources non encore consommées.',
        ],
        'profil(u) = normalize(TF-IDF(intérêts) + α × mean(TF-IDF(historique_u)))',
        [
            'Peut enfermer l’apprenant dans un sous-domaine étroit.',
            'Nécessite de filtrer les ressources déjà terminées.',
        ],
        parameters={
            'alpha': {'default': 0.6, 'min': 0.0, 'max': 1.0, 'label': 'Poids historique α', 'help': 'Pondère l’historique par rapport aux intérêts déclarés.'},
        },
        family='content',
    ),
    entry(
        'tag_overlap',
        'Chevauchement de tags et compétences',
        KeywordTagOverlapRecommender(),
        'Scorer les ressources selon la correspondance exacte des tags, compétences et niveaux.',
        [
            'Extraire l’ensemble des tags/compétences cibles de l’apprenant.',
            'Mesurer l’intersection pondérée avec les tags de chaque ressource.',
            'Normaliser par la taille de l’union ou du profil cible.',
        ],
        'score(u, i) = |Tags(u) ∩ Tags(i)| / sqrt(|Tags(u)| × |Tags(i)|)',
        [
            'Dépend fortement de la qualité et de l’homogénéité du tagging manuel.',
            'Ignore les termes proches non indexés avec le même tag.',
        ],
        family='content',
    ),
    entry(
        'embeddings',
        'Sentence Transformers + cosinus',
        Embeddings(),
        'Retrouver des ressources sémantiquement proches, même sans mots identiques.',
        [
            'Préparer le modèle multilingue sur le serveur.',
            'Encoder et mettre en cache les textes des ressources.',
            'Encoder localement les intérêts de l’utilisateur.',
            'Classer par cosinus positif entre vecteurs normalisés.',
        ],
        'score(u, i) = max(0, cosinus(embedding(intérêts), embedding(ressource)))',
        [
            'Premier téléchargement et chargement plus coûteux.',
            'Le modèle tronque les textes au nombre de tokens qu’il accepte.',
            'Les recommandations dépendent de la qualité des métadonnées.',
        ],
        semantic=True,
        family='content',
    ),
    entry(
        'embeddings_mmr',
        'Sentence Transformers + MMR',
        EmbeddingsMMR(),
        'Associer proximité sémantique et diversité.',
        [
            'Calculer les scores sémantiques.',
            'Retenir un ensemble de candidats.',
            'Appliquer MMR avec la similarité sémantique entre ressources.',
        ],
        'MMR(i) = λ × cosinus(profil, i) − (1 − λ) × max(cosinus(i, sélection))',
        [
            'Même modèle et mêmes limites que la variante embeddings.',
            'Une diversité sémantique ne garantit pas une progression pédagogique.',
        ],
        parameters=MMR,
        semantic=True,
        family='content',
    ),
    entry(
        'embeddings_centroid',
        'Centroïde sémantique multi-intérêts',
        EmbeddingsCentroidRecommender(),
        'Projeter plusieurs centres d’intérêt sémantiques pour éviter de diluer un thème précis.',
        [
            'Encoder chaque centre d’intérêt séparément.',
            'Calculer pour chaque ressource le maximum ou la moyenne pondérée des similarités.',
            'Classer les ressources selon ce score agrégé.',
        ],
        'score(u, i) = max_{c ∈ Intérêts(u)} cosinus(emb(c), emb(i))',
        [
            'Un intérêt très général peut dominer des sujets plus spécifiques.',
            'Coût d’encodage proportionnel au nombre de centres d’intérêt.',
        ],
        semantic=True,
        family='content',
    ),
    entry(
        'embeddings_mmr_boost',
        'Embeddings + MMR (exploration renforcée)',
        EmbeddingsMMRDiversityBoost(),
        'Variante MMR calibrée pour favoriser la découverte de sujets connexes.',
        [
            'Sélectionner les N meilleurs candidats sémantiques.',
            'Appliquer MMR avec un λ modéré pour pénaliser les doublons thématiques.',
        ],
        'MMR(i) = λ × sim_sem(u, i) − (1 − λ) × max_{j ∈ S} sim_sem(i, j)',
        [
            'Réduit la similarité moyenne du top-K au détriment du premier résultat.',
        ],
        parameters={
            'lambda': {'default': 0.5, 'min': 0, 'max': 1, 'label': 'λ MMR', 'help': 'Valeur par défaut plus basse pour favoriser la diversité.'},
            'candidate_pool': MMR['candidate_pool'],
        },
        semantic=True,
        family='content',
    ),

    # =========================================================================
    # 2. COLLABORATIFS (collaborative)
    # =========================================================================
    entry(
        'user_knn',
        'Filtrage collaboratif User-kNN',
        UserKNNRecommender(),
        'Recommander les ressources appréciées par des apprenants au profil d’interaction proche.',
        [
            'Construire la matrice utilisateur × ressource (clics, complétions, notes).',
            'Calculer la similarité cosinus entre l’utilisateur courant et les k voisins les plus proches.',
            'Agréger les scores des voisins pondérés par leur similarité.',
        ],
        'pred(u, i) = Σ_{v ∈ kNN(u)} sim(u, v) × r(v, i) / Σ_{v ∈ kNN(u)} |sim(u, v)|',
        [
            'Souffre de la rareté des interactions (sparsity) et du démarrage à froid (cold start).',
            'Peut être lent sur un grand nombre d’utilisateurs sans indexation.',
        ],
        parameters={
            'k_neighbors': {'default': 20, 'min': 1, 'max': 200, 'label': 'k voisins', 'help': 'Nombre d’utilisateurs similaires retenus.'},
            **TOP_K,
        },
        family='collaborative',
    ),
    entry(
        'item_knn',
        'Filtrage collaboratif Item-kNN',
        ItemKNNRecommender(),
        'Trouver des ressources similaires selon les habitudes conjointes des apprenants.',
        [
            'Construire la matrice d’interactions utilisateur × ressource.',
            'Calculer la similarité cosinus ajustée entre paires de ressources.',
            'Scorer les ressources non vues à partir de l’historique récent de l’utilisateur.',
        ],
        'pred(u, i) = Σ_{j ∈ Items(u)} sim(i, j) × r(u, j) / Σ_{j ∈ Items(u)} |sim(i, j)|',
        [
            'Moins volatile que User-kNN, mais sensible aux ressources très peu consommées.',
            'Ne prend pas en compte l’ordre chronologique des interactions.',
        ],
        parameters={
            'k_neighbors': {'default': 20, 'min': 1, 'max': 200, 'label': 'k voisins items', 'help': 'Nombre de ressources voisines considérées.'},
            **TOP_K,
        },
        family='collaborative',
    ),
    entry(
        'svd_mf',
        'Factorisation matricielle (SVD)',
        MatrixFactorizationSVDRecommender(),
        'Décomposer la matrice d’interactions en facteurs latents utilisateurs et ressources.',
        [
            'Représenter chaque utilisateur et chaque ressource par un vecteur latent de dimension k.',
            'Apprendre les facteurs latents par descente de gradient régularisée sur les interactions observées.',
            'Estimer le score de chaque ressource candidate par produit scalaire.',
        ],
        'pred(u, i) = μ + b_u + b_i + p_u · q_i',
        [
            'Les facteurs latents sont peu interprétables pédagogiquement.',
            'Requiert un réentraînement périodique pour intégrer les nouvelles ressources.',
        ],
        parameters={
            'n_factors': {'default': 32, 'min': 4, 'max': 256, 'label': 'Facteurs latents', 'help': 'Dimension de l’espace latent.'},
            'reg': {'default': 0.02, 'min': 0.0, 'max': 1.0, 'label': 'Régularisation', 'help': 'Pénalité L2 pour limiter le surapprentissage.'},
        },
        family='collaborative',
    ),
    entry(
        'als_implicit',
        'ALS explicite / implicite',
        ALSImplicitRecommender(),
        'Optimisation alternée des moindres carrés adaptée aux signaux implicites (vues, temps passé).',
        [
            'Convertir les interactions (clics, complétion) en préférence binaire et niveau de confiance.',
            'Alterner l’optimisation des vecteurs utilisateurs et des vecteurs ressources.',
            'Classer les ressources selon leur score de préférence prédit.',
        ],
        'conf(u, i) = 1 + α × c(u, i) ; min Σ conf(u, i) × (p(u, i) − x_u^T y_i)² + λ(||X||² + ||Y||²)',
        [
            'Nécessite une calibration du paramètre de confiance α selon les événements loggés.',
            'Moins adapté aux utilisateurs sans aucun historique.',
        ],
        parameters={
            'factors': {'default': 32, 'min': 4, 'max': 256, 'label': 'Facteurs ALS', 'help': 'Taille des vecteurs latents.'},
            'alpha': {'default': 40.0, 'min': 1.0, 'max': 200.0, 'label': 'Confiance α', 'help': 'Multiplicateur des signaux implicites.'},
        },
        family='collaborative',
    ),
    entry(
        'bpr_mf',
        'BPR-MF (classement par paires)',
        BPRMFRecommender(),
        'Optimiser directement l’ordre de classement entre ressources vues et non vues.',
        [
            'Échantillonner des triplets (utilisateur, ressource vue, ressource non vue).',
            'Maximiser la différence de score entre ressource positive et ressource négative via sigmoïde.',
            'Trier les ressources candidates par score latent décroissant.',
        ],
        'max Σ log σ(x_{u,i} − x_{u,j}) − λ_Θ ||Θ||²',
        [
            'L’échantillonnage des négatifs influence fortement la convergence.',
            'Ne garantit pas la diversité sans post-traitement.',
        ],
        parameters={
            'factors': {'default': 32, 'min': 4, 'max': 256, 'label': 'Facteurs BPR', 'help': 'Dimension des représentations latentes.'},
            'learning_rate': {'default': 0.01, 'min': 0.0001, 'max': 0.1, 'label': 'Taux d’apprentissage', 'help': 'Pas de mise à jour SGD.'},
        },
        family='collaborative',
    ),
    entry(
        'session_based',
        'Recommandation séquentielle / session',
        SessionBasedRecommender(),
        'Prédire la prochaine ressource à partir de la séquence récente d’interactions.',
        [
            'Extraire les dernières ressources consultées dans la session active.',
            'Pondérer les transitions récentes plus fortement que les anciennes.',
            'Scorer les ressources suivantes probables.',
        ],
        'score(next = i | S_t) = Σ_{k=1..m} w_k × sim_seq(s_{t-k+1}, i)',
        [
            'Peu pertinent si la session est très courte ou bruitée.',
            'Dépend de la granularité du découpage de session.',
        ],
        parameters={
            'window_size': {'default': 5, 'min': 1, 'max': 20, 'label': 'Fenêtre session', 'help': 'Nombre d’interactions récentes prises en compte.'},
        },
        family='collaborative',
    ),
    entry(
        'co_occurrence',
        'Co-occurrence et transitions',
        CoOccurrenceTransitionRecommender(),
        'Identifier les ressources fréquemment consultées ensemble ou l’une après l’autre.',
        [
            'Compter les paires ou transitions (ressource A -> ressource B) sur l’historique global.',
            'Normaliser par la popularité de la ressource source pour éviter le biais populaire.',
            'Agréger les scores pour les ressources liées à l’historique de l’utilisateur.',
        ],
        'lift(A → B) = P(B | A) / P(B)',
        [
            'Les petites co-occurrences peuvent produire des scores bruités sans lissage.',
            'Ne remplace pas une logique de prérequis pédagogique.',
        ],
        parameters={
            'smoothing': {'default': 5.0, 'min': 0.0, 'max': 50.0, 'label': 'Lissage', 'help': 'Réduit le poids des paires rares.'},
        },
        family='collaborative',
    ),

    # =========================================================================
    # 3. FILTRES ET RÈGLES (filtering)
    # =========================================================================
    entry(
        'prereq_filter',
        'Filtre de prérequis pédagogiques',
        PrerequisiteGraphFilter(),
        'Exclure ou pénaliser les ressources dont les prérequis ne sont pas encore maîtrisés.',
        [
            'Identifier les modules ou compétences déjà validés par l’apprenant.',
            'Vérifier pour chaque ressource candidate si ses prérequis sont satisfaits.',
            'Filtrer les ressources bloquées ou appliquer une pénalité explicite.',
        ],
        'eligible(u, i) = (Prérequis(i) ⊆ Maîtrisé(u))',
        [
            'Nécessite un graphe de prérequis maintenu à jour.',
            'Un graphe trop strict peut restreindre le choix sur un petit catalogue.',
        ],
        parameters={
            'strict_mode': {'default': 1, 'min': 0, 'max': 1, 'label': 'Mode strict (1/0)', 'help': '1 exclut les ressources non éligibles ; 0 applique une pénalité.'},
        },
        family='filtering',
    ),
    entry(
        'difficulty_progression',
        'Progression de difficulté (ZPD)',
        DifficultyProgressionFilter(),
        'Cibler un niveau de difficulté légèrement supérieur au niveau actuel de l’apprenant.',
        [
            'Estimer le niveau courant de l’apprenant (débutant, intermédiaire, avancé).',
            'Mesurer l’écart entre la difficulté de la ressource et le niveau cible.',
            'Privilégier les ressources dans la zone de progression souhaitée.',
        ],
        'score_diff(u, i) = −|difficulté(i) − (niveau(u) + delta_cible)|',
        [
            'L’échelle de difficulté des ressources peut être subjective.',
            'Nécessite une estimation fiable du niveau de l’apprenant.',
        ],
        parameters={
            'delta_level': {'default': 0.5, 'min': -2.0, 'max': 2.0, 'label': 'Écart cible', 'help': 'Décalage souhaité par rapport au niveau actuel.'},
        },
        family='filtering',
    ),
    entry(
        'duration_budget',
        'Filtre par budget de temps disponible',
        DurationBudgetFilter(),
        'Sélectionner des ressources compatibles avec le temps disponible de l’apprenant.',
        [
            'Récupérer la durée estimée de chaque ressource (minutes).',
            'Filtrer ou pénaliser les contenus dépassant le budget temps imparti.',
            'Optionnellement optimiser l’enchaînement pour maximiser la couverture du temps.',
        ],
        'valide(i) ⇔ durée(i) ≤ budget_minutes',
        [
            'La durée réelle de lecture ou d’exercice varie selon l’apprenant.',
            'Les ressources sans durée renseignée nécessitent une valeur par défaut.',
        ],
        parameters={
            'max_minutes': {'default': 30, 'min': 5, 'max': 480, 'label': 'Budget (min)', 'help': 'Durée maximale souhaitée par recommandation.'},
        },
        family='filtering',
    ),
    entry(
        'format_diversity_rule',
        'Règle d’alternance de formats',
        FormatDiversityRule(),
        'Éviter d’enchaîner uniquement un seul format (vidéo, article, TP, quiz).',
        [
            'Identifier le format pédagogique de chaque ressource candidate.',
            'Comparer au format des dernières ressources consultées ou sélectionnées.',
            'Appliquer un bonus aux formats sous-représentés ou complémentaires.',
        ],
        'score_fmt(i) = score_base(i) + bonus_format × (1 − freq_récente(format(i)))',
        [
            'Peut écarter une série structurée si tous les épisodes partagent le même format.',
        ],
        parameters={
            'bonus_weight': {'default': 0.2, 'min': 0.0, 'max': 1.0, 'label': 'Bonus format', 'help': 'Poids accordé à la variété des formats.'},
        },
        family='filtering',
    ),
    entry(
        'freshness_boost',
        'Boost de fraîcheur / nouveauté',
        FreshnessRecencyBoost(),
        'Mettre en avant les ressources récemment ajoutées ou mises à jour.',
        [
            'Calculer l’ancienneté de chaque ressource en jours depuis sa publication ou mise à jour.',
            'Appliquer une décroissance exponentielle selon la demi-vie choisie.',
            'Combiner avec le score de base ou trier les nouveautés pertinentes.',
        ],
        'boost(i) = exp(−age_jours(i) / demi_vie_jours)',
        [
            'Peut favoriser des contenus récents mais moins éprouvés pédagogiquement.',
        ],
        parameters={
            'half_life_days': {'default': 30, 'min': 1, 'max': 365, 'label': 'Demi-vie (jours)', 'help': 'Vitesse de décroissance du boost de nouveauté.'},
        },
        family='filtering',
    ),
    entry(
        'mastery_gap',
        'Priorisation des lacunes de maîtrise',
        MasteryGapPrioritizer(),
        'Cibler les compétences où le score de maîtrise de l’apprenant est le plus faible.',
        [
            'Lire le niveau de maîtrise estimé par compétence ou chapitre.',
            'Calculer l’écart entre le seuil cible et la maîtrise actuelle.',
            'Prioriser les ressources couvrant les compétences les plus déficitaires.',
        ],
        'gap(u, c) = max(0, seuil_maîtrise − maîtrise(u, c))',
        [
            'Suppose un mapping clair entre ressources et compétences évaluées.',
        ],
        parameters={
            'mastery_threshold': {'default': 0.8, 'min': 0.1, 'max': 1.0, 'label': 'Seuil maîtrise', 'help': 'Niveau de maîtrise visé avant passage à la suite.'},
        },
        family='filtering',
    ),

    # =========================================================================
    # 4. HYBRIDES (hybrid)
    # =========================================================================
    entry(
        'hybrid_content_mmr',
        'TF-IDF + embeddings + MMR',
        HybridContentMMR(),
        'Fusionner les représentations lexicales et sémantiques avant diversification.',
        [
            'Calculer les scores lexicaux et sémantiques entre 0 et 1.',
            'Combiner les scores avec le poids α.',
            'Combiner de la même façon les similarités entre contenus.',
            'Appliquer MMR sur les meilleurs candidats de la fusion.',
        ],
        'pertinence = α × TF-IDF + (1 − α) × embeddings ; puis MMR',
        [
            'Cette hybridation reste basée sur le contenu : aucun filtrage collaboratif.',
            'Les cosinus ne sont pas des probabilités calibrées.',
            'Les poids doivent être évalués sur un jeu de validation.',
        ],
        parameters={
            **MMR,
            'alpha': {
                'default': 0.5,
                'min': 0,
                'max': 1,
                'label': 'α lexical',
                'help': '1 = lexical uniquement ; 0 = sémantique uniquement. La variante utilise le modèle sémantique dans les deux cas.',
            },
        },
        semantic=True,
        family='hybrid',
    ),
    entry(
        'hybrid_weighted_cf',
        'Hybride pondéré Contenu + Collaboratif',
        WeightedContentCollabHybrid(),
        'Combiner linéairement le score de similarité contenu et le score collaboratif normalisé.',
        [
            'Normaliser les scores contenu et collaboratif sur une échelle comparable.',
            'Calculer une moyenne pondérée contrôlée par le paramètre α.',
            'Trier les ressources candidates par score hybride.',
        ],
        'score(u, i) = α × score_contenu(u, i) + (1 − α) × score_collab(u, i)',
        [
            'Nécessite une normalisation soignée des deux échelles de scores.',
        ],
        parameters={
            'alpha': {'default': 0.5, 'min': 0.0, 'max': 1.0, 'label': 'Poids contenu α', 'help': '1 = contenu pur ; 0 = collaboratif pur.'},
            **TOP_K,
        },
        semantic=True,
        family='hybrid',
    ),
    entry(
        'hybrid_switching_cold_start',
        'Hybride commutatif (cold-start)',
        SwitchingColdStartHybrid(),
        'Utiliser le contenu ou la popularité quand l’historique est faible, puis basculer vers le collaboratif.',
        [
            'Compter le nombre d’interactions enregistrées pour l’utilisateur.',
            'Si le nombre est inférieur au seuil, utiliser le score contenu/popularité.',
            'Sinon, utiliser le modèle collaboratif ou hybride.',
        ],
        'score(u, i) = score_froid(u, i) si |H_u| < min_interactions sinon score_chaud(u, i)',
        [
            'La transition au seuil peut provoquer un changement brusque des recommandations.',
        ],
        parameters={
            'min_interactions': {'default': 5, 'min': 1, 'max': 50, 'label': 'Seuil interactions', 'help': 'Nombre minimal d’interactions pour activer le mode chaud.'},
        },
        family='hybrid',
    ),
    entry(
        'hybrid_cascade',
        'Hybride en cascade (filtrage puis classement)',
        CascadeContentThenCollabHybrid(),
        'Présélectionner un ensemble pertinent par contenu puis affiner le classement par signal collaboratif.',
        [
            'Calculer la pertinence contenu pour toutes les ressources actives.',
            'Conserver les N meilleurs candidats.',
            'Reclasser ces candidats avec le score collaboratif ou d’engagement.',
        ],
        'Top-K = rerank_collab(top_N_contenu(u))',
        [
            'Une ressource ignorée lors de la première étape ne pourra pas être récupérée ensuite.',
        ],
        parameters={
            'top_n_candidates': {'default': 100, 'min': 10, 'max': 500, 'label': 'Candidats étape 1', 'help': 'Taille du sous-ensemble retenu par le filtre contenu.'},
            **TOP_K,
        },
        family='hybrid',
    ),
    entry(
        'hybrid_semantic_collab_mmr',
        'Sémantique + Collaboratif + MMR',
        SemanticCollabMMRHybrid(),
        'Fusionner similarité sémantique et signaux collaboratifs puis diversifier avec MMR.',
        [
            'Calculer la proximité sémantique et le score collaboratif.',
            'Fusionner les deux signaux avec le paramètre α.',
            'Appliquer MMR pour limiter la redondance dans la liste finale.',
        ],
        'score_pert(i) = α × sim_sem(u, i) + (1 − α) × score_cf(u, i) ; puis MMR',
        [
            'Cumule les dépendances du modèle sémantique et des données d’interaction.',
        ],
        parameters={
            **MMR,
            'alpha': {'default': 0.5, 'min': 0.0, 'max': 1.0, 'label': 'α sémantique', 'help': 'Pondère la similarité sémantique face au collaboratif.'},
        },
        semantic=True,
        family='hybrid',
    ),
    entry(
        'hybrid_pedagogical_rerank',
        'Hybride avec réordonnancement pédagogique',
        PedagogicalRerankHybrid(),
        'Ajuster un score de pertinence de base avec des pénalités/bonus de prérequis et difficulté.',
        [
            'Calculer le score de pertinence initial (contenu ou hybride).',
            'Appliquer les contraintes de prérequis et d’écart de difficulté.',
            'Trier les ressources selon le score pédagogique final.',
        ],
        'score_final(u, i) = score_base(u, i) − pénalité_prérequis(u, i) − β × écart_difficulté(u, i)',
        [
            'Les coefficients de pénalité doivent être ajustés selon la pédagogie visée.',
        ],
        parameters={
            'beta_difficulty': {'default': 0.25, 'min': 0.0, 'max': 2.0, 'label': 'Poids difficulté β', 'help': 'Intensité de la pénalité liée à l’écart de niveau.'},
            **TOP_K,
        },
        family='hybrid',
    ),

    # =========================================================================
    # 5. RÉFÉRENCES / BASELINES (baselines)
    # =========================================================================
    entry(
        'popular',
        'Popularité',
        Popular(),
        'Nombre d’utilisateurs distincts ayant interagi.',
        [
            'Compter les utilisateurs distincts par ressource active.',
            'Trier par ce nombre, puis identifiant.',
        ],
        'score(i) = nombre d’utilisateurs distincts',
        [
            'Non personnalisé ; les administrateurs de test sont compris.',
        ],
        family='baselines',
    ),
    entry(
        'content',
        'Similarité lexicale historique',
        LegacyContent(),
        'Référence Jaccard conservée pour compatibilité avec les premières versions.',
        [
            'Comparer les ensembles de mots du profil et de chaque ressource.',
        ],
        'Jaccard(A, B) = |A ∩ B| / |A ∪ B|',
        [
            'Pas de pondération TF-IDF ni de compréhension sémantique.',
        ],
        family='baselines',
    ),
    entry(
        'random_baseline',
        'Aléatoire reproductible',
        RandomBaseline(),
        'Tirage aléatoire contrôlé par graine pour servir de borne basse d’évaluation.',
        [
            'Filtrer les ressources éligibles du catalogue actif.',
            'Appliquer un mélange pseudo-aléatoire déterministe avec seed.',
            'Retourner les K premières ressources.',
        ],
        'score(i) = uniform_seed(seed, i)',
        [
            'Aucune pertinence ni personnalisation ; sert uniquement de référence minimale.',
        ],
        parameters={
            'seed': {'default': 42, 'min': 0, 'max': 999999, 'label': 'Graine (seed)', 'help': 'Assure la reproductibilité du tirage aléatoire.'},
            **TOP_K,
        },
        family='baselines',
    ),
    entry(
        'most_recent',
        'Plus récentes (nouveautés brutes)',
        MostRecentResourceBaseline(),
        'Classer les ressources par date de création décroissante sans personnalisation.',
        [
            'Lire la date de publication ou d’ajout de chaque ressource.',
            'Trier de la plus récente à la plus ancienne.',
        ],
        'score(i) = timestamp_creation(i)',
        [
            'Ignore les besoins et le niveau de l’apprenant.',
        ],
        parameters=TOP_K,
        family='baselines',
    ),
    entry(
        'trending_recent',
        'Tendances récentes',
        TrendingInteractionsBaseline(),
        'Compter les interactions récentes sur une fenêtre glissante de jours.',
        [
            'Filtrer les interactions appartenant à la fenêtre temporelle récente.',
            'Agréger le volume d’interactions par ressource.',
            'Trier par volume décroissant.',
        ],
        'score(i) = count(interactions_i dans [t - fenêtre, t])',
        [
            'Sensible aux pics ponctuels (ex. un TP ou une séance précise).',
        ],
        parameters={
            'window_days': {'default': 7, 'min': 1, 'max': 90, 'label': 'Fenêtre (jours)', 'help': 'Nombre de jours pris en compte pour la tendance.'},
            **TOP_K,
        },
        family='baselines',
    ),
]

REGISTRY = {row['id']: row for row in ENTRIES}


def describe(row, include_source=False):
    result = {k: v for k, v in row.items() if k != 'algorithm'}
    state = encoder.status()
    result['available'] = not row['semantic'] or state['state'] == 'ready'
    result['model_status'] = state if row['semantic'] else None
    if include_source:
        own_file = row['algorithm'].__class__.__module__.rsplit('.', 1)[-1] + '.py'
        companions = ['base.py']
        if row['id'] in ('tfidf', 'tfidf_mmr', 'hybrid_content_mmr'):
            companions.append('text_features.py')
        if 'lambda' in row['parameters']:
            companions.append('mmr.py')
        if row['semantic']:
            companions.append('semantic.py')
        companions.append('popular.py')
        # Only files derived from this fixed registry are readable. No client paths.
        root = Path(__file__).resolve().parent
        result['sources'] = [
            {'path': 'app/recommenders/' + filename, 'content': (root / filename).read_text()}
            for filename in dict.fromkeys([own_file, *companions])
            if (root / filename).exists()
        ]
    return result