# Règle de pondération des horizons, fixée AVANT toute mesure de classement (21/12/2026)

Les deux revues du tour 5 se contredisent (A : poids égaux ; B : w_h = 1/sqrt(h)).
Règle, décidée sans avoir regardé l'effet des poids sur le classement :

1. Mesure faite UNIQUEMENT sur des données d'entraînement : B4b ajusté sur les trajets
   arrivés avant le 31 juillet, évalué sur un échantillon par navire en août.
   Le test public / privé n'intervient pas dans le choix.
2. S = part de la norme au carré (somme sur h de d_h^2, moyennée sur navires et scénarios)
   portée par +16 h et +24 h.
3. Si S <= 75 % : poids égaux (ES en km, tel quel).
   Si S > 75 % : parmi {1/sqrt(h), 1/s_h (s_h = erreur RMS du modèle statique B0 sur le train)},
   prendre celle dont la plus grande part d'horizon (même mesure, même bloc d'août) est la plus petite.
4. Quelle que soit la règle retenue, publier dans le kit : ES non pondéré, ES court (1, 2, 4 h),
   ES long (8, 16, 24 h), ES par horizon, et le classement des baselines sous chaque variante.
