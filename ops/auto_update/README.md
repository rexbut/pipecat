# Auto-mise à jour d'EverHome, avec garde-fous

Le bot peut demander une amélioration de son propre code. Un agent sur pi-kube la fait
écrire par Claude Code, la vérifie, et ne la déploie qu'après ta validation à la voix.

## Le circuit

1. **Sur un satellite**, tu demandes une nouvelle capacité. Le bot la transmet avec
   `demander_amelioration`. Elle est rangée dans `/data/improvements.json`, sur le volume
   de pipecat.
2. **L'agent** (`agent.py`, toutes les 30 secondes, sur pi-kube) la prend en charge :
   - il crée une branche `auto/<id>` dans un worktree ;
   - Claude Code y écrit le changement. Il peut seulement lire et modifier des fichiers :
     ni commandes, ni web, ni serveurs MCP ;
   - l'agent vérifie le changement lui-même (voir les garde-fous plus bas), puis pousse
     la branche. Rien n'est déployé à cette étape.
3. **Un satellite annonce** que l'amélioration est prête, avec son résumé. Tu dis
   « valide l'amélioration a1 » (`valider_amelioration`) ou tu la refuses.
4. **Seulement après ta validation**, l'agent :
   - fusionne la branche dans `main` et pose le tag de version suivant ;
   - attend que GitHub Actions construise l'image ;
   - pointe Argo CD sur cette version (et met à jour `pi-kube/argocd/pipecat.yaml` quand il tourne sur le PC) ;
   - surveille le nouveau pod. S'il n'est pas prêt et stable, l'agent remet la version
     précédente et annule le commit sur `main`. Le satellite annonce le résultat.

## Garde-fous

- Claude Code est lancé avec `--allowedTools Read,Edit,Write,Glob,Grep` et
  `--strict-mcp-config` : pas de shell, pas de web, pas d'écriture hors de son worktree.
- **Fichiers autorisés :** uniquement des `.py` de `server/` et de `server/tests/`, plus
  `server/Dockerfile`.
- **Taille :** au plus 600 lignes de diff.
- **Code interdit :** pas de `subprocess`, `os.system`, `eval`, `exec`, `pickle`, ni de
  clé secrète.
- **Dockerfile :** chaque nouveau module doit y être copié.
- **Vérifications :** compilation, import de `bot.py`, construction de tous les outils
  (`*_TOOLS`), tests de `server/tests/`.
- **Déploiement :** seulement si tu as validé à la voix. Le bot n'a pas le droit de
  valider de lui-même.
- **Retour arrière automatique** si le nouveau pod ne démarre pas.
- Le journal : `kubectl -n pipecat logs deploy/everhome-agent`.

## Où il tourne

**Sur pi-kube** (mode normal) : le pod `everhome-agent`, dans le namespace `pipecat`, sur
pi-kube02. Il monte le volume de pipecat, clone le dépôt au démarrage et fait une passe
toutes les 30 secondes.
- **Image :** `ghcr.io/rexbut/pipecat:agent-<version>`, construite par `.github/workflows/docker.yml`
  pour chaque tag, par-dessus l'image pipecat de la même version.
- **Chart :** `everhome-agent` du dépôt `charts`.
- **Application Argo CD :** `pi-kube/argocd/everhome-agent.yaml`.

**Droits du pod :**
- lire les pods de `pipecat` ;
- lire et modifier l'application Argo CD `pipecat`, et elle seule ;
- une clé de déploiement GitHub, en écriture sur ce seul dépôt ;
- un jeton Claude Code.

**Secrets, à créer une fois dans `pipecat` :**
- `everhome-agent-ssh` (clé `id_ed25519`) : la clé privée de la clé de déploiement GitHub ;
- `everhome-agent-claude` (clé `token`) : le jeton donné par `claude setup-token`.

**Sur le PC** (dépannage) : `uv run python agent.py` fait une passe, avec `--dry-run` pour
seulement lire. Il passe par WSL pour git et par `kubectl exec` pour les fichiers. Ne le
lance pas pendant que le pod tourne.
