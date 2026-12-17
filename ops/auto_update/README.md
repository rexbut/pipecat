# Auto-mise à jour d'EverHome, avec garde-fous

Le bot peut demander une amélioration de son propre code. Un agent sur le PC la fait
écrire par Claude Code, la vérifie, et ne la déploie qu'après ta validation à la voix.

## Le circuit

1. **Sur un satellite**, tu demandes une nouvelle capacité. Le bot la transmet avec
   `demander_amelioration`. Elle est rangée dans `/data/improvements.json`, sur le volume
   de pipecat.
2. **L'agent du PC** (`agent.py`, toutes les 5 minutes) la prend en charge :
   - il crée une branche `auto/<id>` dans un worktree, sous `D:\remi.butet\EverHome\pipecat\auto-update\` ;
   - Claude Code y écrit le changement. Il peut seulement lire et modifier des fichiers :
     ni commandes, ni web, ni serveurs MCP ;
   - l'agent vérifie le changement lui-même (voir les garde-fous plus bas), puis pousse
     la branche. Rien n'est déployé à cette étape.
3. **Un satellite annonce** que l'amélioration est prête, avec son résumé. Tu dis
   « valide l'amélioration a1 » (`valider_amelioration`) ou tu la refuses.
4. **Seulement après ta validation**, l'agent :
   - fusionne la branche dans `main` et pose le tag de version suivant ;
   - attend que GitHub Actions construise l'image ;
   - pointe Argo CD sur cette version et met à jour `pi-kube/argocd/pipecat.yaml` ;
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
- Le journal est dans `auto-update\agent.log`, et la réponse complète de Claude Code dans
  `auto-update\<id>.claude.txt`.

## Mise en route (une fois)

1. Connecte Claude Code sur ce PC : dans un terminal, lance le `claude.exe` de
   `%APPDATA%\Claude\claude-code\<version>\<id>\`, puis tape `/login`.
2. Teste une passe, qui ne fait que lire : `uv run python agent.py --dry-run`
3. Planifie l'agent toutes les 5 minutes, avec le Planificateur de tâches :

```powershell
schtasks /Create /TN "EverHome auto-update" /SC MINUTE /MO 5 /TR "uv run --no-project python D:\remi.butet\EverHome\pipecat\pipecat-quickstart\ops\auto_update\agent.py"
```
