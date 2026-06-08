JUNIOR NGOKO JIPMO
M2 IA
NEXA DIGITAL SCHOOL


# CV Parser Service

Service hybride d'extraction et de structuration de données de CV.

L'application reçoit un fichier PDF ou DOCX, en extrait le texte brut, puis génère un profil candidat normalisé au format JSON.

## Modes d'exécution

### Mode Local (100% Souverain)

Exploite un LLM léger (Qwen2.5-Instruct au format GGUF via `llama-cpp-python`).

* Traitement entièrement local
* Aucune donnée transmise à un service externe
* Pipeline d'anonymisation désactivé pour maximiser les performances

### Limites du Mode Local

Le mode local repose sur les modèles Qwen exécutés via `llama-cpp-python`. Bien qu'il garantisse une souveraineté totale des données, les performances restent fortement dépendantes des ressources matérielles disponibles.

Lors de nos tests :

* Les modèles légers (1.5B) offrent des temps de réponse acceptables mais produisent des résultats parfois incomplets ou moins fiables sur des CV complexes.
* Les résultats réellement satisfaisants et proches d'un niveau de production sont obtenus à partir du modèle **Qwen 7B Instruct**.
* En contrepartie, l'inférence sur CPU nécessite généralement **entre 4 et 5 minutes par CV**, ce qui dégrade fortement l'expérience utilisateur et limite le débit de traitement.

Face à ce compromis entre précision et temps de réponse, nous avons introduit un mode Cloud basé sur Gemini afin d'obtenir des extractions plus rapides tout en conservant un niveau élevé de qualité et de fiabilité.

### Mode Cloud (Optimisé)

Communique avec Google Gemini 1.5 Flash.

Pour garantir une confidentialité maximale :

* Les données sensibles (PII) sont anonymisées localement via SpaCy et expressions régulières avant l'envoi.
* Les identités réelles sont automatiquement réinjectées après génération du JSON structuré.
* Les temps de traitement sont significativement réduits par rapport à l'inférence locale, tout en maintenant une excellente qualité d'extraction.


---

# Architecture & Répertoires

```text
cv-parser/
├── app/
│   ├── main.py          # Point d'entrée FastAPI
│   ├── config.py        # Configuration via Pydantic Settings
│   ├── schemas.py       # Modèles Pydantic
│   ├── worker.py        # Configuration Celery
│   ├── model.py         # Singleton Llama.cpp
│   ├── routers/
│   │   ├── cv.py
│   │   └── system.py
│   ├── services/
│   │   ├── cv_service.py
│   │   ├── gemini_service.py
│   │   └── anonymizer.py
│   └── utils/
│       └── document.py
├── models/
└── docker-compose.yml
```

## Description des composants

| Fichier             | Description                   |
| ------------------- | ----------------------------- |
| `main.py`           | Point d'entrée FastAPI        |
| `config.py`         | Paramètres globaux            |
| `schemas.py`        | Contrats d'entrée/sortie      |
| `worker.py`         | Orchestration Celery          |
| `model.py`          | Chargement du modèle local    |
| `cv_service.py`     | Logique métier principale     |
| `gemini_service.py` | Appels Google Gemini          |
| `anonymizer.py`     | Masquage/restauration des PII |
| `document.py`       | Extraction PDF/DOCX           |

---

# Endpoints API

| Méthode | Route            | Description           | Authentification |
| ------- | ---------------- | --------------------- | ---------------- |
| POST    | `/parse`         | Traitement synchrone  | X-API-Key        |
| POST    | `/jobs/file`     | Traitement asynchrone | X-API-Key        |
| GET     | `/jobs/{job_id}` | Statut d'un job       | X-API-Key        |
| GET     | `/health`        | Vérification d'état   | Publique         |
| GET     | `/docs`          | Swagger UI            | Publique         |

---

# Téléchargement du Modèle Local

## Via le script automatisé

```bash
chmod +x download_model.sh

# Modèle 1.5B (~1 Go)
./download_model.sh

# Modèle 7B (~4.5 Go)
./download_model.sh 7b
```

## Téléchargement manuel

Sous Windows, téléchargez le modèle GGUF et placez-le dans :

```text
models/
```

Modèle recommandé :

```text
Qwen2.5-1.5B-Instruct-GGUF (Q4_K_M)
```
#### URL de téléchargement: 
https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf?download=true

---

# Lancement Global — Docker Compose

## 1. Configuration

Le fichier .env est fourni pour cette exercise sur github.


## 2. Démarrage

```bash
docker compose up -d --build
```

API disponible sur :

```text
http://localhost:9082
```

---

# Lancement — Environnement Virtuel (sans Docker)
Si vous préférez exécuter l'application nativement sur votre machine hôte sous Windows, suivez les étapes suivantes depuis un terminal **PowerShell** (lancé en mode Administrateur).

## 1. Dépendances système requises (Windows)

Le moteur d'inférence locale (`llama-cpp-python`) nécessite des outils de compilation pour optimiser l'utilisation du CPU sous Windows, ainsi que le serveur Redis.

**Redis pour Windows** : Téléchargez et installez le fichier `.msi` depuis le dépôt communautaire [Redis pour Windows (GitHub)](https://github.com/tporadowski/redis/releases).

## 2. Initialisation de l'environnement Python

Positionnez-vous à la racine du projet puis exécutez les commandes suivantes pour autoriser, créer et activer l'environnement virtuel :

```powershell
# Autorise l'exécution des scripts dans la session actuelle
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process


python -m venv .venv


.\.venv\Scripts\Activate.ps1

Installer ensuite les autres dépendances :

```bash
pip install -r requirements.txt
```

Télécharger le modèle SpaCy requis pour le mode Gemini :

```bash
python -m spacy download fr_core_news_sm
```

## 4. Configuration locale

Le fichier .env est fourni pour cette exercise sur github.


## 5. Démarrage des services

### Terminal 1 — Redis

```bash
redis-server --daemonize yes
```

### Terminal 2 — Worker Celery

```bash
source .venv/bin/activate

celery -A app.worker.celery_app worker \
    --loglevel=info \
    --concurrency=1 \
    --pool=solo \
    --queues=cv_parse_jobs
```

Attendre le message :

```text
Model loaded and ready. Worker accepting jobs.
```

### Terminal 3 — API FastAPI

```bash
source .venv/bin/activate

uvicorn app.main:app \
    --host 0.0.0.0 \
    --port 8080 \
    --log-level info
```

L'API locale sera accessible sur :

```text
http://localhost:8080
```

> Pour les tests locaux, remplacez partout le port Docker `9082` par `8080`.

---

# Guide de Validation et de Test

## Alternative A — Swagger UI

Accéder à :

```text
http://localhost:9082/docs
```

Ou :

```text
http://localhost:8080/docs
```

Étapes :

1. Cliquer sur **Authorize**
2. Saisir la valeur de `CV_PARSER_API_SECRET_KEY`
3. Ouvrir `POST /parse`
4. Cliquer sur **Try it out**
5. Charger un CV
6. Exécuter la requête

Le JSON structuré est retourné immédiatement.

---

## Alternative B — Traitement Asynchrone avec Webhook

```bash
curl -X POST http://localhost:9082/jobs/file \
  -H "X-API-Key: votre_super_cle_secrete_ici" \
  -F "file=@/chemin/vers/votre_cv.pdf" \
  -F "webhook_url=https://webhook.site/votre-id"
```

Réponse :

```json
{
  "job_id": "d4ac23a5-ff77-49a3-8d39-00a59bd0a488",
  "status": "queued",
  "queued_at": "2026-06-08T01:50:00Z"
}
```

---

## Alternative C — Polling par ID

```bash
curl http://localhost:9082/jobs/d4ac23a5-ff77-49a3-8d39-00a59bd0a488 \
  -H "X-API-Key: votre_super_cle_secrete_ici"
```

Pendant le traitement :

```json
{
  "job_id": "d4ac23a5-ff77-49a3-8d39-00a59bd0a488",
  "status": "processing",
  "celery_state": "STARTED",
  "data": null,
  "error": null,
  "processed_at": null
}
```

Une fois terminé :

```json
{
  "job_id": "d4ac23a5-ff77-49a3-8d39-00a59bd0a488",
  "status": "success",
  "celery_state": "SUCCESS",
  "data": {
    "detected_headline": "Data Engineer / Développeur Fullstack",
    "detected_skills": [
      "Python",
      "Spring Boot",
      "AWS",
      "Docker"
    ],
    "confidence_score": 0.95
  }
}
```

---

# Commandes de Maintenance Docker

## Consulter les logs du Worker

```bash
docker compose logs -f worker
```

## Redémarrer l'API et le Worker

```bash
docker compose restart api worker
```

## Arrêter l'ensemble des services

```bash
docker compose down
```
