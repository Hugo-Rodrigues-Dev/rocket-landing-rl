#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export ROCKET_IMAGE="${1:?Missing image name}"
export ROCKET_TAG="${2:?Missing image tag}"
registry_user="${3:?Missing registry user}"
export ROCKET_HOST="${4:?Missing host name}"

# Le workflow transmet son jeton éphémère par l'entrée standard : on ne touche pas aux
# identifiants Docker du serveur, et cette connexion est supprimée à chaque sortie.
DOCKER_CONFIG="$(mktemp -d)"
export DOCKER_CONFIG
trap 'rm -rf -- "$DOCKER_CONFIG"' EXIT

docker login ghcr.io --username "$registry_user" --password-stdin
docker compose -f compose.prod.yaml pull
docker compose -f compose.prod.yaml up -d --wait
