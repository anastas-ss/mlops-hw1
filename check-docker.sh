#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

echo '1/4  Проверка приложения без контейнера'
.venv/bin/python tests/smoke.py --in-process
echo '2/4  Сборка локального образа'
platform=${PLATFORM:-linux/arm64}
image="mlops-hw1:check-${platform##*/}"
docker buildx build --platform "$platform" --load -t "$image" .
docker image inspect "$image" --format 'Платформа {{.Os}}/{{.Architecture}}, размер локального образа {{.Size}} байт'

echo '3/4  Запуск контейнера на свободном локальном порту'
cid=$(docker run --platform "$platform" --detach --cpus="${TEST_CPUS:-4}" --memory=1g \
    -p 127.0.0.1::8000 "$image")
cleanup() {
    status=$?
    if [[ $status -ne 0 ]]; then
        docker logs --tail 25 "$cid" || true
    fi
    docker stop -t 10 "$cid" >/dev/null || true
    docker rm "$cid" >/dev/null || true
}
trap cleanup EXIT
address=$(docker port "$cid" 8000/tcp)
echo "Адрес для теста: http://$address"
ready="http://$address/v2/health/ready"
for ((i=0; i<60; i++)); do
    if curl --noproxy '*' -fs --max-time 2 "$ready" >/dev/null; then
        break
    fi
    if [[ $(docker inspect --format '{{.State.Running}}' "$cid") != true ]]; then
        echo 'Контейнер остановился до начала теста.' >&2
        exit 1
    fi
    sleep 1
done
curl --noproxy '*' -fsS --max-time 3 "$ready" >/dev/null
echo '4/4  Проверка REST API через HTTP'
NO_PROXY=127.0.0.1 no_proxy=127.0.0.1 .venv/bin/python tests/smoke.py --port "${address##*:}"
echo 'ГОТОВО — контейнер прошёл тесты по HTTP. Временный контейнер будет удалён, образ останется.'
