.DEFAULT_GOAL := help
# Один контроллер принимает только одну серию за раз. Сохраняем порядок и с -j.
.NOTPARALLEL:

ifeq ($(OS),Windows_NT)
PYTHON ?= py
else
PYTHON ?= python3
endif

PY := $(PYTHON) -B
DEMO := $(PY) -m scripts.demo
NODES ?= 101
RUN := docker compose exec -T controller python lab.py run --nodes $(NODES) --groups native
MATRIX := $(PY) scripts/matrix.py --nodes $(NODES)
STUDY := --seconds 0.375 --interval-ms 30
STEP_MS ?= 25

## Видеозащита без Docker
.PHONY: help demo plan sample test report
help:                       ## Показать все команды
	@$(DEMO) help

demo: plan sample test      ## Показать план, сравнение и итог тестов

plan:                       ## 3:25  План исследования в одну строку
	@$(DEMO) plan $(STUDY)

sample:                     ## 5:55  Broadcast и Broadcast + Pull из research/runs.csv
	@$(DEMO) sample

test:                       ## 7:50  Запустить тесты со строгой проверкой предупреждений
	$(PY) -W error -m unittest discover -q

report:                     ## Открыть в браузере отчёт и два графика для защиты
	@$(DEMO) open research/index.html research/figures/t95_and_success_vs_loss.svg research/figures/coverage_time_loss20_down20.svg

## Локальные эксперименты без Docker
.PHONY: local local-loss
local:                      ## Семь алгоритмов на 12 узлах
	$(PY) src/lab.py local --nodes 12 --fanout 3 --group-size 4 --seconds 1 --results results

local-loss:                 ## Потеря всех пакетов для Singlecast и Pull
	$(PY) src/lab.py local --nodes 12 --loss 1 --seconds 0.5 --algorithms singlecast pull --results results

## Стенд Docker Compose
.PHONY: config up demo-docker live baseline faults monitoring logs down
config:                     ## Проверить compose.yaml
	docker compose config -q

up: config                  ## Поднять стенд с NODES=101
	docker compose up -d --scale node=$(NODES)

demo-docker: up live runs   ## Поднять стенд, провести два прогона и показать результаты

live:                       ## На готовом стенде сравнить два алгоритма из видео
	$(RUN) --algorithms broadcast broadcast_pull --loss 0.2 --down 20 --fanout 3 $(STUDY) --repeat 1 --seed 42

baseline:                   ## Singlecast, Multicast и Broadcast без сбоев
	$(RUN) --algorithms singlecast multicast broadcast --repeat 1

faults:                     ## Все алгоритмы, 10% потерь, 10 отключений, три повтора
	$(RUN) --loss 0.1 --down 10 --fanout 3 --interval-ms 100 --group-size 10 --delay-ms 0 --seconds 3 --repeat 3 --seed 42

monitoring:                 ## Открыть Grafana и Prometheus
	@$(DEMO) open http://127.0.0.1:3000/d/udp-lab-overview/ http://127.0.0.1:9090/

logs:                       ## Вывести журналы контроллера и узлов
	docker compose logs controller node

down:                       ## Остановить стенд, сохранив results
	docker compose down

## Матрица сценариев (для прогонов сначала выполните make up)
.PHONY: matrix-list matrix-dry-run matrix-quick matrix study recheck
matrix-list:                ## Перечислить сценарии без запуска
	@$(MATRIX) --list

matrix-dry-run:             ## Показать команды без запуска, можно указать ARGS
	@$(MATRIX) --dry-run $(ARGS)

matrix-quick:               ## Быстрая проверка, 14 прогонов
	$(MATRIX) --quick $(ARGS)

matrix:                     ## Полная матрица из ТЗ, 2310 прогонов по 3 с
	$(MATRIX) $(ARGS)

study:                      ## Настройки курсовой, 2310 прогонов по 375 мс
	$(MATRIX) $(STUDY) $(ARGS)

recheck:                    ## Контрольная серия, 231 прогон по 375 мс
	$(MATRIX) $(STUDY) --repeat 3 $(ARGS)

## Результаты и проверка
.PHONY: runs check curves curves-docker plot verify verify-archives plot-archive
runs:                       ## Показать последнюю серию или SERIES=путь
	@$(DEMO) runs "$(SERIES)"

check:                      ## Пересчитать и проверить последнюю серию или SERIES=путь
	@$(DEMO) check "$(SERIES)"

curves:                     ## Перестроить кривые на хосте с STEP_MS=25
	$(PY) src/curves.py results --step-ms $(STEP_MS)

curves-docker:              ## Перестроить кривые в контейнере с STEP_MS=25
	docker compose exec -T controller python curves.py /results --step-ms $(STEP_MS)

plot:                       ## Построить графики для results или MANIFEST=путь
	$(PY) scripts/plot.py $(if $(MANIFEST),--manifest "$(MANIFEST)" --step-ms 2,results --step-ms $(STEP_MS))

verify: test verify-archives ## Выполнить тесты и проверить оба архива без Docker

verify-archives:            ## Проверить по 11 серий в measurements.zip и recheck.zip
	@$(DEMO) verify measurements recheck

plot-archive:               ## Построить графики из measurements.zip с шагом 2 мс
	@$(DEMO) plot-archive results/plots/rebuilt
