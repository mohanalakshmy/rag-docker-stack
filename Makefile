.PHONY: up down logs ask test coldstart memory study clean

up:          ## build and start everything
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api ingest

ask:         ## example question
	curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
	  -d '{"question": "How do I declare a path parameter?"}' | python3 -m json.tool

test:
	pip install -q -r requirements-dev.txt && pytest -q

coldstart:   ## measure time from nothing to a healthy API
	bash scripts/measure_coldstart.sh

memory:      ## snapshot container memory use
	bash scripts/measure_memory.sh

study:       ## run the retrieval study (stack must be up)
	python -m experiments.run_study --config experiments/config.yaml

clean:       ## remove containers AND cached volumes
	docker compose down -v
