build:
	docker compose build

up:
	docker compose up

down:
	docker compose down -v

restart:
	docker compose down -v && docker compose up --build
