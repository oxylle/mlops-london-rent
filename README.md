# Предсказание цены аренды жилья в Лондоне

Учебный проект по MLOps. Задача регрессии — оценить значение `price` по характеристикам объявления: координатам, району, типу жилья, вместимости и числу комнат. Ноутбуки показывают чтение данных, обучение и сохранение Pipeline. Пакетное обучение также запускается в Docker.

## Данные

CSV доступен в Yandex Object Storage по адресу `s3://mlops26-course-bucket/prepared/listings.csv`. В строке содержатся идентификатор объявления, дата снимка, признаки жилья и указанная цена.

## Разбиение данных

По `snapshot_date` берём март 2026 для обучения, июнь для валидации, сентябрь для теста. Строки без цены или ID исключаются. Если `listing_id` есть в нескольких месяцах, оставляем его в одном из доступных снимков. Выбор воспроизводим (seed 42), с весами 3:1:1 в пользу обучения. Это правило применяется к доступному CSV и гарантирует непересечение ID между выборками. Преобразования и модель обучаются только на марте.

## Структура

| Файл | Назначение |
|---|---|
| `01_read_data.ipynb` | Чтение CSV через boto3 и предварительный просмотр данных |
| `01_training.ipynb` | Обучение и оценка регрессии |
| `02_pipeline.ipynb` | Обучение, сохранение и загрузка Pipeline |
| `data_split.py` | Общее разбиение по датам и ID |
| `train.py` | Пакетное обучение |
| `api.py` | FastAPI и маршрут `POST /predict` |
| `Dockerfile.train`, `requirements-train.txt` | Образ и зависимости сервиса обучения |
| `Dockerfile.api`, `requirements-api.txt` | Образ и зависимости API |
| `compose.yaml` | Запуск обучения и API с общим томом для модели |
| `.dockerignore` | Файлы, разрешённые в контексте сборки Docker |
| `.gitignore` | Исключения для секретов, окружений, кэша и локальных данных |
| `03_mlflow.ipynb`, `requirements-mlflow.txt` | Сравнение экспериментов и зависимости MLflow |
| `tests/`, `pytest.ini`, `requirements-tests.txt` | Тесты, настройки pytest и зависимости |
| `.github/workflows/tests.yml` | Автоматический запуск тестов в GitHub Actions |
| `app.py`, `requirements-streamlit.txt` | Дашборд Streamlit и его зависимости |
| `examples/baseline_predictions.csv`, `examples/new_predictions.csv` | Примеры CSV для дашборда |
| `README.md` | Описание и инструкция запуска |

## Запуск ноутбуков

В терминале из папки проекта:

```bash
python -m pip install -r requirements-train.txt jupyterlab
python -m jupyterlab
```

Эндпоинт S3 — `https://storage.yandexcloud.net`, регион — `ru-central1`. Для доступа задайте в окружении, из которого запускается Jupyter, две переменные: `AWS_ACCESS_KEY_ID` — ID ключа, `AWS_SECRET_ACCESS_KEY` — секретный ключ.

Для локального запуска также подходит выданный на семинаре файл `secretkeys.py` с переменными `KEY_ID` и `ACCESS_KEY`. Положите его рядом с ноутбуком. Если переменные окружения заданы, используются они. Значения ключей не добавляйте в репозиторий.

Откройте ноутбуки из корня проекта и выберите **Run All**:

1. `01_read_data.ipynb` проверяет чтение CSV из S3.
2. `01_training.ipynb` обучает регрессию и сравнивает её с медианным прогнозом.
3. `02_pipeline.ipynb` обучает Pipeline, сохраняет его в `artifacts/model.pkl`, загружает обратно и проверяет совпадение прогнозов.

Два ноутбука обучения можно запускать независимо. Оба используют `data_split.py` из корня проекта и читают CSV напрямую из учебного бакета.

## Docker Batch

Сервис `train` читает полный CSV из S3, разбивает данные по месяцам и `listing_id`, обучает Pipeline, выводит MAE и R² на тестовой выборке и сохраняет модель в именованный том `model_artifacts`.

1. Запустите Docker Desktop. В корне проекта создайте локальный файл `.env` со следующими переменными. Вместо заполнителей укажите значения `KEY_ID` и `ACCESS_KEY` из файла семинара.

   ```dotenv
   AWS_ACCESS_KEY_ID=значение_KEY_ID
   AWS_SECRET_ACCESS_KEY=значение_ACCESS_KEY
   ```

2. Из корня проекта запустите пакетное обучение.

   ```bash
   docker compose up --build --exit-code-from train train
   ```

3. В PowerShell сразу после команды проверьте код завершения.

   ```powershell
   $LASTEXITCODE
   ```

   При успешном обучении появится код `0`. Убедиться, что модель осталась в томе, можно отдельной командой:

   ```bash
   docker compose run --rm --no-deps train ls -lh /artifacts/model.pkl
   ```

Docker использует `train.py`, `data_split.py`, `Dockerfile.train`, `requirements-train.txt`, `.dockerignore` и `compose.yaml`. Файл `.env` используется только на этапе запуска. `.gitignore` исключает его из Git, а `.dockerignore` исключает из контекста сборки.

## Docker API

`api.py` реализует FastAPI, а `Dockerfile.api` и `requirements-api.txt` задают отдельный образ. Из корня проекта с настроенным `.env` запустите оба сервиса:

```bash
docker compose up --build
```

Compose ждёт, пока `train` завершится с кодом 0. Затем `api` загружает `model.pkl` из того же тома, смонтированного для чтения. Ключи S3 нужны только сервису `train`. Файл `model.pkl` создаётся при обучении и хранится в томе `model_artifacts`.

Откройте [Swagger UI](http://localhost:8000/docs), выберите **POST /predict → Try it out**, вставьте JSON и нажмите **Execute**:

```json
{
  "latitude": 51.5111,
  "longitude": -0.19825,
  "accommodates": 2,
  "bathrooms": 1,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 4,
  "neighbourhood_cleansed": "Kensington and Chelsea",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
```

При успехе API отвечает HTTP 200 и возвращает JSON с числом в поле `predicted_price`. Если значения `bathrooms`, `bedrooms` или `beds` неизвестны, их можно опустить или передать как `null`. Пропуски обработает Pipeline.

Команда `docker compose down` останавливает сервисы, сохраняя том с моделью.

## ДЗ2

Запускайте команды из корня проекта в окружении с Python 3.12.

### MLflow

```bash
python -m pip install -r requirements-mlflow.txt
python -m jupyterlab
```

Запустите все ячейки `03_mlflow.ipynb` с переменными доступа к S3 из раздела выше. При наличии только локального `secretkeys.py` задайте его значения в переменных окружения до запуска Jupyter. Ноутбук ведёт трекинг в SQLite внутри `artifacts/mlflow/` и выводит сравнение трёх запусков по MAE и R². Для каждого запуска сохраняется полный Pipeline в артефакте `model/model.pkl`.

По умолчанию ноутбук читает данные из учебного S3. Если нужно проверить работу на локальной копии датасета той же структуры, задайте переменную `LISTINGS_CSV` с путём к этому файлу перед запуском Jupyter.

Сохранённые результаты получены на учебном S3. Модели сравнивались по MAE на валидационной выборке.

| Модель | Validation MAE | Test MAE | Test R² |
|---|---:|---:|---:|
| Ridge, alpha=10 | 117.821 | 119.137 | 0.113 |
| Ridge, alpha=1 | 119.792 | 121.139 | 0.112 |
| Linear Regression | 125.070 | 125.111 | 0.108 |

### Тесты и CI

```bash
python -m pip install -r requirements-tests.txt
python -m pytest
```

Тесты проверяют чтение CSV через имитацию S3, разбиение, предобработку, сохранение Pipeline и HTTP-запрос к FastAPI через TestClient. Ожидаемый результат — `6 passed`. Локальный запуск тестов и CI используют небольшие тестовые данные и имитацию S3. Docker, ключи S3 и MLflow-сервер для тестов не требуются. GitHub Actions запускает тесты при push и pull request. Результат виден во вкладке **Actions → Tests → pytest → Run tests**.

### Streamlit

```bash
python -m pip install -r requirements-streamlit.txt
python -m streamlit run app.py
```

Откройте локальный адрес, который Streamlit напечатает в терминале. Загрузите два CSV со столбцом `predicted_price`. Для проверки выберите `examples/baseline_predictions.csv` в поле «Базовая выборка», а `examples/new_predictions.csv` — в поле «Новая выборка». Оба примера синтетические. Интерфейс показывает число объектов, сводные статистики, изменение медианы, гистограмму с общими интервалами и кривые процентилей.
