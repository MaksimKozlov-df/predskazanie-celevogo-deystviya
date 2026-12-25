## Задача
Научить модель предсказывать факт совершения пользователем целевого действия.
Ориентировочная метрика: ROC-AUC ~ 0.65.

## Структура проекта
- `pipes.ipynb` — загрузка данных, очистка, feature engineering, Pipeline, обучение модели.
- `main.py` — проверка модели.
- `model.pkl` — сохранённая обученная модель.
- `row.json` — пример входных данных для проверки.

## Что делается в ноутбуке

### 1. Загрузка и формирование target
- Чтение `ga_hits.csv` и `ga_sessions.csv`.
- Агрегация по `session_id`: `target = max(target)`, `hit_page_path` склеивается в строку уникальных путей.
- Merge с `ga_sessions` по `session_id` (inner).
- 5 строк сохраняются в `test_file/row.json` как пример для проверки.

### 2. Очистка пропусков
- `device_brand`: для Safari → `Apple`.
- `device_os`: для Apple и пустого OS → `iOS`.
- Извлечение `utm_campaign` и `utm_adcontent` из `hit_page_path` (если они пустые).
- Оставшиеся пропуски заполняются `'other'`.
- Удаляется `hit_page_path`.

### 3. Feature engineering
- `medium`: `0` для organic/referral/(none), иначе `1`.
- `source`: `1` для заданного списка UTM-источников, иначе `0`.
- `device` (сумма сторон разрешения) → `device_group`: `smal / medium / normal / large / huge`.
- `browser`: нормализация `device_browser` (chrome, safari, yabrowser, android, opera, firefox, edge, mozilla, samsung, иначе `other`).
- Из `visit_date`: `visit_date_month`, `day`, `day_name`.
- Из `visit_time`: `visit_time_hour`, `time_day` (night / morning / day / evening).
- `visit_number`: StandardScaler.

### 4. Удаление неинформативных колонок
`visit_time_hour`, `day`, `visit_date_month`, `device_browser`, `device`,
`device_screen_resolution`, `device_os`, `device_model`, `utm_keyword`,
`utm_campaign`, `utm_source`, `visit_time`, `visit_date`, `client_id`, `session_id`.

### 5. Pipeline
`FunctionTransformer` для каждого шага + `BinaryEncoder` для категориальных:
`time_day`, `day_name`, `browser`, `utm_adcontent`, `device_group`,
`geo_city`, `geo_country`, `device_category`, `utm_medium`, `device_brand`.

### 6. Моделирование
- Балансировка классов `RandomOverSampler`.
- Train/test = 70/30, `random_state=42`.
- Рассматриваемые модели: `RandomForestClassifier`, `DecisionTreeClassifier`,
  `LogisticRegression`, `MLPClassifier`, `RandomUnderSampler` (импортирован).
- Анализ важности признаков (feature importance).
