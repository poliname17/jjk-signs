# JJK Signs: распознавание знаков рук с эффектами (MVP1)

Real-time демо: камера → ключевые точки рук → классификатор знака → эффект на экране
в стиле «Магической битвы» (Расширение территории, Десять теней).

<!-- TODO: вставь demo.gif (запись экрана) -->
![demo](demo.gif)

## Что умеет

| Знак | Эффект |
|---|---|
| `infinite_void` (скрещённые пальцы) | затемнение, звёздные лучи, подпись «Domain Expansion: Infinite Void» |
| `divine_dog` (сложенные руки) | дым теней, чёрный и белый пёс по сторонам экрана, подпись «Ten Shadows: Divine Dogs» |
| `malevolent_shrine` (сложенные руки) | красные разрезы, святилище в левом нижнем углу, подпись «Domain Expansion: Malevolent Shrine» |

## Как это работает

```
камера → MediaPipe Hand Landmarker (21 точка × 2 руки)
       → нормализация (сдвиг к запястью, масштаб по размеру ладони) + флаг «вторая рука найдена»
       → MLP (PyTorch)
       → SignTrigger: сглаживание, порог уверенности, удержание 0.4 с
       → эффект (OpenCV + numpy)
```

## Результаты

Оценка **leave-one-person-out**: модель тестируется на человеке, которого не видела
(случайный split по кадрам завышает метрику из-за соседних почти одинаковых кадров).

<!-- TODO: впиши свои числа из reports/results_mlp.csv -->
| модель | macro-F1 (среднее по людям) |
|---|---|
| majority | 0.10 |
| logreg | ... |
| MLP | ... |
| MLP + flag | ... |
| **MLP + flag + mirror** | **...** |

Датасет: N кадров, 7 человек, 4 класса (`none` + 3 знака). Хранятся только координаты точек, не видео.

## Запуск

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/collect.py --person p01     # сбор данных (цифры - класс, r - запись)
python src/train_baseline.py           # baseline-модели
python src/train_mlp.py                # MLP и ablation
python src/train_final.py              # финальная модель -> models/classifier.pt
python src/demo.py                     # демо (--small: камера 640x480; --keys-only: без модели; d - отладка)
pytest                                 # тесты
```

## Картинки

Картинки для эффектов лежат в `assets/` и в репозиторий не включены (чужие изображения).
Нужны PNG с прозрачностью: `divine_dog_black.png`, `divine_dog_white.png`, `malevolent_shrine.png`
(`tools/make_transparent.py` вырезает белый фон). Без них эффекты работают, просто без картинок.

## Ограничения

- Знаки со сложенными руками: MediaPipe иногда теряет вторую руку, из-за этого качество на них ниже.
- Данные собраны на 7 людях в похожих условиях: на другом освещении и камере качество может упасть.
- Оценка по кадрам; в демо ошибки сглаживаются удержанием знака, но отдельно эта разница не измерена.

## Структура

```
src/   collect, features, model, train_*, trigger (логика срабатывания), effects, demo
tests/ тесты признаков, аугментации, триггера и эффектов
tools/ make_transparent.py
```