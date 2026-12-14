# Отчёт по MM-RAG

**Автор** — Гришина Ксения Анатольевна

**Группа** — 23.Б16-мм

## Метод

Baseline кодирует OCR каждой страницы моделью `BAAI/bge-large-en-v1.5` на ревизии `d4aa6901d3a41ba39fb536a557fa166f842b0e09`. Длина входа ограничена 512 токенами с учётом специальных токенов. У 449 из 927 страниц токенизированный OCR превышает этот лимит. При кодировании вопроса к нему добавляется поисковая инструкция BGE. Для страницы и вопроса используется L2-нормированный вектор первого токена. Страницы заданного документа ранжируются по скалярному произведению. При равенстве выше ставится страница с меньшим `page_id`.

Прогон выполнен на CPU Apple M2 Pro с 16 ГБ оперативной памяти и шестью потоками PyTorch. Использованы Python 3.12.5, PyTorch 2.14.1, Transformers 5.19.0 и NumPy 2.5.4. Точность FP32, батч индексации 4, вопросы кодируются по одному. Модель работает в режиме `eval()` и `inference_mode()`.

### Воспроизведение baseline на dev

Команды выполняются из корня репозитория после установки зависимостей из `requirements.txt`.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
model_dir=runs/.models/bge-large-en-v1.5-d4aa690
python baseline.py index --model-dir "$model_dir" --index runs/baseline/index.npz --batch-size 4
python baseline.py search --model-dir "$model_dir" --index runs/baseline/index.npz \
  --split dev --output runs/baseline/dev.jsonl
python evaluate.py runs/baseline/dev.jsonl --questions data/dev.jsonl
```

При запуске без `--model-dir` CLI скачивает закреплённую ревизию с Hugging Face.

### BM25 по OCR

BM25 индексирует полный `ocr_text` каждой страницы. Токенизация применяет нормализацию Unicode NFKC и `casefold`, затем выделяет последовательности букв и цифр. Каждый уникальный токен вопроса учитывается один раз. Средняя длина страниц и IDF `log1p((N - df + 0.5) / (df + 0.5))` рассчитаны по всем 927 страницам. Параметры BM25 заданы до прогона dev, `k1 = 1,2` и `b = 0,75`. Поиск ограничен страницами заданного документа. При равном балле выше ставится меньший `page_id`.

Индексация и поиск выполнены на том же CPU Apple M2 Pro в одном процессе Python 3.12.5 со стандартной библиотекой. Индекс хранит частоты терминов, длины страниц и веса IDF в JSON.

Из корня репозитория в том же окружении выполняются команды.

```bash
mkdir -p runs/bm25
python bm25.py index > runs/bm25/index_stats.json
python bm25.py search --split dev > runs/bm25/dev_search_stats.json
python evaluate.py runs/bm25/dev.jsonl --questions data/dev.jsonl > runs/bm25/dev_metrics.json
```

### Гибрид BGE + BM25 с RRF

Плотная ветка использует BGE по OCR целой страницы, лексическая — BM25 по полному OCR. Каждый метод ранжирует все страницы заданного документа. Итоговый балл страницы равен `1 / (60 + ранг BGE) + 1 / (60 + ранг BM25)`. Ранги начинаются с единицы, обе ветки имеют одинаковый вес. При равном итоговом балле выше ставится меньший `page_id`.

Прогон использует уже построенные индексы BGE и BM25. Поиск измерен на том же CPU Apple M2 Pro с шестью потоками PyTorch и BGE в FP32. Команды для dev выполняются из корня проекта в том же окружении.

```bash
mkdir -p runs/hybrid_rankfusion
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
python hybrid_rankfusion.py --model-dir runs/.models/bge-large-en-v1.5-d4aa690 --split dev \
  > runs/hybrid_rankfusion/dev_search_stats.json
python evaluate.py runs/hybrid_rankfusion/dev.jsonl --questions data/dev.jsonl \
  > runs/hybrid_rankfusion/dev_metrics.json
```

### Мультимодальный гибрид с добором страниц

`evidence_route` объединяет текстовый поиск и поиск по изображениям страницы. Текстовая ветка строит BM25 по OCR страницы с текстом таблиц и рисунков и по локальным пассажам OCR. MiniLM переранжирует до 16 страниц по лучшему баллу из трёх пассажей. Визуальная ветка кодирует JPEG целой страницы через NeoMME-260M и ранжирует страницы по MeanMaxSim между векторами токенов вопроса и патчей страницы. [MiniLM-L12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2) · [NeoMME-260M-Retriever](https://huggingface.co/Hcompany/NeoMME-260M-Retriever)

Ранги веток объединяются через RRF с `k=20` и весами 2:1. Для явных ссылок на рисунки, графики и другие визуальные элементы веса меняются на 2:3. При перечислении номеров разделов в топ‑5 добираются страницы с соответствующими заголовками. Для вопросов о числе участников опроса дополнительно учитывается страница методологии с размером выборки.

Команды воспроизведения dev с установленными зависимостями и локальными весами.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
python evidence_route.py index --visual-model-dir runs/.models/neomme-260m-retriever
python evidence_route.py search --split dev \
  --visual-model-dir runs/.models/neomme-260m-retriever \
  --reranker-model-dir runs/.models/minilm-l12-reranker
python evaluate.py runs/evidence_route/dev.jsonl --questions data/dev.jsonl
```

## Эксперименты на dev

Baseline служит контрольной конфигурацией для сравнения на одних и тех же 40 вопросах dev.

| Конфигурация | Recall@5 | nDCG@5 | MRR@5 | AllEvidence@5 | text R@5 | table R@5 | visual R@5 | multi R@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BGE + OCR | 0,7383 | 0,6040 | 0,5933 | 0,6750 | 0,8000 | 1,0000 | 0,5000 | 0,6533 |
| BM25 + OCR | 0,8133 | 0,6991 | 0,6988 | 0,7750 | 1,0000 | 1,0000 | 0,6000 | 0,6533 |
| BGE + BM25 (RRF) | 0,7983 | 0,6700 | 0,6563 | 0,7250 | 0,8000 | 1,0000 | 0,7000 | 0,6933 |
| evidence_route | 0,9150 | 0,7929 | 0,7750 | 0,9000 | 1,0000 | 1,0000 | 0,7000 | 0,9600 |

Для `table` релевантная страница попала в топ‑5 во всех 10 вопросах. У `visual` попаданий 5 из 10. Для `multi` все страницы удалось найти в 4 из 10 вопросов, а средняя доля найденных релевантных страниц составила 65,33%. [Выдача dev](runs/baseline/dev.jsonl) · [Метрики по категориям](runs/baseline/dev_metrics.json)

BM25 повысил Macro Recall@5 с 73,83% до 81,33% (+7,50 п.п.). Recall@5 вырос на 6 вопросах, снизился на 2 и совпал на 32. В `text` прирост составил 20 п.п., в `visual` — 10 п.п. Recall@5 в `table` и `multi` совпал с BGE. В `multi` BM25 нашёл все нужные страницы в 5 из 10 вопросов, BGE — в 4 из 10. [Выдача BM25](runs/bm25/dev.jsonl) · [Метрики BM25 по категориям](runs/bm25/dev_metrics.json)

В `dev-026` страница с `UNIT 14` у BM25 поднялась на второе место. В `dev-034` BM25 также поставил второй страницу с подписью `Figure 3`, которая находится за пределами первых 512 токенов. На `dev-014` BGE вернул все три нужные страницы, BM25 нашёл одну.

RRF получил Macro Recall@5 79,83% (+6,00 п.п. к BGE, −1,50 п.п. к BM25). Он показал лучший Recall@5 среди трёх конфигураций на `visual` (70,00%) и `multi` (69,33%). В `text` Recall@5 составил 80,00% у RRF и 100,00% у BM25. По сравнению с BM25 полнота выросла на трёх вопросах, снизилась на трёх и совпала на 34. [Выдача RRF](runs/hybrid_rankfusion/dev.jsonl) · [Метрики RRF](runs/hybrid_rankfusion/dev_metrics.json)

В `dev-036` RRF нашёл три из пяти нужных страниц, каждая ветка по отдельности — одну. В `dev-026` страница 9 занимала второе место у BM25 и выпала из топ‑5 после слияния.

### Итоговая конфигурация

По dev выбран **`evidence_route`** с Macro Recall@5 91,50%. При исключении по одному из семи документов фиксированная конфигурация показывает 90,00–96,11% на оставшихся вопросах dev. Добор заголовков и методологии исправил пропуски на четырёх вопросах из двух документов. Полный визуальный индекс и упрощённая точка входа воспроизвели все 40 dev-предсказаний побайтно. [Метрики dev](runs/evidence_route/dev_metrics.json) · [Срез по документам](runs/evidence_route/dev_document_metrics.json)

Лидерборд принял итоговую выдачу на 100 вопросов test как попытку №7. [Итоговый JSONL](runs/evidence_route/test.jsonl)

## Стоимость поиска

Для обоих методов измерено построение индекса по всем 927 страницам. Для BGE таймер запускается после загрузки модели. Время поиска суммируется по 40 запросам dev после загрузки индекса. P95 рассчитан по времени одиночных запросов вместе с токенизацией и ранжированием. Для BGE время запроса также включает кодирование. На CPU в графе VRAM стоит прочерк.

| Конфигурация | Индекс, МиБ | Индексация, с | Поиск, с | P95, мс | Пик VRAM, МиБ |
|---|---:|---:|---:|---:|---:|
| BGE + OCR | 3,64 | 294,33 | 5,60 | 157,80 | — |
| BM25 + OCR | 2,90 | 0,2620 | 0,0041 | 0,2119 | — |
| BGE + BM25 (RRF) | 6,55 | 294,59 | 6,84 | 129,47 | — |
| evidence_route | 134,36 | 350,86 | 40,27 | 1128,54 | — |

[Индексация BGE](runs/baseline/index_stats.json) · [Поиск BGE](runs/baseline/dev_search_stats.json) · [Индексация BM25](runs/bm25/index_stats.json) · [Поиск BM25](runs/bm25/dev_search_stats.json)

Размер индекса и время построения для RRF — суммы сохранённых замеров двух компонентов. Поиск замерен в отдельном прогоне RRF и включает запрос к обеим веткам и слияние результатов. [Сводка по индексам RRF](runs/hybrid_rankfusion/index_stats.json) · [Поиск RRF](runs/hybrid_rankfusion/dev_search_stats.json)

Для `evidence_route` время индексации — сумма замеров построения лексической и визуальной веток на 927 страницах. Размер измерен по итоговым файлам индекса. Время поиска и P95 получены сквозным прогоном после загрузки моделей и индексов. [Индексация](runs/evidence_route/index_stats.json) · [Поиск на dev](runs/evidence_route/dev_search_stats.json)

## Ошибки на dev

В 13 из 40 вопросов baseline пропустил хотя бы одну релевантную страницу. Номера страниц в таблице начинаются с нуля.

| Вопрос | Разметка | Выдача | Вероятная причина | Следующий эксперимент |
|---|---|---|---|---|
| `dev-004` · названия Unit 1 и Unit 2 | `[1, 2]` | `[14, 6, 5, 4, 10]` | На странице 1 заголовки `SEMESTER 1`, `QUARTER 1` и `UNIT 1` выходят за пределы окна BGE. Страница 14 повторяет названия разделов в сводке заданий. | Сравнить ранги страниц 1 и 2 при поиске по чанкам OCR. |
| `dev-025` · карта в отчёте | `[16]` | `[12, 0, 14, 18, 5]` | OCR карты состоит преимущественно из географических названий и названий центров. Запрос описывает визуальный тип страницы. | Сравнить ранжирование OCR и визуальных эмбеддингов JPEG на этом вопросе и в категории `visual`. |
| `dev-026` · тема Unit 14 | `[9]` | `[14, 2, 6, 3, 10]` | Заголовок `UNIT 14` помещается в окно BGE. В первых результатах стоят страницы с другими номерами разделов. Плотный поиск, вероятно, слабо различает эти номера. | Добавить BM25 с сохранением числовых токенов и сравнить ранг страницы 9. |
| `dev-034` · график Figure 3 | `[6]` | `[8, 0, 13, 14, 10]` | На странице 6 подпись `Figure 3` и обсуждение вопросительных слов находятся после первых 512 токенов. В OCR блока рисунка есть строка `Where`. | Проверить чанкинг OCR и отдельное кодирование текста блока рисунка. |
| `dev-036` · графики на первых десяти страницах | `[3, 5, 6, 8, 9]` | `[27, 28, 10, 29, 9]` | Четыре из пяти результатов лежат вне диапазона страниц, заданного вопросом. | Сравнить выдачу при ограничении кандидатов диапазоном `page_id` от 0 до 9. |

## Результаты на test

Все конфигурации обработали одни и те же 100 тестовых вопросов с индексами по 927 страницам. Замеры выполнены на CPU Apple M2 Pro. Время запроса включает работу поисковых веток и итоговое ранжирование. Метрики качества на test рассчитаны сервером курса по закрытой разметке.

| Конфигурация | Вопросы | Проверка формата | Поиск, с | P95, мс |
|---|---:|---|---:|---:|
| BGE + OCR | 100 | Пройдена | 14,38 | 147,74 |
| BM25 + OCR | 100 | Пройдена | 0,0152 | 0,3113 |
| BGE + BM25 (RRF) | 100 | Пройдена | 14,11 | 137,87 |
| evidence_route | 100 | Пройдена | 99,01 | 1125,54 |

[Выдача BGE](runs/baseline/test.jsonl) · [Замеры BGE](runs/baseline/test_search_stats.json) · [Проверка формата BGE](runs/baseline/test_validation.json)

[Выдача BM25](runs/bm25/test.jsonl) · [Замеры BM25](runs/bm25/test_search_stats.json) · [Проверка формата BM25](runs/bm25/test_validation.json)

[Выдача RRF](runs/hybrid_rankfusion/test.jsonl) · [Замеры RRF](runs/hybrid_rankfusion/test_search_stats.json) · [Проверка формата RRF](runs/hybrid_rankfusion/test_validation.json)

[Выдача evidence_route](runs/evidence_route/test.jsonl) · [Замеры поиска](runs/evidence_route/test_search_stats.json) · [Проверка формата](runs/evidence_route/test_validation.json)

### Результаты в лидерборде

| Конфигурация | Попытка | Macro Recall@5 | nDCG@5 | MRR@5 | AllEvidence@5 |
|---|---:|---:|---:|---:|---:|
| BGE + OCR | 4 | 0,7767 | 0,6416 | 0,6100 | 0,7400 |
| BM25 + OCR | 5 | 0,7883 | 0,7055 | 0,6933 | 0,7700 |
| BGE + BM25 (RRF) | 6 | 0,7600 | 0,6824 | 0,6720 | 0,7300 |
| evidence_route | 7 | 0,8133 | 0,7288 | 0,7142 | 0,7800 |

Macro Recall@5 для BGE совпал с контрольным результатом задания, 233/300. BM25 повысил Macro Recall@5 на 1,17 п.п. по неокруглённым значениям. RRF набрал 76,00% и уступил BM25 на 2,83 п.п. [Метрики BGE](runs/baseline/test_metrics.json) · [Метрики BM25](runs/bm25/test_metrics.json) · [Метрики RRF](runs/hybrid_rankfusion/test_metrics.json) · [Лидерборд курса](https://2.27.2.47/)

`evidence_route` показал лучший Macro Recall@5 из четырёх попыток, 81,33%. Это на 2,50 п.п. выше BM25 и на 6,67 п.п. ниже цели 88%. [Метрики сервера](runs/evidence_route/test_metrics.json)

### Воспроизведение выдачи и отправка

С готовым индексом и локальными весами выдача строится из корня проекта.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
python baseline.py search --model-dir runs/.models/bge-large-en-v1.5-d4aa690 \
  --index runs/baseline/index.npz --split test --output runs/baseline/test.jsonl
python submit.py runs/baseline/test.jsonl --check
```

Для отправки на сервер курса используется адрес из объявления и настройки участника из `.env`.

```bash
CHALLENGE_URL=https://2.27.2.47 python submit.py runs/baseline/test.jsonl
```

С готовым индексом BM25 используются следующие команды.

```bash
python bm25.py search --split test
python submit.py runs/bm25/test.jsonl --check
```

Отправка BM25 на сервер курса выполняется отдельной командой.

```bash
CHALLENGE_URL=https://2.27.2.47 python submit.py runs/bm25/test.jsonl
```

Гибрид использует оба готовых индекса и локальные веса BGE.

```bash
python hybrid_rankfusion.py --model-dir runs/.models/bge-large-en-v1.5-d4aa690 --split test
python submit.py runs/hybrid_rankfusion/test.jsonl --check
```

Команда отправки гибрида на сервер курса.

```bash
CHALLENGE_URL=https://2.27.2.47 python submit.py runs/hybrid_rankfusion/test.jsonl
```

Поиск итоговой конфигурации с готовыми индексами и локальными весами.

```bash
python evidence_route.py search --split test \
  --visual-model-dir runs/.models/neomme-260m-retriever \
  --reranker-model-dir runs/.models/minilm-l12-reranker
python submit.py runs/evidence_route/test.jsonl --check
```

Отправка итоговой выдачи на сервер курса.

```bash
CHALLENGE_URL=https://2.27.2.47 python submit.py runs/evidence_route/test.jsonl
```
