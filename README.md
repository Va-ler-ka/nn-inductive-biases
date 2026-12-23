# Индуктивные смещения нейросетевых архитектур

[Готовность и сценарий демо](defence/status.md) · [Запуск в Colab](colab/run_on_colab.ipynb) · [Графики ЛР5](results/pix2pix/README.md)

[Pet-37 и test](results/pets.md) · [Графы и доля разметки](results/graphs.md) · [Маскирование BiLSTM](results/reuters_batches.md) · [Reuters на T4](results/colab_reuters/README.md) · [FD001 на T4](results/colab_fd001/README.md) · [Сегментация Pet](results/colab_segmentation/README.md) · [Огонь](results/fire_cpu/README.md)

**[Читать курсовую](defence/coursework.md)** · [Общий реестр](results/summary.md) · [Результаты Colab](results/colab.md) · [План экспериментов v3](PROJECT_SPEC.md)

Когда модели помогает знание о структуре данных? В шести лабораторных работах на PyTorch сравниваются полносвязные, свёрточные, рекуррентные и графовые сети. На Reuters сильнее оказался мешок слов, на телеметрии выиграла LSTM, на Cora — графовая сеть. В отчёте разобраны условия и ограничения этих сравнений.

## Показ без GPU и сети

Шесть ноутбуков читают опубликованные отчёты и метрики. Для запуска откройте нужный файл в Jupyter и выполните все ячейки. Примеры с исходными фотографиями подгружаются только при наличии локальных файлов.

| Лабораторная | Пункты методички | Эксперименты |
|---|---|---|
| [1 · Переобучение](defence/lab1.ipynb) | З1–З5. Регрессия, границы классов и валидация | E1.1–E1.5 |
| [2 · Изображения](defence/lab2.ipynb) | З1.1–З1.5, З2.1–З2.3. Перенос и автоэнкодеры | E2.1–E2.5, E4.1–E4.3 |
| [3 · Последовательности](defence/lab3.ipynb) | З1.1–З1.5, З2.1–З2.11. Reuters и телеметрия | E3.1–E3.9 |
| [4 · Сегментация](defence/lab4.ipynb) | З1.1–З1.3, З2.1–З2.4. Границы и перенос на огонь | E4.4–E4.10 |
| [5 · Генерация](defence/lab5.ipynb) | З1.1–З1.4, З2.1–З2.3. Выбор шага pix2pix | E4.11–E4.13 |
| [6 · Графы](defence/lab6.ipynb) | З1.1–З1.2, З2.1–З2.3. Cora, BBBP и граф соседей | E5.1–E5.6 |

[Статус по пунктам](defence/status.md) различает архивные результаты и повторы в общем движке. [Результаты M4](results/colab_denoising/README.md) · [Аудит ЛР6](results/lab6/README.md) · [Повтор Cora](results/cora_cpu/README.md) · [Следующая серия BBBP в Colab](colab/graphs_on_colab.ipynb)

## Карта проекта

| Исходный ноутбук | Задачи | Модуль PyTorch |
|---|---|---|
| [ЛР1](colab/NN_lab1_last.ipynb) | Регрессия, границы классов, переобучение | [MLP](nnlab/models/mlp.py) |
| [ЛР2](colab/NN_lab2_last.ipynb) | MobileNetV2 на 10 породах Pet, устранение шума на MNIST и Pet | [Автоэнкодер](nnlab/models/autoencoder.py) |
| [ЛР3](colab/NN_lab3_last.ipynb) | Новости Reuters и остаточный ресурс двигателей FD001 | [BiLSTM](nnlab/models/text.py), [MLP и LSTM для FD001](nnlab/models/rul.py) |
| [ЛР4](colab/NN_lab4_last.ipynb) | Сегментация Pet и огня, абляция сквозных соединений | [U-Net](nnlab/models/segmentation.py) |
| [ЛР5](colab/NN_lab5.ipynb) | Генерация facades и Pet, выбор по валидации и парный тест facades | [pix2pix](nnlab/models/pix2pix.py) |
| [ЛР6](colab/NN_lab6_last.ipynb) | Граф цитирования Cora, молекулы BBBP | [MLP и GNN для Cora](nnlab/models/graph.py), [MPNN для BBBP](nnlab/models/molecules.py) |

Модули содержат выбранные модели из каждой работы. Общий цикл обучения поддерживает E1.1–E1.5, E2.1–E2.4, E3.1, E3.2, E3.5–E3.9, E4.1–E4.3, сегментацию E4.4–E4.9, pix2pix E4.11 и E4.13, графовые модели E5.1–E5.6. Остальные полные процедуры обучения пока находятся в ноутбуках.

![Переобучение на плоскости](results/plane.png)

## Локальный запуск

Проверено на Windows с Python 3.12 и CPU. Из корня проекта в PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.run --exp E1.3 --smoke
```

Если окружение уже создано, достаточно последних двух команд. Тесты работают без сети. Проверяются чтение шести ноутбуков, обучение на малых выборках, маскирование текста, формы тензоров и функции потерь. Полное исполнение ячеек Colab в тесты не входит.

Установка для CPU / WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple
pip install -e .
```

После активации окружения можно запускать эксперименты и строить отчёты:

```bash
python -m scripts.run --exp E1.1 --seed 0 1 2
python -m scripts.run --exp E1.2 --seed 0 1 2
python -m scripts.run --exp E1.3 --seed 0 1 2
python -m scripts.run --exp E1.4 --seed 0 1 2
python -m scripts.make_summary
python -m scripts.plot_plane
python -m scripts.notebook_tables
python -m scripts.pix2pix_summary
```

Повтор с тем же конфигом и сидом сохраняется в `results/runs/repeats/` отдельно от исходного JSON и не меняет сводку. Для новой серии задайте другие сиды. Для просмотра отчёта запускать обучение не нужно.

Короткая проверка автоэнкодеров с реальными данными:

```bash
python -m scripts.run --exp E4.1 --smoke --set data.download=true
python -m scripts.run --exp E4.2 --smoke
```

Первая команда скачивает MNIST в `data/`, если данных ещё нет. Без `--smoke` обучение займёт 30 эпох. Проверочные результаты остаются в `results/_smoke/` и не входят в сводку. Веса и наборы данных исключены из Git.

## Новые серии

[Протокол и команды](defence/status.md) описывают перенос данных из Colab, проверку Pet-37 и воспроизведение Reuters. Для просмотра итогов достаточно файлов из GitHub. Данные и веса нужны только для повторного обучения и вывода моделей.

![Графовый эксперимент](results/graphs.png)

## Работа в Colab

- [Reuters](colab/reuters_on_colab.ipynb) — серия завершена, [сравнение четырёх вариантов](results/colab_reuters/README.md) отделено от CPU.
- [Графы BBBP](colab/graphs_on_colab.ipynb) — исходный протокол и контроль пересечений SMILES. Для полной серии из 12 запусков нужен GPU и `FULL = True`. [Локальная установка и запуск](defence/status.md#графы-cora-и-bbbp).
- [Сегментация Pet и огня](colab/segmentation_on_colab.ipynb) — сравнение U-Net с разными декодерами и схемами обучения. [Данные и запуск](defence/status.md#сегментация-pet-и-огня) · [Проверка весов ЛР4](results/segmentation_check.json).
- [FD001](colab/fd001_on_colab.ipynb) — проверка и полная серия прогноза ресурса. Для GPU-серии установите `FULL = True` и выполните ячейки по порядку. Архив появится в `MyDrive/nnlab/coursework-fd001`.


В исходных ноутбуках указаны дополнительные зависимости и пути к Google Drive. Проверьте пути перед запуском. Для ЛР3 важен порядок ячеек, поскольку второе задание переопределяет имена первого. В ЛР5 оставьте `CLEANUP_SNAPSHOTS = False` для сохранения снимков. Для тяжёлых экспериментов потребуется отдельный сеанс с GPU.

## Происхождение и использование ИИ

Работы основаны на университетских заданиях и существующих методах; отдельные примеры адаптированы с Keras на PyTorch. Источники и постановки указаны в ноутбуках и спецификации. Новая архитектура или новый алгоритм здесь не заявляются.

ИИ используется на этапах обсуждения дизайна экспериментов, написания кода и анализа результатов. Постановки и решения обсуждаются итеративно; автор проверяет код и выводы, вносит исправления и отвечает за итоговую интерпретацию. Это не означает независимого ручного написания каждой строки кода.

## Ограничения

Это развивающийся учебный репозиторий, а не готовый универсальный benchmark. Степень завершённости различается между модулями. Валидация ЛР5 опубликована отдельно от исходного ноутбука. Несколько сидов и контрольные варианты улучшают проверяемость результатов, но не устраняют ограничения данных, вычислительного бюджета и выбора гиперпараметров.
