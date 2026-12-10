# Лабораторная работа 2 — методы второго порядка и квазиньютоновские методы

## Содержание

- [`assignment/assignment.pdf`](./assignment/assignment.pdf) — методические указания в формате PDF;
- [`notebooks/second-order-methods.ipynb`](./notebooks/second-order-methods.ipynb) — отчет с экспериментами, таблицами, графиками и выводами;
- [`src/`](./src/) — реализации оптимизаторов и вспомогательных функций;
- [`requirements.txt`](./requirements.txt) — закреплённые версии зависимостей.

В ноутбуке реализованы и сравниваются метод Ньютона, Гаусса–Ньютона, Левенберга–Марквардта, Dog Leg, BFGS и L-BFGS. `scipy.optimize.least_squares` используется только для вычисления опорного решения регрессии.

## Запуск

Из корня репозитория установите зависимости и откройте ноутбук:

```bash
python -m pip install -r lab-02-second-order-methods/requirements.txt
jupyter lab lab-02-second-order-methods/notebooks/second-order-methods.ipynb
```

Запускайте ячейки сверху вниз. Seed генератора фиксирован; таблицы, аналитические выводы и графики воспроизводятся при повторном запуске.

Запустить все блоки без ноутбука также можно из корня репозитория:

```bash
python lab-02-second-order-methods/src/optimization_methods.py
```
