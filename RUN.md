# Запуск MarketScreener

Для просмотра [скринера](https://killmear.github.io/marketscreener-hackathon/screener.html#history) на синтетических данных достаточно браузера. Для проверки моделей локально нужны Python 3.11 и Git. Доступ к API организатора для этих тестов не требуется.

## Установка

~~~sh
git clone --branch submission/marketscreener --single-branch https://github.com/killmear/marketscreener-hackathon.git
cd marketscreener-hackathon
python -m venv .venv
~~~

Активируйте среду в PowerShell командой `.\.venv\Scripts\Activate.ps1`, в Linux или macOS командой `source .venv/bin/activate`.

[Архив с моделями](https://raw.githubusercontent.com/killmear/marketscreener-hackathon/04eb2787da7f589e3463c2e1b9a2f3297c611a36/MarketScreener-Models.zip) уже находится в корне клонированной ветки. Проверьте его контрольную сумму перед распаковкой.

~~~sh
python -c "import hashlib, pathlib, sys; sys.exit(hashlib.sha256(pathlib.Path('MarketScreener-Models.zip').read_bytes()).hexdigest() != '02b8292f3ba2076376cfe31056cf7a454e45773bfdca46c1eb5406c39b186748')"
python -m zipfile -e MarketScreener-Models.zip solutions/vladimir/dec20
cd solutions/vladimir/dec20
python -m pip install -r requirements-cpu.txt
python -m unittest test_dashboard test_delivery -v
~~~

Ожидаются шесть успешных тестов. Каталог `artifacts` содержит ансамбли направления и разворота, модель журнала, Decision, модели старших интервалов и файл контрольных сумм `release.json`.

## Сервис

Запустите `python ms_service.py` и откройте [проверку готовности](http://127.0.0.1:8770/ready). В отдельном терминале с активированной средой из той же папки запустите `python dashboard.py` и откройте [панель](http://127.0.0.1:8780/?src=demo). Для остановки каждого процесса нажмите Ctrl+C.

[Обучение на данных организатора](solutions/vladimir/dec20/README.md) · [Отчёты по пяти частям](solutions/vladimir/dec20/RESULTS.md)
