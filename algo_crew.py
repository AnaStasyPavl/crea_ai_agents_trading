"""
CrewAI-команда «Алго-трейдер: от гипотезы до бэктеста».

Цепочка: данные -> гипотеза -> бэктест -> критика риск-менеджера.
Запуск:
    python algo_crew.py                # SPY, 5 лет
    python algo_crew.py AAPL 10y       # свой тикер и период (6mo, 1y, 2y, 3y, 5y, 10y, max)

Модели подобраны по этапам (см. DEFAULT_MODELS): дешёвый DeepSeek V4.1 Flash на рутинные и агентные
шаги, DeepSeek V4 Pro 0813 — на рассуждения и критический разбор. Переопределяются через .env:
ALGO_MODEL (все этапы) или ALGO_MODEL_DATA / ALGO_MODEL_HYPOTHESIS / ALGO_MODEL_BACKTEST / ALGO_MODEL_RISK.

Это учебный исследовательский инструмент, а не инвестиционная рекомендация.
"""

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool

from dotenv import load_dotenv

load_dotenv()

if os.getenv("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
if os.getenv("OPENAI_API_BASE"):
    os.environ["OPENAI_API_BASE"] = os.getenv("OPENAI_API_BASE")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

ALLOWED_PERIODS = ("6mo", "1y", "2y", "3y", "5y", "10y", "max")
FEE = 0.0005            # комиссия 5 б.п. с единицы оборота (покупка или продажа)
OOS_FRACTION = 0.20     # последние 20% баров — out-of-sample
BACKTEST_TIMEOUT = 90   # секунд на выполнение кода стратегии


def _normalize_ticker(ticker: str) -> str:
    value = str(ticker).strip().upper()
    if not re.fullmatch(r"[A-Z0-9^][A-Z0-9.\-=^]{0,14}", value):
        raise ValueError(f"некорректный тикер '{ticker}'. Примеры: SPY, AAPL, MSFT, BRK-B, ^GSPC")
    return value


def _normalize_period(period: str) -> str:
    value = str(period).strip().lower()
    if value not in ALLOWED_PERIODS:
        raise ValueError(f"некорректный период '{period}'. Допустимые значения: {', '.join(ALLOWED_PERIODS)}")
    return value


TICKER = _normalize_ticker(sys.argv[1] if len(sys.argv) > 1 else "SPY")
PERIOD = _normalize_period(sys.argv[2] if len(sys.argv) > 2 else "5y")


# ---------------------------------------------------------------------------
# Модели по этапам (ProxyAPI, цены с НДС: ₽ за 1М токенов, ввод / вывод)
# ---------------------------------------------------------------------------
#   данные     — DeepSeek V4.1 Flash 1214 (26 / 100): рутинный вызов инструмента и сводка
#   гипотеза   — DeepSeek V4 Pro 0813   (160 / 480): глубокие рассуждения, короткий вывод
#   бэктест    — DeepSeek V4.1 Flash 1214 (26 / 100): сильнее в коде и агентных циклах, дешёвые итерации
#   риск-ревью — DeepSeek V4 Pro 0813   (160 / 480): критический разбор цифр на длинном контексте
# Переопределение через .env: ALGO_MODEL (сразу все этапы) или ALGO_MODEL_DATA / _HYPOTHESIS / _BACKTEST / _RISK.
# Бюджетный режим: ALGO_MODEL=deepseek/deepseek-v4.1-flash-1214

DEFAULT_MODELS = {
    "DATA": "deepseek/deepseek-v4.1-flash-1214",
    "HYPOTHESIS": "deepseek/deepseek-v4-pro-0813",
    "BACKTEST": "deepseek/deepseek-v4.1-flash-1214",
    "RISK": "deepseek/deepseek-v4-pro-0813",
}

STAGE_TITLES = {
    "DATA": "данные",
    "HYPOTHESIS": "гипотеза",
    "BACKTEST": "бэктест",
    "RISK": "риск-ревью",
}

# Размер контекстного окна нужен CrewAI для планирования контекста и урезания результатов инструментов.
# Без него для незнакомых моделей CrewAI считает окно равным 8 192 токенам.
MODEL_CONTEXT_WINDOWS = {
    "deepseek/deepseek-v4.1-flash-1214": 1_050_000,
    "deepseek/deepseek-v4-pro-0813": 1_050_000,
}
DEFAULT_CONTEXT_WINDOW = 128_000


def _stage_model(stage: str) -> str:
    return os.getenv(f"ALGO_MODEL_{stage}") or os.getenv("ALGO_MODEL") or DEFAULT_MODELS[stage]


def _unified_api_base() -> str:
    """Базовый URL единого OpenAI-совместимого эндпоинта ProxyAPI (/v1).

    В .env может стоять старый адрес https://api.proxyapi.ru/openai/v1 — он обслуживает только
    «родные» модели OpenAI без префикса вендора. Модели каталога (deepseek/..., anthropic/..., ...)
    работают через https://api.proxyapi.ru/v1, поэтому приводим адрес к нему.
    """
    base = (
        os.getenv("ALGO_API_BASE")
        or os.getenv("OPENAI_API_BASE")
        or os.getenv("OPENAI_BASE_URL")
        or ""
    ).rstrip("/")
    if base.endswith("/openai/v1"):
        base = base[: -len("/openai/v1")] + "/v1"
    return base or "https://api.proxyapi.ru/v1"


def _build_llm(stage: str) -> LLM:
    # provider="openai" + base_url прокси: имя модели с префиксом вендора уходит на ProxyAPI как есть,
    # а не на нативный API DeepSeek/Anthropic в обход прокси.
    model = _stage_model(stage)
    return LLM(
        model=model,
        provider="openai",
        base_url=_unified_api_base(),
        api_key=os.getenv("OPENAI_API_KEY"),
        context_window_size=MODEL_CONTEXT_WINDOWS.get(model, DEFAULT_CONTEXT_WINDOW),
    )


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------

def _save_candles(ticker: str, period: str):
    """Скачивает дневные свечи через yfinance и сохраняет в data/.

    Возвращает (df, csv_path, stats, error). При ошибке df, csv_path, stats равны None.
    """
    try:
        raw = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False, threads=False)
    except Exception as error:
        return None, None, None, f"не удалось скачать данные для {ticker}: {error}"
    if raw is None or raw.empty:
        return None, None, None, f"по тикеру {ticker} нет данных за период {period} (проверь правильность тикера)"

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns.name = None
    columns = ["Open", "High", "Low", "Close", "Volume"]
    missing_columns = [column for column in columns if column not in raw.columns]
    if missing_columns:
        return None, None, None, f"в ответе Yahoo Finance нет колонок {missing_columns}"

    raw = raw[columns].copy()
    raw.index = pd.to_datetime(raw.index)
    if raw.index.tz is not None:
        raw.index = raw.index.tz_localize(None)
    raw.index.name = "Date"
    raw = raw.apply(pd.to_numeric, errors="coerce")

    missing = int(raw["Close"].isna().sum())
    duplicates = int(raw.index.duplicated().sum())
    raw = raw.dropna(subset=["Close"])
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    if raw.empty:
        return None, None, None, f"по тикеру {ticker} не осталось валидных баров"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / f"{ticker}_{period}_1d.csv"
    raw.to_csv(csv_path)
    return raw, csv_path, {"missing": missing, "duplicates": duplicates}, None


@tool("fetch_ohlcv")
def fetch_ohlcv(ticker: str = TICKER, period: str = PERIOD) -> str:
    """Скачивает дневные исторические котировки (OHLCV, дивиденды и сплиты учтены) через Yahoo Finance,
    сохраняет их в CSV и возвращает сводку: число баров, диапазон дат, пропуски, последнюю цену закрытия,
    доходность buy & hold за период, среднюю дневную доходность, годовую волатильность, максимальную
    просадку buy & hold, а также первые 3 и последние 5 баров.

    Параметры:
    - ticker: тикер Yahoo Finance, например SPY, AAPL, MSFT, QQQ, BRK-B, ^GSPC;
    - period: 6mo, 1y, 2y, 3y, 5y, 10y или max.
    """
    try:
        ticker = _normalize_ticker(ticker)
        period = _normalize_period(period)
    except ValueError as error:
        return f"Ошибка: {error}"

    df, csv_path, stats, error = _save_candles(ticker, period)
    if error:
        return f"Ошибка: {error}"

    close = df["Close"]
    daily_returns = (close / close.shift(1) - 1.0).fillna(0.0)
    total_return = float(close.iloc[-1] / close.iloc[0] - 1.0)
    mean_daily = float(daily_returns.mean())
    volatility = float(daily_returns.std(ddof=1) * math.sqrt(252.0)) if len(daily_returns) > 1 else float("nan")
    equity = close / close.iloc[0]
    max_drawdown = float((equity / equity.cummax() - 1.0).min())

    lines = [
        f"Данные сохранены: {csv_path.relative_to(BASE_DIR)}",
        f"Тикер: {ticker} | Период: {period} | Баров: {len(df)} | Диапазон: {df.index[0].date()} — {df.index[-1].date()}",
        f"Пропуски в исходных данных: {stats['missing']} | Дубликаты дат: {stats['duplicates']}",
        f"Последняя цена закрытия: {float(close.iloc[-1]):.2f}",
        f"Доходность buy & hold за период: {total_return * 100:+.2f}%",
        f"Средняя дневная доходность: {mean_daily * 100:+.3f}% | Годовая волатильность: {volatility * 100:.2f}%",
        f"Макс. просадка buy & hold: {max_drawdown * 100:.2f}%",
        "",
        "Первые 3 бара:",
        df.head(3).round(2).to_string(),
        "",
        "Последние 5 баров:",
        df.tail(5).round(2).to_string(),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Бэктест: код стратегии исполняется в отдельном изолированном процессе Python
# ---------------------------------------------------------------------------

_RUNNER_CODE = r'''
import sys, json, io, math, contextlib
import pandas as pd
import numpy as np

real_stdout = sys.stdout


def finish(payload):
    real_stdout.write(json.dumps(payload, ensure_ascii=False))
    real_stdout.flush()


def fail(message, buf=None):
    finish({"error": message, "stdout": buf.getvalue()[-3000:] if buf is not None else ""})
    sys.exit(0)


def trade_returns(strat, pos):
    result = []
    in_trade = False
    current = 1.0
    for s, p in zip(strat, pos):
        if p > 0.0:
            if not in_trade:
                in_trade = True
                current = 1.0
            current *= (1.0 + s)
        elif in_trade:
            in_trade = False
            result.append(current - 1.0)
    if in_trade:
        result.append(current - 1.0)
    return result


def compute_metrics(r, pos, strat):
    n = int(len(r))
    if n == 0:
        return {"bars": 0}
    nan = float("nan")
    r_np = r.to_numpy(dtype=float)
    pos_np = pos.to_numpy(dtype=float)
    strat_np = strat.to_numpy(dtype=float)
    equity = np.cumprod(1.0 + strat_np)
    bench = np.cumprod(1.0 + r_np)
    years = n / 252.0
    final_eq = float(equity[-1])
    bh_final = float(bench[-1])
    cagr = final_eq ** (1.0 / years) - 1.0 if (years > 0 and final_eq > 0) else nan
    bh_cagr = bh_final ** (1.0 / years) - 1.0 if (years > 0 and bh_final > 0) else nan
    mean_d = float(strat_np.mean())
    std_d = float(strat_np.std(ddof=1)) if n > 1 else nan
    vol = std_d * math.sqrt(252.0) if n > 1 else nan
    sharpe = mean_d / std_d * math.sqrt(252.0) if (n > 1 and std_d > 0) else nan
    downside_dev = float(np.sqrt(np.mean(np.minimum(strat_np, 0.0) ** 2)) * math.sqrt(252.0))
    sortino = mean_d * 252.0 / downside_dev if downside_dev > 0 else nan
    max_dd = float((equity / np.maximum.accumulate(equity) - 1.0).min())
    bh_max_dd = float((bench / np.maximum.accumulate(bench) - 1.0).min())
    calmar = cagr / abs(max_dd) if (max_dd < 0 and math.isfinite(cagr)) else nan
    trades = trade_returns(strat_np, pos_np)
    win_rate = float(np.mean([t > 0 for t in trades])) if trades else nan
    avg_trade = float(np.mean(trades)) if trades else nan
    return {
        "bars": n,
        "total_return": float(final_eq - 1.0),
        "bh_return": float(bh_final - 1.0),
        "cagr": float(cagr),
        "bh_cagr": float(bh_cagr),
        "vol": float(vol),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_dd": float(max_dd),
        "bh_max_dd": float(bh_max_dd),
        "calmar": float(calmar),
        "trades": len(trades),
        "win_rate": float(win_rate),
        "avg_trade": float(avg_trade),
        "exposure": float(np.mean(pos_np > 0)),
    }


csv_path, oos_frac, fee = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
strategy_code = sys.stdin.read()

try:
    df = pd.read_csv(csv_path, parse_dates=["Date"]).set_index("Date").sort_index()
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
except Exception as error:
    fail(f"не удалось прочитать данные бэктеста: {error}")

ALLOWED_MODULES = {"pandas", "numpy", "math"}


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"импорт модуля '{name}' запрещён: разрешены только pandas, numpy и math")
    return __import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "divmod": divmod,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int, "len": len,
    "list": list, "map": map, "max": max, "min": min, "pow": pow, "print": print,
    "range": range, "reversed": reversed, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip, "isinstance": isinstance,
    "ValueError": ValueError, "TypeError": TypeError, "Exception": Exception,
    "True": True, "False": False, "None": None,
}
ns = {
    "__builtins__": dict(SAFE_BUILTINS, __import__=guarded_import),
    "__name__": "__strategy__",
    "pd": pd, "np": np, "math": math, "pandas": pd, "numpy": np,
}

buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(strategy_code, "<strategy>", "exec"), ns)
except SyntaxError as error:
    fail(f"синтаксическая ошибка в коде стратегии: {error}", buf)
except Exception as error:
    fail(f"ошибка при выполнении кода стратегии: {type(error).__name__}: {error}", buf)

fn = ns.get("generate_positions")
if not callable(fn):
    fail("в коде не найдена функция generate_positions(df). Определите её на верхнем уровне модуля.", buf)

try:
    with contextlib.redirect_stdout(buf):
        raw = fn(df.copy())
except Exception as error:
    fail(f"ошибка в generate_positions(df): {type(error).__name__}: {error}", buf)

if isinstance(raw, pd.DataFrame) and raw.shape[1] == 1:
    raw = raw.iloc[:, 0]
if isinstance(raw, (list, tuple, np.ndarray)):
    raw = pd.Series(list(raw))
if not isinstance(raw, pd.Series):
    fail(f"generate_positions(df) должна вернуть pd.Series (0..1), а вернула {type(raw).__name__}.", buf)
if len(raw) != len(df):
    fail(f"длина ряда позиций ({len(raw)}) не совпадает с числом баров ({len(df)}). Верните ряд той же длины, что и df, без dropna.", buf)

try:
    values = raw.to_numpy(dtype=float)
except Exception as error:
    fail(f"ряд позиций должен содержать числа: {error}", buf)

if not np.all(np.isfinite(values)):
    fail("ряд позиций содержит NaN или бесконечность (часто из-за rolling-индикаторов в начале ряда). Примените .fillna(0.0).", buf)
if values.min() < -1e-9 or values.max() > 1.0 + 1e-9:
    fail(f"позиции должны быть в диапазоне [0, 1] (long-only, без коротких позиций и плеча). Получено: min={values.min():.3f}, max={values.max():.3f}.", buf)

positions = pd.Series(np.clip(values, 0.0, 1.0), index=df.index)
close = df["Close"].astype(float)
r = (close / close.shift(1) - 1.0).fillna(0.0)
pos = positions.shift(1).fillna(0.0)  # сигнал исполняется на следующем баре
turnover = pos.diff().fillna(pos.iloc[0]).abs()
strat = pos * r - turnover * fee

cut = max(1, min(len(df) - 1, int(round(len(df) * (1.0 - oos_frac)))))
payload = {
    "ok": True,
    "stdout": buf.getvalue()[-3000:],
    "start": str(df.index[0].date()),
    "end": str(df.index[-1].date()),
    "bars": int(len(df)),
    "fee_bps": fee * 10000.0,
    "position_changes": int((positions.diff().abs() > 1e-9).sum()),
    "max_position": float(positions.max()),
    "full": compute_metrics(r, pos, strat),
    "in_sample": compute_metrics(r.iloc[:cut], pos.iloc[:cut], strat.iloc[:cut]),
    "out_of_sample": compute_metrics(r.iloc[cut:], pos.iloc[cut:], strat.iloc[cut:]),
}
finish(payload)
'''


def _fmt_pct(value, signed: bool = True) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "н/д"
    return f"{value * 100:+.2f}%" if signed else f"{value * 100:.2f}%"


def _fmt_num(value, digits: int = 2) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "н/д"
    return f"{value:.{digits}f}"


def _format_report(ticker: str, period: str, payload: dict) -> str:
    full, in_sample, out_sample = payload["full"], payload["in_sample"], payload["out_of_sample"]
    rows = [
        ("Баров", lambda m: str(m.get("bars", 0))),
        ("Доходность стратегии", lambda m: _fmt_pct(m.get("total_return"))),
        ("Доходность buy & hold", lambda m: _fmt_pct(m.get("bh_return"))),
        ("CAGR стратегии", lambda m: _fmt_pct(m.get("cagr"))),
        ("CAGR buy & hold", lambda m: _fmt_pct(m.get("bh_cagr"))),
        ("Годовая волатильность", lambda m: _fmt_pct(m.get("vol"), signed=False)),
        ("Sharpe", lambda m: _fmt_num(m.get("sharpe"))),
        ("Sortino", lambda m: _fmt_num(m.get("sortino"))),
        ("Max drawdown стратегии", lambda m: _fmt_pct(m.get("max_dd"))),
        ("Max drawdown buy & hold", lambda m: _fmt_pct(m.get("bh_max_dd"))),
        ("Calmar", lambda m: _fmt_num(m.get("calmar"))),
        ("Сделок (входов)", lambda m: str(m.get("trades", 0))),
        ("Доля прибыльных сделок", lambda m: _fmt_pct(m.get("win_rate"), signed=False)),
        ("Средняя сделка", lambda m: _fmt_pct(m.get("avg_trade"))),
        ("Время в рынке", lambda m: _fmt_pct(m.get("exposure"), signed=False)),
    ]
    lines = [
        f"### Результат бэктеста: {ticker} | период {period} | {payload['start']} — {payload['end']} | баров: {payload['bars']}",
        f"Комиссия: {payload['fee_bps']:.1f} б.п. за единицу оборота (покупка или продажа). Сигнал исполняется на следующем баре после расчёта.",
        "",
        "| Метрика | Весь период | In-sample (первые 80%) | Out-of-sample (последние 20%) |",
        "|---|---:|---:|---:|",
    ]
    for name, formatter in rows:
        lines.append(f"| {name} | {formatter(full)} | {formatter(in_sample)} | {formatter(out_sample)} |")
    lines.append("")
    lines.append(
        f"Смен позиции за весь период: {payload['position_changes']} | "
        f"Максимальная позиция: {payload['max_position']:.2f}"
    )
    stdout = (payload.get("stdout") or "").strip()
    if stdout:
        lines.extend(["", "Вывод print() из кода стратегии:", stdout])
    return "\n".join(lines)


@tool("run_backtest")
def run_backtest(strategy_code: str, ticker: str = TICKER, period: str = PERIOD) -> str:
    """Запускает бэктест торговой стратегии на дневных данных Yahoo Finance и возвращает таблицу метрик.

    Контракт кода стратегии:
    - Определите на верхнем уровне функцию generate_positions(df): она принимает DataFrame df и возвращает
      pd.Series из чисел от 0 до 1 той же длины, что и df (желаемая доля капитала: 0 — вне рынка, 1 — весь
      капитал в активе; long-only, без коротких позиций и плеча).
    - df: дневные бары, индекс DatetimeIndex (даты), колонки Open, High, Low, Close, Volume (цены скорректированы).
    - Заглядывание в будущее запрещено: решение на день t принимается только по данным до дня t включительно.
      Движок сам сдвигает позиции на 1 день вперёд (исполнение на следующем баре), поэтому возвращайте сигнал
      по данным текущего дня без ручного shift.
    - В ряду позиций не должно быть NaN (используйте .fillna(0.0) после rolling-индикаторов).
    - Разрешены только модули pandas, numpy и math (без os, sys, файлов и сети). print() можно — вывод попадёт в отчёт.
    - Комиссия 5 б.п. (0.0005) с единицы оборота (за покупку и за продажу) учитывается автоматически.
    - Если в коде или контракте ошибка, инструмент вернёт текст ОШИБКИ с причиной — исправьте код и вызовите снова.

    Что возвращает: markdown-таблицу метрик за весь период, in-sample (первые 80% баров) и out-of-sample
    (последние 20%): доходность, CAGR, волатильность, Sharpe, Sortino, max drawdown, Calmar, число сделок,
    долю прибыльных сделок, среднюю сделку, время в рынке — в сравнении с buy & hold.

    Пример корректного кода:
        def generate_positions(df):
            fast = df["Close"].rolling(20).mean()
            slow = df["Close"].rolling(50).mean()
            return (fast > slow).astype(float)

    Параметры: ticker — тикер Yahoo Finance (SPY, AAPL, QQQ, ...); period — 6mo, 1y, 2y, 3y, 5y, 10y или max.
    """
    try:
        ticker = _normalize_ticker(ticker)
        period = _normalize_period(period)
    except ValueError as error:
        return f"ОШИБКА: {error}"
    if not strategy_code or not str(strategy_code).strip():
        return "ОШИБКА: пустой код стратегии. Определите функцию generate_positions(df)."

    csv_path = DATA_DIR / f"{ticker}_{period}_1d.csv"
    if not csv_path.exists():
        _, csv_path, _, error = _save_candles(ticker, period)
        if error:
            return f"ОШИБКА загрузки данных: {error}"

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-c", _RUNNER_CODE, str(csv_path), str(OOS_FRACTION), str(FEE)],
            input=str(strategy_code),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=BACKTEST_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return (
            f"ОШИБКА: выполнение стратегии заняло больше {BACKTEST_TIMEOUT} секунд и было остановлено. "
            "Упростите код (избегайте циклов по строкам)."
        )
    except Exception as error:
        return f"ОШИБКА запуска бэктеста: {error}"

    if proc.returncode != 0:
        details = (proc.stderr or proc.stdout or "").strip()[-1500:]
        return f"ОШИБКА: процесс бэктеста завершился с кодом {proc.returncode}.\n{details}"
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return (
            "ОШИБКА: не удалось разобрать ответ бэктеста.\n"
            f"stdout: {proc.stdout[:500]}\nstderr: {proc.stderr[:500]}"
        )
    if payload.get("error"):
        stdout = (payload.get("stdout") or "").strip()
        message = f"ОШИБКА: {payload['error']}"
        if stdout:
            message += f"\nВывод print() перед ошибкой:\n{stdout}"
        return message
    return _format_report(ticker, period, payload)


# ---------------------------------------------------------------------------
# Агенты
# ---------------------------------------------------------------------------

data_engineer = Agent(
    role="Инженер рыночных данных",
    goal="Загружать исторические котировки и давать честную сводку качества и свойств рыночных данных",
    backstory=(
        "Вы — инженер данных количественного фонда. Аккуратно работаете с временными рядами, "
        "проверяете пропуски и аномалии и никогда не выдумываете цифры."
    ),
    llm=_build_llm("DATA"),
    verbose=True,
)

quant = Agent(
    role="Квант-исследователь",
    goal="Формулировать простые проверяемые торговые гипотезы и превращать их в однозначные правила",
    backstory=(
        "Вы — квант-исследователь с опытом построения трендовых стратегий и стратегий возврата к среднему. "
        "Знаете, что простая стратегия с ясной логикой проверяется честнее сложной, и избегаете заглядывания в будущее."
    ),
    llm=_build_llm("HYPOTHESIS"),
    verbose=True,
)

backtest_dev = Agent(
    role="Разработчик бэктестера",
    goal="Реализовывать торговые правила в виде корректного кода и получать работающий бэктест",
    backstory=(
        "Вы — Python-разработчик, который переводит спецификации стратегий в код на pandas, "
        "умеете читать метрики бэктеста и исправлять ошибки в коде."
    ),
    llm=_build_llm("BACKTEST"),
    verbose=True,
)

risk_manager = Agent(
    role="Риск-менеджер",
    goal="Критически проверять результаты бэктеста на устойчивость и переобучение и выносить обоснованный вердикт",
    backstory=(
        "Вы — независимый риск-менеджер. Ваша задача — искать слабые места стратегии, а не подтверждать её красоту: "
        "смотрите на out-of-sample, число сделок, просадки и издержки."
    ),
    llm=_build_llm("RISK"),
    verbose=True,
)


# ---------------------------------------------------------------------------
# Задачи
# ---------------------------------------------------------------------------

task_data = Task(
    description=(
        f"Получить исторические дневные котировки {TICKER} за период {PERIOD} с помощью инструмента fetch_ohlcv "
        f"(вызови его с ticker='{TICKER}', period='{PERIOD}'). "
        "Затем по полученной сводке опиши рынок: диапазон дат и число баров, общую доходность и тренд "
        "(рост или падение за период), годовую волатильность, максимальную просадку buy & hold, наличие пропусков, "
        "последнюю цену. Не выдумывай цифры — используй только то, что вернул инструмент."
    ),
    expected_output=(
        "Сводка по данным: тикер, период, число баров, диапазон дат, последняя цена, "
        "доходность buy & hold за период, годовая волатильность, макс. просадка buy & hold, пропуски, путь к CSV-файлу."
    ),
    agent=data_engineer,
    tools=[fetch_ohlcv],
)

task_hypothesis = Task(
    description=(
        f"На основе сводки по рынку {TICKER} предложи ОДНУ простую, проверяемую на дневных данных торговую стратегию "
        "(трендовая, возврат к среднему, пробой канала и т.п.). Сформулируй: название; идею — на каком рыночном "
        "эффекте она основана; список индикаторов с точными параметрами; точные правила входа, выхода и размер "
        "позиции (long-only, доля капитала от 0 до 1). Стратегия должна быть способна совершать сделки на выбранном "
        "периоде (ориентир — не меньше 10 входов) и не использовать заглядывание в будущее: решение на день t "
        "принимается только по данным до дня t включительно. В конце приведи эскиз функции generate_positions(df) на pandas."
    ),
    expected_output=(
        "Спецификация стратегии: название, гипотеза, индикаторы и параметры, правила входа/выхода и управления позицией, "
        "эскиз кода generate_positions(df)."
    ),
    agent=quant,
    context=[task_data],
)

task_backtest = Task(
    description=(
        "Реализуй стратегию из спецификации в виде Python-кода для инструмента run_backtest. "
        "Код должен определять функцию generate_positions(df), использовать только pandas, numpy и math, "
        "не содержать чтения файлов и сетевых вызовов. Вызови "
        f"run_backtest(strategy_code=..., ticker='{TICKER}', period='{PERIOD}'). "
        "Если инструмент вернул ОШИБКУ — исправь код и вызови инструмент снова (до 4 попыток). "
        "Если стратегия не совершает сделок или выглядит сломанной (например, позиция всегда 0) — упрости или поправь "
        "правила и повтори. В ответе приведи финальный код стратегии целиком (в блоке ```python ... ```) и полную "
        "таблицу метрик из run_backtest без искажений."
    ),
    expected_output=(
        "Финальный код стратегии (блок ```python ... ```) и полный отчёт бэктеста из run_backtest: таблица метрик "
        "(весь период, in-sample, out-of-sample), число смен позиции, вывод print(), если он был."
    ),
    agent=backtest_dev,
    context=[task_data, task_hypothesis],
    tools=[run_backtest],
)

task_risk = Task(
    description=(
        "Выступи в роли независимого риск-менеджера и критически оцени стратегию из бэктеста:\n"
        "1) сравни in-sample и out-of-sample метрики — есть ли признаки переобучения;\n"
        "2) проверь статистическую значимость: число сделок, долю прибыльных, среднюю сделку, Sharpe, max drawdown;\n"
        "3) сравни стратегию с buy & hold — даёт ли она преимущество с учётом комиссии;\n"
        f"4) прогони тот же код стратегии через run_backtest на другом периоде: сначала с ticker='{TICKER}', period='2y', "
        "затем, если период 2y уже используется или данных мало, с period='1y' — устойчив ли результат во времени;\n"
        "5) перечисли ключевые риски и ограничения бэктеста (один инструмент, один период, издержки, проскальзывание, "
        "отсутствие учёта налогов и т.п.).\n"
        "В конце дай вердикт строго одним из трёх: «Жизнеспособна для дальнейшего исследования», "
        "«Требует доработки» или «Отклонить», с обоснованием в 2–4 предложениях. "
        "Обязательно добавь дисклеймер: это учебный бэктест, а не инвестиционная рекомендация."
    ),
    expected_output=(
        "Мемо риск-менеджера: оценка переобучения (in-sample vs out-of-sample), статистика сделок, сравнение с buy & hold, "
        "результаты проверки на других периодах, список рисков, итоговый вердикт и дисклеймер."
    ),
    agent=risk_manager,
    tools=[run_backtest],
    context=[task_hypothesis, task_data, task_backtest],
)


crew = Crew(
    agents=[data_engineer, quant, backtest_dev, risk_manager],
    tasks=[task_data, task_hypothesis, task_backtest, task_risk],
    verbose=True,
    process=Process.sequential,
)


if __name__ == "__main__":
    print(
        "Модели по этапам: "
        + ", ".join(f"{STAGE_TITLES[stage]}={_stage_model(stage)}" for stage in DEFAULT_MODELS)
    )
    result = crew.kickoff()
    report_text = getattr(result, "raw", None) or str(result)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"algo_report_{TICKER}_{PERIOD}.md"
    report_path.write_text(report_text, encoding="utf-8")
    # CrewAI печатает финальный ответ в отдельном потоке шины событий уже после возврата kickoff(),
    # поэтому даём ему договорить, чтобы не смешивать свой вывод с его рамкой.
    sys.stdout.flush()
    time.sleep(1.0)
    usage = getattr(result, "token_usage", None)
    if usage:
        print(
            "Токены за прогон: "
            f"вход {getattr(usage, 'prompt_tokens', '?')}, выход {getattr(usage, 'completion_tokens', '?')}, "
            f"запросов {getattr(usage, 'successful_requests', '?')}"
        )
    print(f"Отчёт сохранён: {report_path}")
