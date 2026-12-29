"""Tool registry with input validation: a calculator and two live JSON APIs."""
import ast
import json
import logging
import math
import operator
import urllib.error
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)


class ToolError(Exception):
    """Any expected tool failure: bad input, unknown tool or API error."""


# ---------- Math tool ----------
_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"sqrt": math.sqrt, "log": math.log, "log10": math.log10,
              "abs": abs, "round": round}


def _evaluate(node):
    """Walk the syntax tree and allow only arithmetic. eval() is never used."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ToolError("Power is too large")
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS and not node.keywords):
        return _FUNCTIONS[node.func.id](*[_evaluate(a) for a in node.args])
    raise ToolError("Only numbers, + - * / // % **, sqrt, log, log10, abs and round are allowed")


def calculator(expression: str) -> str:
    if len(expression) > 200:
        raise ToolError("Expression is too long (max 200 characters)")
    try:
        result = _evaluate(ast.parse(expression, mode="eval").body)
        if isinstance(result, complex) or not math.isfinite(result):
            raise ToolError("Result is not a finite real number")
        return str(result)
    except ToolError:
        raise
    except SyntaxError:
        raise ToolError(f"Invalid expression: {expression!r}")
    except (ArithmeticError, ValueError, TypeError) as exc:
        raise ToolError(f"Math error: {exc}")


# ---------- API tools ----------
def fetch_json(url: str, params: dict) -> dict:
    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    log.info("GET %s", full_url)
    request = urllib.request.Request(full_url, headers={"User-Agent": "react-agent/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise ToolError(f"API returned HTTP {exc.code}")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ToolError(f"API request failed: {exc}")


def make_weather(fetch):
    def weather(city: str) -> str:
        found = fetch("https://geocoding-api.open-meteo.com/v1/search",
                      {"name": city, "count": 1}).get("results")
        if not found:
            raise ToolError(f"City not found: {city!r}. Use a plain city name, e.g. 'Lahore'")
        place = found[0]
        data = fetch("https://api.open-meteo.com/v1/forecast", {
            "latitude": place["latitude"], "longitude": place["longitude"],
            "current": "temperature_2m,wind_speed_10m",
        })
        current = data.get("current")
        if not current:
            raise ToolError("Weather API sent no current data")
        return (f"{place['name']}: temperature {current['temperature_2m']} C, "
                f"wind {current['wind_speed_10m']} km/h")
    return weather


def make_exchange_rate(fetch):
    def exchange_rate(base: str, target: str) -> str:
        base, target = base.strip().upper(), target.strip().upper()
        for code in (base, target):
            if len(code) != 3 or not code.isalpha():
                raise ToolError(f"{code!r} is not a 3-letter currency code, e.g. USD or PKR")
        # open.er-api.com is free, needs no key and includes PKR.
        data = fetch(f"https://open.er-api.com/v6/latest/{base}", {})
        if data.get("result") != "success":
            raise ToolError(f"Unknown base currency: {base}")
        if target not in data["rates"]:
            raise ToolError(f"Unknown target currency: {target}")
        return f"1 {base} = {data['rates'][target]} {target}"
    return exchange_rate


# ---------- Registry ----------
class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, name, function, parameters, description):
        self._tools[name] = (function, parameters, description)

    def describe(self) -> str:
        return "\n".join(
            f"- {name}: {desc} Input keys: {', '.join(params)}"
            for name, (_, params, desc) in self._tools.items())

    def run(self, name: str, arguments: dict) -> str:
        if name not in self._tools:
            raise ToolError(f"Unknown tool {name!r}. Available: {', '.join(self._tools)}")
        function, parameters, _ = self._tools[name]
        if not isinstance(arguments, dict) or set(arguments) != set(parameters):
            raise ToolError(f"{name} needs exactly these input keys: {', '.join(parameters)}")
        for key, value in arguments.items():
            if not isinstance(value, str) or not value.strip():
                raise ToolError(f"Input {key!r} must be a non-empty string")
        try:
            return function(**arguments)
        except ToolError:
            raise
        except Exception as exc:  # e.g. an API changed its response shape
            log.exception("Tool %s crashed", name)
            raise ToolError(f"{name} failed: {type(exc).__name__}: {exc}")


def build_registry(fetch=fetch_json) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("calculator", calculator, ["expression"],
                      "Evaluates an arithmetic expression.")
    registry.register("weather", make_weather(fetch), ["city"],
                      "Current weather of a city.")
    registry.register("exchange_rate", make_exchange_rate(fetch), ["base", "target"],
                      "Live exchange rate between two currency codes.")
    return registry


def flaky(fetch, failures: int):
    """Fault injection: the first `failures` API requests raise an error."""
    remaining = [failures]

    def wrapper(url, params):
        if remaining[0] > 0:
            remaining[0] -= 1
            raise ToolError("API returned HTTP 503 (temporarily unavailable)")
        return fetch(url, params)
    return wrapper
