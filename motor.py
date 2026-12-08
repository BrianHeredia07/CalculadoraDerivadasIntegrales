"""Motor: lee funciones escritas por el usuario, integra por partes (regla ALPES/LIATE) y deriva."""
import re, queue, warnings
import multiprocessing as mp
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq
from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                        implicit_multiplication_application, convert_xor)

x = sp.Symbol("x", real=True)

# Nombres permitidos (todo lo demás se rechaza: así nadie puede ejecutar código arbitrario)
NOMBRES = {
    "x": x, "e": sp.E, "pi": sp.pi,
    "sin": sp.sin, "sen": sp.sin, "cos": sp.cos, "tan": sp.tan, "tg": sp.tan,
    "cot": sp.cot, "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "arcsin": sp.asin, "arcsen": sp.asin,
    "acos": sp.acos, "arccos": sp.acos,
    "atan": sp.atan, "arctan": sp.atan, "arctg": sp.atan,
    "sinh": sp.sinh, "senh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "ln": sp.log, "log": sp.log, "log10": (lambda t: sp.log(t, 10)),
    "sqrt": sp.sqrt, "raiz": sp.sqrt, "abs": sp.Abs,
}
TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)


# ------------------------------------------------------------------ lectura
def limpiar(txt):
    s = (txt or "").strip().lower()
    if not s:
        raise ValueError("Escribe una función.")
    if len(s) > 200:
        raise ValueError("La expresión es demasiado larga (máximo 200 caracteres).")
    if "=" in s:
        raise ValueError("Escribe solo la expresión, sin '='. Ejemplo: x*exp(x) (no f(x)=x*exp(x)).")
    s = (s.replace("^", "**").replace("−", "-").replace("–", "-").replace("×", "*")
          .replace("·", "*").replace("÷", "/").replace(",", "."))
    if not re.fullmatch(r"[0-9a-z_+\-*/().\s]+", s):
        raise ValueError("Hay símbolos no permitidos. Usa solo números, la variable x, + - * / ^ y paréntesis. "
                         "Para valor absoluto escribe abs(x), no |x|.")
    desconocidos = sorted({t for t in re.findall(r"[a-z_][a-z_0-9]*", s) if t not in NOMBRES})
    if desconocidos:
        raise ValueError(f"No reconozco: {', '.join(desconocidos)}. Revisa que cada función lleve paréntesis "
                         "(sin(2*x), no sin2x) y que separes con * (x*exp(x), no xexp(x)). "
                         "La única variable permitida es x.")
    if re.search(r"\*\*\s*\(?\s*\d{4,}", s):
        raise ValueError("Exponente demasiado grande.")
    return s


def parsear(txt):
    s = limpiar(txt)
    try:
        expr = sp.sympify(parse_expr(s, local_dict=NOMBRES, transformations=TRANS))
    except Exception:
        raise ValueError("No pude interpretar la expresión. Revisa los paréntesis y los operadores "
                         "(por ejemplo, no dejes un * o un ^ sin su segundo valor).")
    if expr.free_symbols - {x}:
        raise ValueError("Solo se permite la variable x.")
    if expr.has(sp.zoo, sp.nan, sp.oo):
        raise ValueError("La expresión no es válida (división entre cero o infinito).")
    return expr


def constante(txt, nombre):
    s = limpiar(txt)
    try:
        v = sp.sympify(parse_expr(s, local_dict=NOMBRES, transformations=TRANS))
        if v.free_symbols:
            raise ValueError
        float(sp.N(v))
    except Exception:
        raise ValueError(f"El límite {nombre} debe ser un número, por ejemplo 2, 0.5, pi/2, e o sqrt(2).")
    return v


def evaluar(expr, xs):
    """Evalúa sobre un arreglo; nan donde no está definida."""
    try:
        g = sp.lambdify(x, expr, ["scipy", "numpy"])
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y = np.asarray(g(xs), dtype=float) * np.ones_like(xs)
        return np.where(np.isfinite(y), y, np.nan)
    except Exception:
        return np.full_like(xs, np.nan, dtype=float)


# --------------------------------------------------- integración por partes
def rango(f):
    """ALPES: Arco(0) < Logaritmo(1) < Polinomio/algebraica(2) < Exponencial(3) < Seno/Coseno(4)."""
    if f.has(sp.asin, sp.acos, sp.atan):
        return 0
    if f.has(sp.log):
        return 1
    if f.has(sp.sin, sp.cos):
        return 4
    if f.has(sp.exp):
        return 3
    return 2


_ESPECIALES = (sp.Integral, sp.erf, sp.erfi, sp.erfc, sp.Ei, sp.li, sp.Si, sp.Ci,
               sp.Shi, sp.Chi, sp.expint, sp.fresnels, sp.fresnelc, sp.uppergamma, sp.lowergamma)


def _elemental(e):
    return not e.has(*_ESPECIALES)


def _seguir(actual):
    rs = [rango(g) for g in sp.Mul.make_args(actual)]
    return len(set(rs)) >= 2 or min(rs) < 2


def _integrar(e):
    return sp.integrate(e, x)


def _termino(term, max_iter=6):
    coef, actual = term.as_independent(x, as_Add=False)
    c0, base, total, pasos, ciclo = coef, actual, sp.Integer(0), [], None
    metodo = "partes"
    for _ in range(max_iter):
        if actual == 0:
            F = total
            break
        if not _seguir(actual):
            F = total + coef * _integrar(actual)
            break
        factores = list(sp.Mul.make_args(actual))
        if len(factores) == 1:
            cands = [(factores[0], sp.Integer(1))]
        else:
            orden = sorted(range(len(factores)), key=lambda j: rango(factores[j]))
            cands = [(factores[j], sp.Mul(*[g for i, g in enumerate(factores) if i != j])) for j in orden]
        elegido = None
        for u, dv in cands:
            v = _integrar(dv)
            if _elemental(v):
                elegido = (u, dv, v)
                break
        if elegido is None:
            pasos, metodo = [], "fallback"
            F = _integrar(term)
            break
        u, dv, v = elegido
        du = sp.diff(u, x)
        total += coef * u * v
        nuevo = sp.simplify(v * du)
        c, resto = nuevo.as_independent(x, as_Add=False)
        pasos.append(dict(integral=actual, u=u, dv=dv, du=du, v=v, resto=nuevo))
        coef, actual = -coef * c, resto
        if actual != 0:
            r = sp.simplify(actual / base)
            if r.is_number and r.is_finite:
                k = sp.simplify(coef * r / c0)   # I = total + k·I
                if k != 1:
                    ciclo = dict(total=sp.simplify(total), k=k)
                    F = total / (1 - k)
                    break
    else:
        pasos, metodo = [], "fallback"
        F = _integrar(term)
    if metodo == "partes" and not pasos:
        metodo = "directa"
    return dict(termino=term, pasos=pasos, ciclo=ciclo, metodo=metodo, F=F)


def por_partes(f):
    grupos = [_termino(t) for t in sp.Add.make_args(sp.expand(f))]
    F = sp.simplify(sum(g["F"] for g in grupos))
    return dict(F=F, grupos=grupos, elemental=_elemental(F))


# ------------------------------------------------------------- derivadas
def reglas(f):
    r = []
    if f.is_Add:
        r.append("Suma: se deriva término a término.")
    dep = [g for g in sp.Mul.make_args(f) if g.has(x)]
    if f.is_Mul and len(dep) > 1:
        if any(g.is_Pow and g.exp.is_negative for g in dep):
            r.append("Regla del cociente: (u/v)' = (u'v − uv')/v².")
        r.append("Regla del producto: (u·v)' = u'v + uv'.")
    if any(fn.args[0] != x for fn in f.atoms(sp.Function) if fn.args) or \
       any(p.is_Pow and p.base != x and p.base.has(x) for p in f.atoms(sp.Pow)):
        r.append("Regla de la cadena: (g(h(x)))' = g'(h(x))·h'(x).")
    if any(p.is_Pow and p.base == x for p in f.atoms(sp.Pow)) or f == x:
        r.append("Regla de la potencia: (xⁿ)' = n·xⁿ⁻¹.")
    return r or ["Derivada directa de una función básica."]


def _criticos(f, d1, d2, lo, hi):
    xs = np.linspace(lo, hi, 1000)
    y = evaluar(d1, xs)
    out = []
    g1 = sp.lambdify(x, d1, ["scipy", "numpy"])
    for i in range(len(xs) - 1):
        if np.isfinite(y[i]) and np.isfinite(y[i + 1]) and y[i] * y[i + 1] < 0:
            try:
                r = brentq(lambda t: float(g1(t)), xs[i], xs[i + 1])
                s = float(evaluar(d2, np.array([r]))[0])
                fr = float(evaluar(f, np.array([r]))[0])
                out.append((r, fr, "mínimo local" if s > 0 else "máximo local" if s < 0 else "posible inflexión"))
            except Exception:
                pass
    return out


def _constante_dif(a, b, xs):
    d = evaluar(a - b, xs)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return None
    return bool(d.max() - d.min() < 1e-6 * max(1.0, abs(d).max()))


# ------------------------------------------------------------ análisis total
def analizar(f_txt, a_txt, b_txt, definida, xmin, xmax):
    f = parsear(f_txt)
    out = dict(f=f, definida=definida)
    if definida:
        a, b = constante(a_txt, "inferior (a)"), constante(b_txt, "superior (b)")
        lo, hi = float(sp.N(a)), float(sp.N(b))
        if not lo < hi:
            raise ValueError("El límite inferior (a) debe ser menor que el superior (b).")
        m = 0.2 * (hi - lo)
        out.update(a=a, b=b, ventana=(lo - m, hi + m))
    else:
        if not xmin < xmax:
            raise ValueError("En el rango de la gráfica, el mínimo debe ser menor que el máximo.")
        out["ventana"] = (float(xmin), float(xmax))
    vlo, vhi = out["ventana"]
    grid = np.linspace(vlo, vhi, 60)

    # --- integral por partes
    res = por_partes(f)
    out["res"] = res
    F = res["F"]
    if definida:
        xs = np.linspace(lo, hi, 600)
        out["dominio_ok"] = bool(np.all(np.isfinite(evaluar(f, xs))))
        g = sp.lambdify(x, f, ["scipy", "numpy"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                firmada = quad(lambda t: float(g(t)), lo, hi, limit=200)[0]
                area = quad(lambda t: abs(float(g(t))), lo, hi, limit=200)[0]
            except Exception:
                firmada = area = float("nan")
        sym, num = None, float("nan")
        if res["elemental"]:
            try:
                sym = sp.simplify(F.subs(x, b) - F.subs(x, a))
                num = float(sp.N(sym))
            except Exception:
                sym, num = None, float("nan")
        usar_sym = np.isfinite(num) and (not np.isfinite(firmada) or abs(num - firmada) <= 1e-6 * max(1, abs(firmada)))
        valor = num if usar_sym else firmada
        out.update(valor_sym=sym if usar_sym else None,
                   valor_num=valor if np.isfinite(valor) else None,
                   area=area if np.isfinite(area) else None,
                   discrepancia=bool(np.isfinite(num) and np.isfinite(firmada) and not usar_sym))
    if res["elemental"]:
        dF = sp.simplify(sp.diff(F, x))
        out["dF"] = dF
        dif = evaluar(dF - f, grid)
        out["F_deriva_f"] = bool(np.nanmax(np.abs(dif)) < 1e-7) if np.isfinite(dif).any() else None

    # --- derivada
    try:
        d1 = sp.simplify(sp.diff(f, x))
        d2 = sp.simplify(sp.diff(d1, x))
        out.update(d1=d1, d2=d2, reglas=reglas(f), criticos=_criticos(f, d1, d2, vlo, vhi))
        inv = por_partes(d1)
        out["inv"] = inv
        out["inv_recupera"] = _constante_dif(inv["F"], f, grid) if inv["elemental"] else None
    except Exception as e:  # la derivada nunca debe tumbar el resto
        out["err_derivada"] = str(e)
    return out


def usos(f):
    u = [("Integral", "Acumula una cantidad que cambia: distancia a partir de la velocidad, ingreso total a partir del ingreso marginal, "
          "carga a partir de la corriente. La integral definida es el área con signo bajo la curva."),
         ("Derivada", "Mide la razón de cambio (pendiente): velocidad, costo marginal, rapidez de crecimiento. "
          "Donde f'(x)=0 hay máximos y mínimos, útil para optimizar.")]
    if len(sp.Mul.make_args(f)) > 1 or f.has(sp.log, sp.asin, sp.atan):
        u.append(("Integración por partes", "Se usa cuando el integrando es un producto de funciones de distinto tipo "
                  "(polinomio·exponencial, polinomio·trig, logaritmos, trig. inversas). Aparece en series de Fourier, "
                  "transformada de Laplace, momentos en probabilidad y vibraciones."))
    if f.has(sp.exp):
        u.append(("Exponenciales", "Crecimiento poblacional, interés compuesto, decaimiento radiactivo, concentración de un fármaco."))
    if f.has(sp.sin, sp.cos, sp.tan):
        u.append(("Seno / coseno", "Ondas, sonido, corriente alterna, péndulos y vibraciones mecánicas."))
    if f.has(sp.exp) and f.has(sp.sin, sp.cos):
        u.append(("Exponencial × senoidal", "Oscilaciones amortiguadas o amplificadas: circuitos RLC, suspensiones, resortes con fricción."))
    if f.has(sp.log):
        u.append(("Logaritmos", "Entropía e información, escalas de decibeles y Richter, costos con rendimientos decrecientes."))
    if f.has(sp.asin, sp.acos, sp.atan):
        u.append(("Trig. inversas", "Ángulos a partir de razones, geometría del círculo, fases en control y navegación."))
    if f.is_polynomial(x):
        u.append(("Polinomios", "Trayectorias, funciones de costo/ingreso, ajuste de curvas y optimización."))
    return u


# ------------------------------------------- ejecución con límite de tiempo
def _worker(q, args):
    try:
        q.put(("ok", analizar(*args)))
    except ValueError as e:
        q.put(("err", str(e)))
    except Exception as e:
        q.put(("err", f"No pude resolver esta función ({type(e).__name__}). Prueba con otra forma de escribirla."))


def ejecutar(f_txt, a_txt, b_txt, definida, xmin, xmax, segundos=40):
    """Corre analizar() en un proceso aparte para poder cortarlo si tarda demasiado."""
    args = (f_txt, a_txt, b_txt, definida, xmin, xmax)
    try:
        ctx = mp.get_context("fork")
    except ValueError:  # sistemas sin fork
        try:
            return "ok", analizar(*args)
        except ValueError as e:
            return "err", str(e)
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(q, args), daemon=True)
    p.start()
    try:
        r = q.get(timeout=segundos)
    except queue.Empty:
        p.terminate()
        return "timeout", f"La operación tardó más de {segundos} s y se canceló. Prueba con una función más simple."
    p.join(2)
    return r
