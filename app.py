import html
import numpy as np
import sympy as sp
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import motor
from motor import x, evaluar

st.set_page_config(page_title="Integrales por partes y derivadas", page_icon="∫", layout="wide")
st.title("∫ Integrales por partes y derivadas")
st.caption("Escribe tu función, elige qué quieres hacer y obtén el resultado, los pasos, las gráficas y el proceso inverso.")

# ------------------------------------------------------------ guía de escritura
CSS = """<style>
.guia{width:100%;border-collapse:separate;border-spacing:0;border:1px solid rgba(128,128,128,.35);border-radius:12px;overflow:hidden;font-size:.95rem}
.guia th{background:linear-gradient(90deg,rgba(31,119,180,.30),rgba(44,160,44,.22));text-align:left;padding:.65rem .9rem;font-weight:700;letter-spacing:.02em}
.guia td{padding:.55rem .9rem;border-top:1px solid rgba(128,128,128,.2);vertical-align:middle}
.guia tr:nth-child(even) td{background:rgba(128,128,128,.07)}
.guia tr:hover td{background:rgba(31,119,180,.12)}
.guia td:first-child{font-weight:600;white-space:nowrap}
.guia code{background:rgba(31,119,180,.16);border:1px solid rgba(31,119,180,.35);border-radius:6px;padding:.1rem .45rem;font-size:.9em;margin-right:.25rem;white-space:nowrap}
.guia code.ej{background:rgba(44,160,44,.16);border-color:rgba(44,160,44,.4)}
.guia code.mal{background:rgba(214,39,40,.15);border-color:rgba(214,39,40,.45);text-decoration:line-through}
.guia code.bien{background:rgba(44,160,44,.16);border-color:rgba(44,160,44,.45)}
.guia .nota{opacity:.75;font-size:.85em}
.reglas{display:flex;gap:.6rem;flex-wrap:wrap;margin:.2rem 0 1rem}
.reglas span{background:rgba(128,128,128,.12);border:1px solid rgba(128,128,128,.3);border-radius:999px;padding:.3rem .8rem;font-size:.9rem}
</style>"""

FILAS = [
    ("➕", "Suma y resta", ["x + 1", "x - 3"], "x^2 + 2*x - 3", ""),
    ("✖️", "Multiplicación", ["*"], "2*x*cos(3*x)", "también vale 2x"),
    ("➗", "División", ["/"], "x/(x^2+1)", ""),
    ("⬆️", "Potencia", ["x^2", "x**2"], "x^3 + 2*x", ""),
    ("√", "Raíz", ["sqrt(x)", "x^(1/3)"], "sqrt(x)*ln(x)", ""),
    ("𝑒", "Exponencial eˣ", ["exp(x)", "e^x"], "x^2*exp(-x)", ""),
    ("π", "Constantes", ["e", "pi"], "x*sin(pi*x)", ""),
    ("〰️", "Seno, coseno, tangente", ["sin(x)", "cos(x)", "tan(x)"], "x*sen(2*x)", "también sen"),
    ("🌀", "Trig. inversas", ["asin(x)", "acos(x)", "atan(x)"], "x*atan(x)", "o arcsin, arccos, arctan"),
    ("📉", "Logaritmo natural", ["ln(x)", "log(x)"], "x^2*ln(x)", "ambos son ln"),
    ("🔟", "Logaritmo base 10", ["log10(x)"], "log10(x)*x", ""),
    ("🧮", "Valor absoluto", ["abs(x)"], "abs(x)*x", "no uses |x|"),
    ("🌊", "Hiperbólicas", ["sinh(x)", "cosh(x)", "tanh(x)"], "x*cosh(x)", ""),
]

ERRORES = [
    ("xexp(x)", "x*exp(x)", "separa con *"),
    ("sin2x", "sin(2*x)", "argumentos entre paréntesis"),
    ("e^2x", "e^(2*x)", "exponente con varios símbolos, entre paréntesis"),
    ("f(x) = x*exp(x)", "x*exp(x)", "solo la expresión, sin ="),
    ("ln x^2", "ln(x)^2  ó  ln(x^2)", "son cosas distintas"),
]


def _tabla(cabeza, filas):
    h = "".join(f"<th>{c}</th>" for c in cabeza)
    return f'<table class="guia"><tr>{h}</tr>' + "".join(filas) + "</table>"


def tabla_sintaxis():
    filas = []
    for ico, que, sint, ej, nota in FILAS:
        chips = "".join(f"<code>{html.escape(t)}</code>" for t in sint)
        n = f' <span class="nota">· {html.escape(nota)}</span>' if nota else ""
        filas.append(f"<tr><td>{ico}&nbsp; {que}</td><td>{chips}{n}</td><td><code class='ej'>{html.escape(ej)}</code></td></tr>")
    return _tabla(["Qué quieres", "Cómo se escribe", "Ejemplo"], filas)


def tabla_errores():
    filas = [f"<tr><td><code class='mal'>{html.escape(m)}</code></td><td><code class='bien'>{html.escape(b)}</code></td>"
             f"<td class='nota'>{html.escape(n)}</td></tr>" for m, b, n in ERRORES]
    return _tabla(["❌ Incorrecto", "✅ Correcto", "Por qué"], filas)


with st.expander("📖 ¿Cómo escribo la función? (léelo antes de empezar)", expanded=True):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("#### Reglas básicas")
    st.markdown('<div class="reglas"><span>🔤 La única variable es <b>x</b></span><span>🔢 Decimales con <b>punto</b>: 2.5</span>'
                '<span>( ) Argumentos entre <b>paréntesis</b></span><span>✖️ Multiplica con <b>*</b></span></div>',
                unsafe_allow_html=True)
    st.markdown("#### Cómo escribir cada cosa")
    st.markdown(tabla_sintaxis(), unsafe_allow_html=True)
    st.markdown("#### Errores comunes")
    st.markdown(tabla_errores(), unsafe_allow_html=True)
    st.markdown("#### Límites de integración")
    st.markdown("Escribe números o constantes: `0`, `2.5`, `pi/2`, `e`, `sqrt(2)`.")

# ------------------------------------------------------------------ entrada
with st.form("entrada"):
    c1, c2 = st.columns([3, 2])
    f_txt = c1.text_input("Función f(x)", placeholder="Ejemplo de formato: x*exp(x)")
    modo = c2.radio("¿Qué quieres hacer?", ["Integrar por partes", "Derivar"], horizontal=True)
    definida = st.checkbox("Integral definida (con límites de integración)", value=True)
    c3, c4, c5, c6 = st.columns(4)
    a_txt = c3.text_input("Límite inferior a", value="0")
    b_txt = c4.text_input("Límite superior b", value="1")
    xmin = c5.number_input("Gráfica: x mínimo", value=-5.0)
    xmax = c6.number_input("Gráfica: x máximo", value=5.0)
    st.caption("Si es definida, la gráfica se ajusta a [a, b]; el rango de la gráfica solo se usa sin límites.")
    enviar = st.form_submit_button("Resolver", type="primary")

if enviar:
    with st.spinner("Resolviendo… (máx. 40 s)"):
        st.session_state["r"] = (modo, motor.ejecutar(f_txt, a_txt, b_txt, definida, xmin, xmax))

# ------------------------------------------------------------------ gráficas
AZUL, VERDE, NARANJA, ROJO = "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"


def mostrar(fig):
    st.plotly_chart(fig, width="stretch")


def _base(titulos):
    fig = make_subplots(rows=1, cols=2, subplot_titles=titulos)
    fig.update_layout(height=430, hovermode="x unified", margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=-0.25))
    fig.update_xaxes(title_text="x", showgrid=True, zeroline=True)
    fig.update_yaxes(showgrid=True, zeroline=True)
    return fig


def graf_integral(o):
    f, F, (lo, hi) = o["f"], o["res"]["F"], o["ventana"]
    xs = np.linspace(lo, hi, 600)
    fig = _base(("Función y área bajo la curva", "Antiderivada F(x)"))
    fig.add_trace(go.Scatter(x=xs, y=evaluar(f, xs), name="f(x)", line=dict(color=AZUL, width=3)), row=1, col=1)
    if o["definida"]:
        a, b = float(sp.N(o["a"])), float(sp.N(o["b"]))
        xi = np.linspace(a, b, 400)
        fig.add_trace(go.Scatter(x=xi, y=evaluar(f, xi), name="Área entre a y b", mode="lines",
                                 line=dict(color=AZUL, width=0), fill="tozeroy",
                                 fillcolor="rgba(31,119,180,0.35)"), row=1, col=1)
        for v, n in ((a, "a"), (b, "b")):
            fig.add_vline(x=v, line=dict(color=ROJO, dash="dash", width=1.5), row=1, col=1,
                          annotation_text=f"{n} = {v:.4g}", annotation_position="top")
            fig.add_vline(x=v, line=dict(color=ROJO, dash="dash", width=1.5), row=1, col=2)
        Fab = evaluar(F, np.array([a, b]))
        fig.add_trace(go.Scatter(x=[a, b], y=Fab, mode="markers+text", name="F(a) y F(b)",
                                 text=["F(a)", "F(b)"], textposition="top center",
                                 marker=dict(color=ROJO, size=10)), row=1, col=2)
    fig.add_trace(go.Scatter(x=xs, y=evaluar(F, xs), name="F(x) (antiderivada)",
                             line=dict(color=VERDE, width=3)), row=1, col=2)
    return fig


def graf_derivada(o):
    f, d1, (lo, hi) = o["f"], o["d1"], o["ventana"]
    xs = np.linspace(lo, hi, 600)
    fig = _base(("Función f(x)", "Derivada f'(x)"))
    fig.add_trace(go.Scatter(x=xs, y=evaluar(f, xs), name="f(x)", line=dict(color=AZUL, width=3)), row=1, col=1)
    if o["criticos"]:
        fig.add_trace(go.Scatter(x=[c[0] for c in o["criticos"]], y=[c[1] for c in o["criticos"]],
                                 mode="markers", name="Puntos críticos", marker=dict(color=ROJO, size=11),
                                 text=[c[2] for c in o["criticos"]], hovertemplate="x=%{x:.4f}<br>f=%{y:.4f}<br>%{text}<extra></extra>"),
                      row=1, col=1)
    fig.add_trace(go.Scatter(x=xs, y=evaluar(d1, xs), name="f'(x)", line=dict(color=NARANJA, width=3)), row=1, col=2)
    return fig


# --------------------------------------------------------------- bloques
L = sp.latex


def bloque_integral(o):
    res, f = o["res"], o["f"]
    st.markdown("### ∫ Integral por partes")
    if o["definida"]:
        a, b = o["a"], o["b"]
        c = st.columns(4)
        c[0].metric("Límite inferior (a)", f"{float(sp.N(a)):.4f}")
        c[1].metric("Límite superior (b)", f"{float(sp.N(b)):.4f}")
        if o["valor_num"] is not None:
            c[2].metric("Valor de la integral", f"{o['valor_num']:.6f}")
            if o["area"] is not None:
                c[3].metric("Área bajo la curva", f"{o['area']:.6f}")
            igual = f" = {L(o['valor_sym'])}" if o["valor_sym"] is not None else ""
            st.latex(rf"\int_{{{L(a)}}}^{{{L(b)}}} {L(f)}\,dx{igual} \approx {o['valor_num']:.6f}")
            st.caption("El área usa |f(x)|; coincide con la integral cuando f ≥ 0 en [a, b].")
        else:
            st.error("La integral no converge o f(x) tiene una discontinuidad/indefinición dentro de [a, b].")
        if not o["dominio_ok"]:
            st.warning("f(x) no está definida en todo el intervalo [a, b] (revisa raíces, logaritmos o divisiones entre 0).")
        if o["discrepancia"]:
            st.warning("El valor simbólico y el numérico no coinciden: puede haber una discontinuidad. Se muestra el numérico.")
    if res["elemental"]:
        st.latex(rf"\int {L(f)}\,dx = {L(res['F'])} + C")
    else:
        st.latex(rf"\int {L(f)}\,dx = {L(res['F'])} + C")
        st.info("El resultado usa una función especial (no elemental); es una respuesta válida.")


def bloque_derivada(o):
    st.markdown("### d/dx Derivada")
    if "err_derivada" in o:
        st.error("No pude derivar esta función.")
        return
    st.latex(rf"f'(x) = {L(o['d1'])}")
    st.latex(rf"f''(x) = {L(o['d2'])}")
    st.markdown("**Reglas usadas:** " + " ".join(o["reglas"]))
    lo, hi = o["ventana"]
    if o["criticos"]:
        st.markdown(f"**Puntos críticos en [{lo:.2f}, {hi:.2f}]** (donde f'(x)=0):")
        st.dataframe(pd.DataFrame(o["criticos"], columns=["x", "f(x)", "Tipo"]), hide_index=True)
    else:
        st.write(f"No hay puntos críticos (f'(x)=0) en [{lo:.2f}, {hi:.2f}].")


def bloque_inverso_integral(o):
    st.markdown("### 🔁 Proceso inverso: la derivada de tu función")
    bloque_derivada(o)


def bloque_inverso_derivada(o):
    st.markdown("### 🔁 Proceso inverso: la integral (por partes) de tu función")
    bloque_integral(o)


# --------------------------------------------------------------- resultados
if "r" in st.session_state:
    modo, (estado, o) = st.session_state["r"]
    if estado != "ok":
        (st.warning if estado == "timeout" else st.error)(o)
        st.stop()
    st.success("Esto es lo que entendí:")
    st.latex(rf"f(x) = {L(o['f'])}")
    t = st.tabs(["📌 Resultado", "🧩 Pasos por partes", "📈 Gráficas", "🎯 Para qué sirve"])

    with t[0]:
        if modo == "Integrar por partes":
            bloque_integral(o)
            st.divider()
            bloque_inverso_integral(o)
        else:
            bloque_derivada(o)
            st.divider()
            bloque_inverso_derivada(o)

    with t[1]:
        st.info("Fórmula: ∫u dv = u·v − ∫v du. La función u se elige con la regla **ALPES** "
                "(Arco, Logaritmo, Polinomio, Exponencial, Seno/Coseno), equivalente a LIATE.")
        grupos = o["res"]["grupos"]
        for k, g in enumerate(grupos, 1):
            if len(grupos) > 1:
                st.markdown(f"#### Término {k}: ∫ {L(g['termino'])} dx")
            if g["metodo"] == "directa":
                st.write("Este término no necesita partes; se integra directamente.")
            elif g["metodo"] == "fallback":
                st.warning("Por partes no simplifica este término; se resolvió con integración simbólica directa (p. ej. sustitución).")
            for i, p in enumerate(g["pasos"], 1):
                st.markdown(f"**Paso {i}**")
                st.latex(rf"\int {L(p['integral'])}\,dx")
                c1, c2 = st.columns(2)
                c1.latex(rf"u = {L(p['u'])}")
                c1.latex(rf"du = {L(p['du'])}\,dx")
                c2.latex(rf"dv = {L(p['dv'])}\,dx")
                c2.latex(rf"v = {L(p['v'])}")
                st.latex(rf"= {L(sp.simplify(p['u'] * p['v']))} - \int {L(p['resto'])}\,dx")
            if g["ciclo"]:
                st.warning("🔄 Caso cíclico: la integral original reaparece y se resuelve como ecuación.")
                st.latex(rf"I = {L(g['ciclo']['total'])} + \left({L(g['ciclo']['k'])}\right) I \;\Rightarrow\; I = {L(g['F'])}")
            if len(grupos) > 1:
                st.latex(rf"\text{{Resultado del término: }} {L(g['F'])}")
        st.markdown("**Antiderivada total:**")
        st.latex(rf"F(x) = {L(o['res']['F'])} + C")

    with t[2]:
        st.markdown("#### Integral")
        mostrar(graf_integral(o))
        if "d1" in o:
            st.markdown("#### Derivada")
            mostrar(graf_derivada(o))
        if np.isnan(evaluar(o["f"], np.linspace(*o["ventana"], 200))).all():
            st.warning("f(x) no está definida en este rango; cambia el rango de la gráfica.")

    with t[3]:
        for titulo, texto in motor.usos(o["f"]):
            st.markdown(f"**{titulo}.** {texto}")
