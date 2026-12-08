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
with st.expander("📖 ¿Cómo escribo la función? (léelo antes de empezar)", expanded=True):
    st.markdown("""
**Reglas básicas:** la única variable es **x**. Usa **punto** para decimales (`2.5`), **paréntesis** en los argumentos de las funciones y el signo **\\*** para multiplicar.
""")
    st.table(pd.DataFrame([
        ("Potencia", "x^2  o  x**2", "x^3 + 2*x"),
        ("Multiplicación", "*  (también vale 2x)", "x*exp(x)   ·   2*x*cos(3*x)"),
        ("División", "/", "x/(x^2+1)"),
        ("Raíz cuadrada / otras", "sqrt(x)  ·  x^(1/3)", "sqrt(x)*ln(x)"),
        ("Exponencial eˣ", "exp(x)  o  e^x", "x^2*exp(-x)"),
        ("Número e y π", "e   ·   pi", "x*sin(pi*x)"),
        ("Seno, coseno, tangente", "sin(x)  cos(x)  tan(x)  (también sen)", "x*sen(2*x)"),
        ("Trig. inversas", "asin(x)  acos(x)  atan(x)  (o arcsin, arccos, arctan)", "x*atan(x)"),
        ("Logaritmo natural (ln)", "ln(x)  o  log(x)  → ambos son ln", "x^2*ln(x)"),
        ("Logaritmo base 10", "log10(x)", "log10(x)"),
        ("Valor absoluto", "abs(x)   (no uses |x|)", "abs(x)*x"),
        ("Hiperbólicas", "sinh(x)  cosh(x)  tanh(x)", "x*cosh(x)"),
    ], columns=["Qué quieres", "Cómo se escribe", "Ejemplo"]), )
    st.markdown("""
**Errores comunes**
- ❌ `xexp(x)` → ✅ `x*exp(x)`  (separa con `*`)
- ❌ `sin2x` o `sinx` → ✅ `sin(2*x)` / `sin(x)`  (los argumentos van entre paréntesis)
- ❌ `e^2x` → ✅ `e^(2*x)`  (si el exponente tiene más de un símbolo, ponlo entre paréntesis)
- ❌ `f(x) = x*exp(x)` → ✅ `x*exp(x)`  (solo la expresión, sin `=`)
- ❌ `ln x^2` → ✅ `ln(x^2)` o `ln(x)^2`  (son cosas distintas)

**Límites de integración:** escribe números o constantes, por ejemplo `0`, `2.5`, `pi/2`, `e`, `sqrt(2)`.
""")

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
    t = st.tabs(["📌 Resultado", "🧩 Pasos por partes", "📈 Gráficas", "✅ Verificación", "🎯 Para qué sirve"])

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
        st.markdown("**Integral → derivada:** al derivar F(x) debe salir f(x).")
        if "dF" in o:
            st.latex(rf"\frac{{d}}{{dx}}\left[{L(o['res']['F'])}\right] = {L(o['dF'])}")
            ok = o["F_deriva_f"]
            (st.success("Coincide con f(x) ✅") if ok else st.warning("No pude confirmar la coincidencia numéricamente.")) if ok is not None else st.info("Sin puntos válidos para comprobar.")
        else:
            st.info("La antiderivada no es elemental; no se verifica por derivación simbólica.")
        st.markdown("**Derivada → integral:** al integrar f'(x) debe salir f(x) + C.")
        if "inv" in o:
            st.latex(rf"\int {L(o['d1'])}\,dx = {L(o['inv']['F'])} + C")
            ok = o["inv_recupera"]
            if ok:
                st.success("Recupera f(x) salvo una constante ✅")
            elif ok is False:
                st.warning("La diferencia con f(x) no es constante (puede haber tramos con valor absoluto).")
            else:
                st.info("No hay puntos suficientes para comprobar.")

    with t[4]:
        for titulo, texto in motor.usos(o["f"]):
            st.markdown(f"**{titulo}.** {texto}")
