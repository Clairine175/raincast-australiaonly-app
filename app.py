import datetime, random, math, io, wave, time, base64, textwrap
import joblib, numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="RainCast Australia", page_icon="🌧️", layout="wide")

@st.cache_resource
def load():
    return joblib.load("model_hujan.joblib")
bundle = load(); model = bundle["model"]; meta = bundle["meta"]; FEATS = meta["features"]
MODEL_NAME = type(model.steps[-1][1]).__name__.replace("Classifier", "")   # nama model otomatis dari file model

LABEL = {"Humidity3pm": ("Kelembapan jam 3 sore", "%"), "Humidity9am": ("Kelembapan jam 9 pagi", "%"),
 "Rainfall": ("Curah hujan hari ini", "mm"), "Cloud3pm": ("Awan jam 3 sore", "oktas 0-9"), "Cloud9am": ("Awan jam 9 pagi", "oktas 0-9"),
 "Sunshine": ("Lama sinar matahari", "jam"), "WindGustSpeed": ("Kecepatan angin kencang", "km/jam"),
 "WindSpeed3pm": ("Kecepatan angin jam 3 sore", "km/jam"), "WindSpeed9am": ("Kecepatan angin jam 9 pagi", "km/jam"),
 "Pressure3pm": ("Tekanan udara jam 3 sore", "hPa"), "Pressure9am": ("Tekanan udara jam 9 pagi", "hPa"),
 "MaxTemp": ("Suhu maksimum", "°C"), "MinTemp": ("Suhu minimum", "°C"), "Temp3pm": ("Suhu jam 3 sore", "°C"),
 "Temp9am": ("Suhu jam 9 pagi", "°C"), "Evaporation": ("Penguapan", "mm"), "RainToday": ("Hujan hari ini?", ""),
 "Month": ("Bulan", "")}
def lab(f): return LABEL.get(f, (f, ""))
def wrap(t, n=14): return "<br>".join(textwrap.wrap(t, n))   # bungkus teks panjang jadi beberapa baris
def fmt(f, v): return f"{v:.0f}" if isinstance(v, (int, float, np.floating)) else str(v)

S = st.session_state
PRE = meta["presets"]
base = PRE.get("⛅ Berawan") or {}
def clip(f, v):
    m = meta["num"][f]; return float(min(max(v, m["min"]), m["max"]))
for f in FEATS:
    if f in meta["num"]:
        v = base.get(f, meta["num"][f]["median"])
        S.setdefault("f_" + f, clip(f, v if not pd.isna(v) else meta["num"][f]["median"]))
        S.setdefault("na_" + f, False)
    else:
        S.setdefault("f_" + f, base.get(f, meta["cat"][f][0]))
S.setdefault("hist", []); S.setdefault("last", None)

def apply_preset(name):
    for f, v in PRE[name].items():
        if f in meta["num"]:
            S["f_" + f] = clip(f, v if not pd.isna(v) else meta["num"][f]["median"]); S["na_" + f] = False
        else: S["f_" + f] = v
def reset():
    for f in FEATS:
        if f in meta["num"]: S["f_" + f] = clip(f, meta["num"][f]["median"]); S["na_" + f] = False
        else: S["f_" + f] = meta["cat"][f][0]

def make_row():
    r = {}
    for f in FEATS:
        r[f] = (np.nan if S["na_" + f] else S["f_" + f]) if f in meta["num"] else S["f_" + f]
    return pd.DataFrame([r])[FEATS]


# gambar dan suara 
def _b64(s): return "data:image/svg+xml;base64," + base64.b64encode(s.encode()).decode()

@st.cache_data
def person_uri(kw):
    k = dict(kw); coat, pants = k["coat"], k["pants"]; umb, hood, hat, shades, tilt = k.get("umb"), k.get("hood"), k.get("hat"), k.get("shades"), k.get("tilt", 0)
    u = (f'<g transform="rotate({tilt} 60 128)"><line x1="60" y1="36" x2="60" y2="128" stroke="#333" stroke-width="3"/>'
         f'<path d="M4 72 Q60 -14 116 72 Q98 63 88 72 Q74 63 60 72 Q46 63 32 72 Q22 63 4 72Z" fill="{umb}"/></g>') if umb else ""
    head = ""
    if hood: head += f'<path d="M43 100 Q43 76 60 76 Q77 76 77 100 Q77 114 60 116 Q43 114 43 100Z" fill="{coat}"/>'
    head += '<circle cx="60" cy="98" r="13" fill="#f1c27d"/>'
    if not hood and not hat: head += '<path d="M47 96 Q47 82 60 82 Q73 82 73 96 Q66 90 60 90 Q54 90 47 96Z" fill="#3b2a20"/>'
    if hat: head += f'<ellipse cx="60" cy="88" rx="27" ry="5" fill="{hat}"/><path d="M46 88 Q46 71 60 71 Q74 71 74 88Z" fill="{hat}"/>'
    arm_r = ('<line x1="80" y1="122" x2="66" y2="131" stroke="' + coat + '" stroke-width="10" stroke-linecap="round"/><circle cx="63" cy="132" r="6" fill="#f1c27d"/>') if umb else ('<g class="a2"><line x1="80" y1="122" x2="90" y2="164" stroke="' + coat + '" stroke-width="10" stroke-linecap="round"/><circle cx="90" cy="169" r="6" fill="#f1c27d"/></g>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 240"><style>.l1,.l2,.a1,.a2{{transform-box:fill-box;transform-origin:50% 0}}'
      f'.l1{{animation:sw .6s ease-in-out infinite alternate}}.l2{{animation:sw .6s ease-in-out infinite alternate-reverse}}'
      f'.a1{{animation:sw .6s ease-in-out infinite alternate-reverse}}.a2{{animation:sw .6s ease-in-out infinite alternate}}@keyframes sw{{from{{transform:rotate(-20deg)}}to{{transform:rotate(20deg)}}}}</style>'
      f'{u}<g class="l1"><rect x="45" y="186" width="13" height="42" rx="6" fill="{pants}"/><ellipse cx="50" cy="232" rx="10" ry="5" fill="#222"/></g>'
      f'<g class="l2"><rect x="62" y="186" width="13" height="42" rx="6" fill="{pants}"/><ellipse cx="68" cy="232" rx="10" ry="5" fill="#222"/></g>'
      f'<path d="M34 192 L41 114 Q60 106 79 114 L86 192 Q60 198 34 192Z" fill="{coat}"/>'
      f'<g class="a1"><line x1="40" y1="122" x2="30" y2="164" stroke="{coat}" stroke-width="10" stroke-linecap="round"/><circle cx="30" cy="169" r="6" fill="#f1c27d"/></g>'
      f'{arm_r}{head}</svg>')
    return _b64(svg)

@st.cache_data
def skyline_uri(night):
    rnd = random.Random(3); x = 0; r = ""
    while x < 1600:
        w, h = rnd.randint(70, 140), rnd.randint(60, 150)
        r += f'<rect x="{x}" y="{170-h}" width="{w}" height="{h}" fill="#101828"/>'
        if night:
            for _ in range(rnd.randint(2, 6)):
                r += f'<rect x="{x+rnd.randint(6,w-16)}" y="{170-h+rnd.randint(6,h-16)}" width="8" height="10" fill="#ffd77a" opacity=".75"/>'
        x += w + rnd.randint(0, 12)
    return _b64(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 170" preserveAspectRatio="none">{r}</svg>')

CAST = {
 'sunny': [dict(coat='#ff7f50', pants='#2b5d8a', hat='#f5d76e'), dict(coat='#4cc9f0', pants='#e8e8e8'),
           dict(coat='#ffd166', pants='#3a3a6a', hat='#ffffff'), dict(coat='#90e0a0', pants='#22577a')],
 'cloudy': [dict(coat='#6c757d', pants='#222a44'), dict(coat='#8d5b8f', pants='#333'), dict(coat='#2a9d8f', pants='#1d3557'), dict(coat='#a47148', pants='#2b2b2b')],
 'rain': [dict(coat='#ffcc00', pants='#2b3a55', umb='#e63946', hood=True), dict(coat='#2a9d8f', pants='#222', umb='#264653', hood=True),
          dict(coat='#e63946', pants='#333', hood=True), dict(coat='#ff9f1c', pants='#1d3557', umb='#8ecae6', hood=True)],
 'storm': [dict(coat='#ffcc00', pants='#2b3a55', umb='#9d0208', hood=True, tilt=14), dict(coat='#4cc9f0', pants='#222', umb='#14213d', hood=True, tilt=-12),
           dict(coat='#e63946', pants='#333', hood=True), dict(coat='#ff9f1c', pants='#1d3557', umb='#3a0ca3', hood=True, tilt=10)],
 'idle': [dict(coat='#5c6784', pants='#222a44'), dict(coat='#7d6b91', pants='#2b2b2b'), dict(coat='#3f7d8c', pants='#1d3557')]}

SR = 22050
def _wav(x):
    x = x / (np.abs(x).max() + 1e-9) * 0.8
    buf = io.BytesIO(); w = wave.open(buf, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((x * 32767).astype(np.int16).tobytes()); w.close(); return buf.getvalue()
def _lp(x, n): return np.convolve(x, np.ones(n) / n, mode="same")
def _chirp(out, t0, f0, f1, dur, amp):
    t = np.arange(int(dur * SR)) / SR; f = f0 + (f1 - f0) * t / dur
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (dur / 3)) * amp; i = int(t0 * SR); out[i:i + len(s)] += s[:len(out) - i]
def _tone(out, t0, f, dur, amp):
    t = np.arange(int(dur * SR)) / SR; s = np.sin(2 * np.pi * f * t) * np.exp(-t * 3) * amp; i = int(t0 * SR); out[i:i + len(s)] += s[:len(out) - i]

@st.cache_data
def sound(kind):
    rng = np.random.default_rng(1)
    if kind == "drum":                                   
        out = np.zeros(int(3.8 * SR)); t = 0.0
        while t < 3.5:
            n = int(0.05 * SR); i = int(t * SR); k = np.arange(n) / SR
            out[i:i + n] += (rng.standard_normal(n) * .6 + np.sin(2 * np.pi * 110 * k)) * np.exp(-k / .012) * (.3 + .7 * t / 3.5)
            t += 0.09 - 0.055 * t / 3.5
        n = int(.3 * SR); out[int(3.5 * SR):int(3.5 * SR) + n] += rng.standard_normal(n) * np.exp(-np.arange(n) / (.08 * SR))
        return _wav(out)
    n = int(5.5 * SR); t = np.arange(n) / SR
    if kind in ("rain", "storm"):
        x = rng.standard_normal(n); r = (x - _lp(x, 8)) * .5
        d = np.zeros(n); d[rng.integers(0, n, 700)] = rng.uniform(.5, 1.6, 700); r += _lp(d, 4) * 3
        r *= np.minimum(t / .4, 1) * np.minimum((5.5 - t) / .6, 1)
        for t0, g in ([(1.0, 1.4)] + ([(3.3, 1.8)] if kind == "storm" else [])):
            th = _lp(rng.standard_normal(n), 170); tt = np.clip(t - t0, 0, None)
            r += th * (t > t0) * np.minimum(tt / .06, 1) * np.exp(-tt / 1.1) * g * 9
        return _wav(r)
    if kind == "sunny":                                  
        out = np.zeros(n)
        for i, f in enumerate([523, 659, 784, 1047]): _tone(out, .1 + i * .18, f, 1.4, .5)
        for t0 in (1.5, 1.85, 2.5, 3.1, 3.4, 4.2): _chirp(out, t0, 2400, 3800, .14, .5); _chirp(out, t0 + .17, 3500, 2600, .12, .4)
        return _wav(out)
    w = _lp(rng.standard_normal(n), 60) * (.6 + .4 * np.sin(2 * np.pi * .35 * t)) * np.minimum(t / 1, 1) * np.minimum((5.5 - t) / 1, 1)
    _tone(w, .3, 440, 1.5, .08); _tone(w, .8, 659, 1.8, .08)
    return _wav(w * 1.0)                                 

def mode_of(p): return 'sunny' if p < .25 else 'cloudy' if p < .5 else 'rain' if p < .75 else 'storm'
def scene(m):
    rnd = random.Random(7); h = []
    if m in ('sunny', 'cloudy'): h.append(f'<div class="sun" style="opacity:{1 if m == "sunny" else .4}"></div>')
    dark = 'dark' if m in ('rain', 'storm') else ''
    for _ in range({'idle': 4, 'sunny': 3, 'cloudy': 6, 'rain': 7, 'storm': 8}[m]):
        w = rnd.randint(150, 280); d = rnd.randint(45, 95)
        h.append(f'<div class="cloud {dark}" style="top:{rnd.randint(2,30)}vh;width:{w}px;height:{w//3}px;animation-duration:{d}s;animation-delay:-{rnd.randint(0,d)}s"></div>')
    if m in ('rain', 'storm'):
        for _ in range(150 if m == 'rain' else 280):
            h.append(f'<i class="drop" style="left:{rnd.random()*100:.1f}vw;animation-duration:{.45+rnd.random()*.5:.2f}s;animation-delay:-{rnd.random()*2:.2f}s;opacity:{.25+rnd.random()*.5:.2f}"></i>')
    if m == 'storm': h.append('<div class="flash"></div>')
    h.append(f'<img class="skyline" src="{skyline_uri(m in ("rain","storm","idle"))}"><div class="ground"></div>')
    for i, kw in enumerate(CAST[m]):
        d = rnd.randint(30, 48)
        h.append(f'<div class="walker{" r" if i % 2 else ""}" style="animation-duration:{d}s;animation-delay:-{rnd.randint(0,d)}s"><img src="{person_uri(tuple(sorted(kw.items())))}"></div>')
    return '<div class="scene">' + ''.join(h) + '</div>'

BG = {'idle': 'linear-gradient(180deg,#1c2a4d,#3d4f80 60%,#9aa7c9)',
      'sunny': 'linear-gradient(180deg,#1e90ff 0%,#5bc0f8 55%,#ffe29a 100%)',
      'cloudy': 'linear-gradient(180deg,#44629f,#8199bd 60%,#c5d0e0)',
      'rain': 'linear-gradient(180deg,#141e2b,#2a3d52 60%,#3b5169)',
      'storm': 'linear-gradient(180deg,#070a14,#1a1d38 55%,#2a2c54)'}
CSS = """<style>
.stApp{background:%%BG%%;background-attachment:fixed;transition:background 1s}
header[data-testid="stHeader"]{background:transparent}#MainMenu,footer{visibility:hidden}
[data-testid="stMainBlockContainer"],.block-container{position:relative;z-index:2;max-width:1250px}
.scene{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
.drop{position:absolute;top:-80px;width:1.5px;height:55px;background:linear-gradient(transparent,#aecbf0);animation:fall linear infinite}
@keyframes fall{to{transform:translateY(125vh)}}
.sun{position:absolute;top:70px;right:9%;width:130px;height:130px;border-radius:50%;
 background:radial-gradient(circle,#fffbd0,#ffd93b 60%,#ffb300);box-shadow:0 0 90px 45px rgba(255,205,60,.55);animation:pulse 4s ease-in-out infinite}
@keyframes pulse{50%{transform:scale(1.08);box-shadow:0 0 120px 60px rgba(255,205,60,.7)}}
.cloud{position:absolute;left:-300px;border-radius:100px;background:rgba(255,255,255,.88);animation:drift linear infinite;filter:blur(1px)}
.cloud.dark{background:rgba(70,80,100,.9)}
.cloud:before,.cloud:after{content:"";position:absolute;background:inherit;border-radius:50%}
.cloud:before{width:50%;height:150%;top:-60%;left:15%}.cloud:after{width:35%;height:120%;top:-40%;right:15%}
@keyframes drift{to{transform:translateX(calc(100vw + 600px))}}
.flash{position:absolute;inset:0;background:#fff;opacity:0;animation:flash 7s infinite}
@keyframes flash{0%,91%,94%,97%,100%{opacity:0}92%{opacity:.75}93%{opacity:.1}95%{opacity:.55}}
h1,h2,h3,h4,label p,[data-testid="stWidgetLabel"] p,[data-testid="stMetricLabel"] p,[data-testid="stCaptionContainer"] p,
[data-testid="stMetricValue"],button[data-baseweb="tab"] p,.stMarkdown p{color:#fff!important;text-shadow:0 1px 6px rgba(0,0,0,.35)}
div[data-testid="stVerticalBlockBorderWrapper"]{background:rgba(15,23,42,.52);backdrop-filter:blur(12px);
 border:1px solid rgba(255,255,255,.2)!important;border-radius:18px;box-shadow:0 8px 32px rgba(0,0,0,.3)}
.stButton>button{border-radius:999px;background:rgba(255,255,255,.14);color:#fff;border:1px solid rgba(255,255,255,.4);transition:.2s;width:100%}
.stButton>button:hover{transform:translateY(-3px);background:rgba(255,255,255,.28);border-color:#fff;color:#fff}
.stMarkdown p.title,.title{font-size:clamp(3.2rem,8vw,6.5rem)!important;line-height:1.05;text-align:center;font-weight:800;margin:0 0 6px;background:linear-gradient(90deg,#fff,#9be7ff,#ffe29a);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.sub{color:#e8f1ff;font-size:1.05rem;margin-bottom:10px;text-shadow:0 1px 6px rgba(0,0,0,.4)}
.chips{display:flex;gap:10px;flex-wrap:wrap;margin:8px 0 16px}
.chip{flex:1;min-width:130px;background:rgba(15,23,42,.55);backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,.2);
 border-radius:14px;padding:10px 14px;color:#fff;animation:rise .6s both}
.chip b{display:block;font-size:1.25rem}.chip span{font-size:.75rem;opacity:.8;text-transform:uppercase;letter-spacing:.06em}
@keyframes rise{from{opacity:0;transform:translateY(14px)}}
.res{text-align:center;padding:6px 0 2px;color:#fff}
.res .em{font-size:4.2rem;display:inline-block;animation:bob 2.4s ease-in-out infinite}
@keyframes bob{50%{transform:translateY(-10px) rotate(4deg)}}
.res .lbl{font-size:1.9rem;font-weight:800;letter-spacing:.03em}
.res .pct{font-size:3.4rem;font-weight:800;background:linear-gradient(90deg,%%C1%%,%%C2%%);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.tag{display:inline-block;margin:4px 4px 0 0;padding:6px 12px;border-radius:999px;background:rgba(255,255,255,.16);
 border:1px solid rgba(255,255,255,.3);color:#fff;font-size:.88rem;animation:rise .5s both}

.walker{position:absolute;bottom:14px;left:0;width:92px;animation:walk linear infinite;will-change:transform}
.walker.r{animation-name:walkr}
.walker img{width:100%;display:block;animation:step .45s ease-in-out infinite alternate}
@keyframes walk{from{transform:translateX(-160px)}to{transform:translateX(calc(100vw + 160px))}}
@keyframes walkr{from{transform:translateX(calc(100vw + 160px)) scaleX(-1)}to{transform:translateX(-160px) scaleX(-1)}}
@keyframes step{to{transform:translateY(-5px)}}
.skyline{position:absolute;left:0;bottom:16px;width:100%;height:170px;opacity:.6}
.ground{position:absolute;left:0;right:0;bottom:0;height:18px;background:rgba(10,15,30,.55)}
.overlay{position:fixed;inset:0;z-index:9999;background:rgba(8,12,28,.8);backdrop-filter:blur(6px);display:flex;align-items:center;justify-content:center}
.susp{text-align:center;color:#fff;padding:30px 40px;border-radius:24px;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.25);animation:rise .4s both}
.susp .cl{font-size:4.5rem;animation:bob 1.4s ease-in-out infinite}
.susp .q{font-size:1.7rem;font-weight:700;margin:6px 0 14px}
.dots i{display:inline-block;width:12px;height:12px;margin:0 5px;border-radius:50%;background:#9be7ff;animation:dot 1s infinite}
.dots i:nth-child(2){animation-delay:.2s}.dots i:nth-child(3){animation-delay:.4s}
@keyframes dot{0%,100%{transform:scale(.5);opacity:.4}50%{transform:scale(1.2);opacity:1}}
.reveal{animation:pop .9s cubic-bezier(.2,1.5,.4,1) both}
@keyframes pop{from{opacity:0;transform:scale(.7)}}
[data-testid="stAudio"]{position:absolute;width:0;height:0;overflow:hidden;opacity:0;pointer-events:none}
.stButton>button[kind="primary"],[data-testid="stBaseButton-primary"]{background:linear-gradient(90deg,#ff9f43,#ff5c8a)!important;border:none!important;
 font-weight:800;font-size:1.15rem;padding:.7rem 1rem;box-shadow:0 6px 24px rgba(255,92,138,.5);animation:glow 2s ease-in-out infinite}
@keyframes glow{50%{box-shadow:0 6px 38px rgba(255,159,67,.85)}}
.stButton>button{height:auto;min-height:2.6rem}
.stButton>button p,[data-testid="stBaseButton-secondary"] p,[data-testid="stBaseButton-primary"] p{white-space:normal!important;overflow:visible!important;text-overflow:clip!important;line-height:1.25}
[data-testid="stCheckbox"] label p,[data-testid="stRadio"] label p,.chip span,.chip b{white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
[data-testid="stCheckbox"] label p{white-space:nowrap!important}
button[role="tab"],button[role="tab"] p,button[role="tab"] span,[data-testid="stTab"] p{color:#fff!important;font-weight:600}
button[role="tab"][aria-selected="false"]{opacity:.65}
[data-baseweb="tab-border"]{background:rgba(255,255,255,.3)!important}
[data-baseweb="tab-highlight"]{background:#ff5c8a!important}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:#eaf2ff!important;opacity:1!important}
</style>"""

def inject(m):
    c1, c2 = {'idle': ('#cfe3ff', '#9be7ff'), 'sunny': ('#ffe66d', '#ff9f43'), 'cloudy': ('#cfe3ff', '#8ec5ff'),
              'rain': ('#7fd3ff', '#4d8dff'), 'storm': ('#ff9a9a', '#ff5c8a')}[m]
    st.markdown(CSS.replace('%%BG%%', BG[m]).replace('%%C1%%', c1).replace('%%C2%%', c2) + scene(m), unsafe_allow_html=True)

def overlay(msg):
    return f'<div class="overlay"><div class="susp"><div class="cl">☁️</div><div class="q">{msg}</div><div class="dots"><i></i><i></i><i></i></div></div></div>'

S.setdefault("sound", True)
def _go(): S.go_flag = True

X = make_row()
sig = tuple(X.iloc[0].astype(str))
clicked = S.pop("go_flag", False)
snd = st.empty(); box = st.empty()

if clicked:                                              
    inject('idle')
    if S.sound: snd.audio(sound("drum"), format="audio/wav", autoplay=True)
    for msg in ["Besok cuacanya gimana yaa...", "Mengecek kelembapan dan awan...", "Membaca pola cuaca...", "Hampir ketemu jawabannya..."]:
        box.markdown(overlay(msg), unsafe_allow_html=True); time.sleep(0.95)
    p_new = float(model.predict_proba(X)[0, 1])
    S.result = dict(sig=sig, p=p_new, pred=int(p_new >= .5))
    S.hist = (S.hist + [dict(n=len(S.hist) + 1, peluang=round(p_new * 100, 1))])[-20:]
    box.empty()
    if S.sound: snd.audio(sound(mode_of(p_new)), format="audio/wav", autoplay=True)

R = S.get("result")
fresh = R is not None and R["sig"] == sig
if fresh:
    p, pred = R["p"], R["pred"]; mode = mode_of(p); label = "BESOK HUJAN" if pred else "BESOK TIDAK HUJAN"
else:
    p = pred = None; mode = 'idle'
inject(mode)

st.markdown('<p class="title">🌧️ RainCast Australia</p><p class="sub" style="text-align:center;font-size:1.3rem">Besok cuacanya gimana yaa? Isi 5 data cuaca hari ini, '
            'lalu klik tombol prediksi untuk mengungkap jawabannya.</p>', unsafe_allow_html=True)
_, tg = st.columns([6, 1]); tg.toggle("🔊 Suara", key="sound")
chips = [(lab(f)[0], (fmt(f, S["f_" + f]) + (" " + lab(f)[1] if lab(f)[1] and f in meta["num"] else "")) if not (f in meta["num"] and S["na_" + f]) else "-") for f in FEATS]
st.markdown('<div class="chips">' + ''.join(f'<div class="chip"><span>{a}</span><b>{b}</b></div>' for a, b in chips) + '</div>', unsafe_allow_html=True)

left, right = st.columns([5, 6], gap="large")
with left:
    with st.container(border=True):
        st.markdown("#### ⚡ Skenario cepat")
        cols = st.columns(2) + st.columns(2)
        for col, name in zip(cols, PRE): col.button(name, on_click=apply_preset, args=(name,), key="p" + name)
        cols[len(PRE)].button("🔄 Reset", on_click=reset)
    with st.container(border=True):
        st.markdown("#### 🎚️ Isi 5 data cuaca")
        for i, f in enumerate(FEATS):
            name, unit = lab(f)
            if f in meta["num"]:
                m = meta["num"][f]; rng_ = m["max"] - m["min"]
                step = 1.0 if rng_ > 50 else 0.5 if rng_ > 10 else 0.1
                lo, hi = math.floor(m["min"]), math.ceil(m["max"])
                a, c = st.columns([5, 2]) if meta["missing_pct"].get(f, 0) > 5 else (st.container(), None)
                a.slider(f"{name} ({unit})", float(lo), float(hi), step=step, key="f_" + f, disabled=S["na_" + f])
                if c is not None: c.checkbox("tidak tahu", key="na_" + f)
            else:
                opts = meta["cat"][f]
                (st.radio if len(opts) <= 3 else st.selectbox)(name, opts, key="f_" + f, **({"horizontal": True} if len(opts) <= 3 else {}))
        st.caption("Pilih 'tidak tahu' jika datanya tidak tersedia. Model akan mengisinya otomatis.")
        st.button("🔮 Prediksi Cuaca Besok", type="primary", on_click=_go, key="go")

with right:
    with st.container(border=True):
        if not fresh:
            msg = "Data berubah. Klik tombol prediksi lagi untuk hasil terbaru." if R is not None else "Isi data di samping, lalu klik <b>Prediksi Cuaca Besok</b>."
            st.markdown(f'<div class="res"><div class="em">❓</div><div class="lbl">Cuaca besok masih misteri</div><div>{msg}</div></div>', unsafe_allow_html=True)
        else:
            em = {'sunny': '☀️', 'cloudy': '⛅', 'rain': '🌧️', 'storm': '⛈️'}[mode]
            conf = "tinggi" if abs(p - .5) > .3 else "sedang" if abs(p - .5) > .15 else "rendah"
            st.markdown(f'<div class="res reveal"><div class="em">{em}</div><div class="lbl">{label}</div>'
                        f'<div class="pct">{p*100:.1f}%</div><div>peluang hujan besok · keyakinan model: <b>{conf}</b></div></div>', unsafe_allow_html=True)
            g = go.Figure(go.Indicator(mode="gauge", value=p * 100, gauge=dict(
                axis=dict(range=[0, 100], tickcolor="#fff", tickfont=dict(color="#fff")), bar=dict(color="#ffffff", thickness=.25), bgcolor="rgba(0,0,0,0)",
                steps=[dict(range=[0, 25], color="#2ecc71"), dict(range=[25, 50], color="#f1c40f"),
                       dict(range=[50, 75], color="#e67e22"), dict(range=[75, 100], color="#e74c3c")])))
            g.update_layout(height=190, margin=dict(l=20, r=20, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#fff"))
            st.plotly_chart(g, width="stretch", theme=None)
            def val(f): return None if f not in meta["num"] or S["na_" + f] else S["f_" + f]
            adv = []
            if p >= .5: adv.append("☂️ Bawa payung atau jas hujan besok")
            if p < .25: adv.append("😎 Langit cerah, cocok untuk aktivitas di luar ruangan")
            if (val("Humidity3pm") or 0) >= 80: adv.append("💧 Kelembapan sore sangat tinggi, pemicu utama hujan")
            if (val("Cloud3pm") or 0) >= 7: adv.append("☁️ Langit sore hampir tertutup awan")
            if val("Sunshine") is not None and val("Sunshine") <= 3: adv.append("🌥️ Sinar matahari sangat sedikit")
            if S.get("f_RainToday") == "Yes": adv.append("🌦️ Hujan hari ini menaikkan peluang hujan esok")
            st.markdown(''.join(f'<span class="tag">{t}</span>' for t in adv or ["🌤️ Kondisi cuaca normal"]), unsafe_allow_html=True)

    if fresh:
        with st.container(border=True):
            k1, k2 = st.tabs(["📈 Sensitivitas", "⭐ Variabel penting"])
            with k1:
                nums = [f for f in FEATS if f in meta["num"]][:3]
                st.caption("Bagaimana peluang hujan berubah jika satu faktor digeser, faktor lain tetap.")
                fig = make_subplots(rows=1, cols=len(nums), subplot_titles=[wrap(lab(f)[0]) for f in nums], horizontal_spacing=0.09)
                for i, f in enumerate(nums, 1):
                    vals = np.linspace(meta["num"][f]["min"], meta["num"][f]["max"], 40)
                    d = pd.concat([X] * len(vals), ignore_index=True); d[f] = vals
                    fig.add_trace(go.Scatter(x=vals, y=model.predict_proba(d)[:, 1] * 100, fill="tozeroy",
                                  line=dict(color=["#7fd3ff", "#ffd166", "#b8f2a1"][i - 1], width=3)), 1, i)
                    if not S["na_" + f]:
                        fig.add_trace(go.Scatter(x=[S["f_" + f]], y=[p * 100], mode="markers",
                                      marker=dict(size=13, color="#fff", line=dict(width=3, color="#ff5c8a"))), 1, i)
                fig.update_yaxes(range=[0, 100], gridcolor="rgba(255,255,255,.18)", tickfont=dict(color="#fff"), zerolinecolor="rgba(255,255,255,.3)")
                fig.update_yaxes(title_text="Peluang hujan (%)", title_font=dict(color="#fff", size=12), title_standoff=6, row=1, col=1)
                fig.update_yaxes(automargin=True); fig.update_xaxes(automargin=True)
                fig.update_annotations(font=dict(size=12, color="#fff"))
                fig.update_xaxes(gridcolor="rgba(255,255,255,.12)", tickfont=dict(color="#fff"), zerolinecolor="rgba(255,255,255,.3)")
                fig.update_layout(height=340, margin=dict(l=10, r=10, t=70, b=30), showlegend=False,
                                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#fff"))
                st.plotly_chart(fig, width="stretch", theme=None)
            with k2:
                imp = pd.Series(meta["importance"]).sort_values()
                f3 = go.Figure(go.Bar(x=imp.values * 100, y=[wrap(lab(f)[0], 16) for f in imp.index], orientation="h",
                                      marker=dict(color=imp.values, colorscale="Tealgrn")))
                f3.update_layout(height=320, margin=dict(l=10, r=20, t=10, b=10), xaxis_title="Importance (%)",
                                 paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#fff"))
                f3.update_xaxes(tickfont=dict(color="#fff"), title_font=dict(color="#fff"), gridcolor="rgba(255,255,255,.18)")
                f3.update_yaxes(tickfont=dict(color="#fff", size=12), automargin=True)
                f3.update_xaxes(automargin=True, title_standoff=8)
                st.plotly_chart(f3, width="stretch", theme=None)
                st.caption(f"5 variabel ini dipilih lewat feature importance Random Forest pada data latih. Prediksi cuaca dibuat oleh model {MODEL_NAME}.")

st.markdown(f'<p class="sub" style="text-align:center;margin-top:18px">Model prediksi: HistGradientBoosting (SMOTE saat pelatihan) - Data: weatherAUS - Dibuat oleh Kelompok 1 (RICAA)</p>', unsafe_allow_html=True)