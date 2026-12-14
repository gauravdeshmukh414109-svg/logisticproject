import json
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "logistic.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)
CLASSES = [int(c) for c in model.classes_]

# ---------------------------------------------------------------------------
# इथे तुमच्या डेटानुसार बदल करा
# ---------------------------------------------------------------------------
# प्रत्येक class (0/1/2) चे नाव, emoji आणि रंग
CLASS_INFO = {
    0: {"label": "Class 0", "emoji": "🟢", "color": "#00f5d4"},
    1: {"label": "Class 1", "emoji": "🟡", "color": "#fee440"},
    2: {"label": "Class 2", "emoji": "🔴", "color": "#f15bb5"},
}

# type = "slider" (min/max/step/default) किंवा "choice" (options: [value, label])
FIELDS = {
    "Major_Category":           {"label": "Major Category",           "icon": "🎓", "type": "slider", "min": 0, "max": 9,  "step": 1, "default": 1},
    "Year_of_Study":            {"label": "Year of Study",            "icon": "📚", "type": "slider", "min": 1, "max": 6,  "step": 1, "default": 2},
    "Primary_Use_Case":         {"label": "Primary Use Case",         "icon": "🧠", "type": "slider", "min": 0, "max": 9,  "step": 1, "default": 1},
    "Prompt_Engineering_Skill": {"label": "Prompt Engineering Skill", "icon": "⚡", "type": "slider", "min": 0, "max": 10, "step": 1, "default": 5},
    "Paid_Subscription":        {"label": "Paid Subscription",        "icon": "💳", "type": "choice", "default": 0,
                                 "options": [[0, "No"], [1, "Yes"]]},
    "Institutional_Policy":     {"label": "Institutional Policy",     "icon": "🏛️", "type": "choice", "default": 0,
                                 "options": [[0, "0"], [1, "1"], [2, "2"]]},
    "Burnout_Risk_Level":       {"label": "Burnout Risk Level",       "icon": "🔥", "type": "choice", "default": 1,
                                 "options": [[0, "Low"], [1, "Medium"], [2, "High"]]},
}
# ---------------------------------------------------------------------------

UI_FIELDS = []
for name in FEATURES:
    cfg = FIELDS.get(
        name,
        {"label": name.replace("_", " "), "icon": "🔹", "type": "slider", "min": 0, "max": 10, "step": 1, "default": 1},
    )
    UI_FIELDS.append({"name": name, **cfg})

UI_CLASSES = [{"id": c, **CLASS_INFO.get(c, {"label": f"Class {c}", "emoji": "🔵", "color": "#9b5de5"})} for c in CLASSES]

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Logistic Model Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --bg1:#0b1026; --bg2:#1b2a5e; --bg3:#3a1c71;
    --accent1:#00f5d4; --accent2:#9b5de5; --accent3:#f15bb5;
    --glass:rgba(255,255,255,.08); --glass-border:rgba(255,255,255,.18);
    --text:#f4f4ff; --muted:#b9b6d9;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    font-family:'Poppins',system-ui,sans-serif;color:var(--text);min-height:100vh;
    background:linear-gradient(135deg,var(--bg1),var(--bg2),var(--bg3));
    background-size:300% 300%;animation:bgShift 18s ease infinite;overflow-x:hidden;padding:32px 16px;
  }
  @keyframes bgShift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
  .blob{position:fixed;border-radius:50%;filter:blur(70px);opacity:.45;z-index:0;animation:float 14s ease-in-out infinite}
  .b1{width:380px;height:380px;background:var(--accent2);top:-100px;left:-100px}
  .b2{width:320px;height:320px;background:var(--accent1);bottom:-80px;right:-60px;animation-delay:-5s}
  .b3{width:260px;height:260px;background:var(--accent3);top:45%;left:60%;animation-delay:-9s}
  @keyframes float{0%,100%{transform:translate(0,0) scale(1)}33%{transform:translate(40px,-50px) scale(1.1)}66%{transform:translate(-40px,30px) scale(.95)}}

  .wrap{position:relative;z-index:1;max-width:980px;margin:0 auto}
  header{text-align:center;margin-bottom:28px;animation:fadeDown .9s ease both}
  header h1{
    font-size:clamp(2rem,5vw,3.1rem);font-weight:700;
    background:linear-gradient(90deg,var(--accent1),var(--accent2),var(--accent3),var(--accent1));
    background-size:300% auto;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 6s linear infinite;
  }
  header p{color:var(--muted);margin-top:8px;font-weight:300}
  @keyframes shine{to{background-position:300% center}}
  @keyframes fadeDown{from{opacity:0;transform:translateY(-24px)}to{opacity:1;transform:none}}
  @keyframes fadeUp{from{opacity:0;transform:translateY(28px)}to{opacity:1;transform:none}}

  .card{
    background:var(--glass);border:1px solid var(--glass-border);border-radius:24px;
    backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);padding:28px;
    box-shadow:0 20px 60px rgba(0,0,0,.35);animation:fadeUp .9s ease .15s both;
  }
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:18px}
  .field{
    background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);border-radius:18px;padding:16px 18px;
    transition:transform .25s,border-color .25s,box-shadow .25s;opacity:0;animation:fadeUp .7s ease forwards;
  }
  .field:hover{transform:translateY(-4px);border-color:var(--accent1);box-shadow:0 10px 30px rgba(0,245,212,.15)}
  .field .top{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;gap:8px}
  .field .name{display:flex;align-items:center;gap:10px;font-weight:600;font-size:.92rem}
  .field .icon{font-size:1.4rem;display:inline-block;transition:transform .3s}
  .field:hover .icon{transform:scale(1.25) rotate(-8deg)}
  .field .val{font-weight:700;color:var(--accent1);background:rgba(0,245,212,.1);padding:4px 12px;border-radius:999px;font-size:.9rem;min-width:46px;text-align:center}

  input[type=range]{
    -webkit-appearance:none;appearance:none;width:100%;height:8px;border-radius:99px;outline:none;cursor:pointer;
    background:linear-gradient(90deg,var(--accent1) var(--p,50%),rgba(255,255,255,.15) var(--p,50%));
  }
  input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:22px;height:22px;border-radius:50%;border:3px solid #fff;background:linear-gradient(135deg,var(--accent2),var(--accent3));box-shadow:0 0 14px var(--accent2);transition:transform .15s}
  input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.25)}
  input[type=range]::-moz-range-thumb{width:20px;height:20px;border-radius:50%;border:3px solid #fff;background:linear-gradient(135deg,var(--accent2),var(--accent3));box-shadow:0 0 14px var(--accent2)}
  .range-labels{display:flex;justify-content:space-between;color:var(--muted);font-size:.72rem;margin-top:6px}

  .chips{display:flex;gap:8px;flex-wrap:wrap}
  .chip{
    flex:1;min-width:56px;text-align:center;padding:9px 12px;border-radius:12px;cursor:pointer;font-size:.88rem;font-weight:600;
    background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.15);color:var(--muted);
    transition:transform .2s,background .3s,color .3s,box-shadow .3s;user-select:none;
  }
  .chip:hover{transform:translateY(-2px)}
  .chip.active{color:#10101e;background:linear-gradient(90deg,var(--accent1),var(--accent2));box-shadow:0 6px 20px rgba(155,93,229,.45);animation:bump .3s ease}
  @keyframes bump{50%{transform:scale(1.1)}}

  .actions{display:flex;justify-content:center;margin-top:28px}
  button{
    position:relative;overflow:hidden;border:none;cursor:pointer;color:#10101e;font-family:inherit;font-size:1.1rem;font-weight:700;
    padding:16px 48px;border-radius:999px;background:linear-gradient(90deg,var(--accent1),var(--accent2),var(--accent3));background-size:200% auto;
    transition:transform .2s,box-shadow .3s,background-position .6s;box-shadow:0 10px 30px rgba(155,93,229,.45);animation:pulse 2.4s ease-in-out infinite;
  }
  button:hover{transform:translateY(-3px) scale(1.04);background-position:right center;box-shadow:0 16px 40px rgba(241,91,181,.5)}
  button:active{transform:scale(.97)}
  button:disabled{opacity:.7;cursor:wait;animation:none}
  @keyframes pulse{0%,100%{box-shadow:0 10px 30px rgba(155,93,229,.45)}50%{box-shadow:0 10px 46px rgba(0,245,212,.55)}}
  .ripple{position:absolute;border-radius:50%;background:rgba(255,255,255,.6);transform:scale(0);animation:rip .6s linear;pointer-events:none}
  @keyframes rip{to{transform:scale(4);opacity:0}}
  .spinner{display:inline-block;width:18px;height:18px;border:3px solid rgba(0,0,0,.25);border-top-color:#10101e;border-radius:50%;animation:spin .7s linear infinite;vertical-align:-3px;margin-right:8px}
  @keyframes spin{to{transform:rotate(360deg)}}

  .result{margin-top:28px;padding:28px;border-radius:22px;display:none;background:linear-gradient(135deg,rgba(0,245,212,.12),rgba(155,93,229,.16),rgba(241,91,181,.12));border:1px solid var(--glass-border)}
  .result.show{display:block;animation:pop .7s cubic-bezier(.2,1.4,.4,1) both}
  @keyframes pop{from{opacity:0;transform:scale(.6)}to{opacity:1;transform:scale(1)}}
  .result .label{text-align:center;color:var(--muted);letter-spacing:.2em;text-transform:uppercase;font-size:.8rem}
  .result .pred{text-align:center;font-size:clamp(2rem,6vw,3.4rem);font-weight:700;margin:6px 0 22px}
  .bars{display:grid;gap:14px;max-width:640px;margin:0 auto}
  .bar-row .meta{display:flex;justify-content:space-between;font-size:.88rem;margin-bottom:6px;font-weight:600}
  .track{height:14px;border-radius:99px;background:rgba(255,255,255,.12);overflow:hidden}
  .fill{height:100%;width:0;border-radius:99px;transition:width 1.2s cubic-bezier(.2,.9,.3,1);box-shadow:0 0 14px currentColor}
  .bar-row.top .meta{color:#fff}
  .error{color:#ff8fa3;margin-top:18px;text-align:center;display:none}
  footer{text-align:center;color:var(--muted);font-size:.8rem;margin-top:22px;font-weight:300}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>

<div class="wrap">
  <header>
    <h1>🤖 Logistic Model Predictor</h1>
    <p>Input निवडा आणि Logistic Regression model चा अंदाज प्रत्येक class च्या संभाव्यतेसह पहा</p>
  </header>

  <div class="card">
    <div class="grid" id="grid"></div>
    <div class="actions"><button id="btn" type="button">✨ Predict</button></div>
    <div class="error" id="err"></div>
    <div class="result" id="result">
      <div class="label">Predicted Class</div>
      <div class="pred" id="pred">-</div>
      <div class="bars" id="bars"></div>
    </div>
  </div>
  <footer>Powered by scikit-learn · Logistic Regression · Flask on Render</footer>
</div>

<script>
const FIELDS = __FIELDS__;
const CLASSES = __CLASSES__;
const grid = document.getElementById('grid');
const values = {};

FIELDS.forEach((f, i) => {
  values[f.name] = f.default;
  const el = document.createElement('div');
  el.className = 'field';
  el.style.animationDelay = (0.25 + i * 0.09) + 's';

  if (f.type === 'choice') {
    el.innerHTML = `
      <div class="top"><div class="name"><span class="icon">${f.icon}</span>${f.label}</div></div>
      <div class="chips"></div>`;
    const chips = el.querySelector('.chips');
    f.options.forEach(([v, text]) => {
      const c = document.createElement('div');
      c.className = 'chip' + (v === f.default ? ' active' : '');
      c.textContent = text;
      c.onclick = () => {
        chips.querySelectorAll('.chip').forEach(x => x.classList.remove('active'));
        c.classList.add('active');
        values[f.name] = v;
      };
      chips.appendChild(c);
    });
  } else {
    el.innerHTML = `
      <div class="top"><div class="name"><span class="icon">${f.icon}</span>${f.label}</div><div class="val"></div></div>
      <input type="range" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.default}">
      <div class="range-labels"><span>${f.min}</span><span>${f.max}</span></div>`;
    const input = el.querySelector('input');
    const val = el.querySelector('.val');
    const update = () => {
      values[f.name] = parseFloat(input.value);
      val.textContent = input.value;
      input.style.setProperty('--p', ((input.value - f.min) / (f.max - f.min) * 100) + '%');
      val.animate([{transform:'scale(1.2)'},{transform:'scale(1)'}], {duration:180});
    };
    input.addEventListener('input', update);
    update();
  }
  grid.appendChild(el);
});

function showResult(data){
  const res = document.getElementById('result');
  res.classList.remove('show'); void res.offsetWidth; res.classList.add('show');

  const top = CLASSES.find(c => c.id === data.prediction) || {label: 'Class ' + data.prediction, emoji: '🔵', color: '#fff'};
  const pred = document.getElementById('pred');
  pred.textContent = top.emoji + ' ' + top.label;
  pred.style.color = top.color;

  const bars = document.getElementById('bars');
  bars.innerHTML = '';
  CLASSES.forEach(c => {
    const p = (data.probabilities[c.id] || 0) * 100;
    const row = document.createElement('div');
    row.className = 'bar-row' + (c.id === data.prediction ? ' top' : '');
    row.innerHTML = `
      <div class="meta"><span>${c.emoji} ${c.label}</span><span class="pct">0.0%</span></div>
      <div class="track"><div class="fill" style="background:${c.color};color:${c.color}"></div></div>`;
    bars.appendChild(row);
    const fill = row.querySelector('.fill');
    const pct = row.querySelector('.pct');
    requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = p + '%'; }));
    const start = performance.now();
    (function tick(now){
      const t = Math.min((now - start) / 1200, 1);
      pct.textContent = (p * (1 - Math.pow(1 - t, 3))).toFixed(1) + '%';
      if (t < 1) requestAnimationFrame(tick);
    })(start);
  });
  res.scrollIntoView({behavior: 'smooth', block: 'center'});
}

const btn = document.getElementById('btn');
btn.addEventListener('click', async (e) => {
  const r = document.createElement('span');
  const rect = btn.getBoundingClientRect();
  const size = Math.max(rect.width, rect.height);
  r.className = 'ripple';
  r.style.width = r.style.height = size + 'px';
  r.style.left = (e.clientX - rect.left - size / 2) + 'px';
  r.style.top = (e.clientY - rect.top - size / 2) + 'px';
  btn.appendChild(r);
  setTimeout(() => r.remove(), 600);

  const err = document.getElementById('err');
  err.style.display = 'none';
  btn.disabled = true;
  const old = btn.innerHTML;
  btn.innerHTML = '<span class="spinner"></span>Predicting...';
  try {
    const resp = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(values)});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Something went wrong');
    showResult(data);
  } catch (ex) {
    err.textContent = '⚠️ ' + ex.message;
    err.style.display = 'block';
  } finally {
    btn.disabled = false;
    btn.innerHTML = old;
  }
});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return PAGE.replace("__FIELDS__", json.dumps(UI_FIELDS)).replace("__CLASSES__", json.dumps(UI_CLASSES))


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        row = {name: float(data[name]) for name in FEATURES}
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid or missing input: {exc}"}), 400

    df = pd.DataFrame([row], columns=FEATURES)
    pred = int(model.predict(df)[0])
    proba = model.predict_proba(df)[0]
    return jsonify({
        "prediction": pred,
        "probabilities": {str(int(c)): float(p) for c, p in zip(model.classes_, proba)},
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
