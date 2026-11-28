"""
Netflix-style Movie Recommender - Web Demo (Flask)
--------------------------------------------------
Needs `model.pkl` (created at the end of the ML notebook) in the same folder.
Run in Colab with the cells in Netflix_Web_Demo.ipynb, or locally: python app.py
"""
import pickle
import numpy as np
from flask import Flask, jsonify, request, render_template_string

# ---------- 1. Load the trained model artifacts ----------
with open("model.pkl", "rb") as f:
    M = pickle.load(f)

titles = np.array(M["titles"])            # (n_movies,)
G = np.array(M["genres"], dtype=float)    # (n_movies, n_genres) binary genre matrix
genre_cols = M["genre_cols"]
VT = np.array(M["components"])            # (k, n_movies)  SVD item-latent matrix
bayes = np.array(M["bayes_rating"])       # popularity-aware average rating per movie
votes = np.array(M["votes"])              # number of ratings per movie
global_mean = float(M["global_mean"])
movie_ids = np.array(M["movie_ids"])
id2pos = {int(m): i for i, m in enumerate(movie_ids)}


def minmax(x):
    rng = x.max() - x.min()
    return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)


# ---------- 2. Recommendation logic ----------
def recommend(user_ratings, mode="hybrid", n=10, min_votes=20):
    """user_ratings: {movie_id: rating(1-5)}. Returns list of dicts."""
    pos = np.array([id2pos[int(m)] for m in user_ratings])
    r = np.array([float(user_ratings[m]) for m in user_ratings])
    u_mean = r.mean()

    # Collaborative: mean-centre -> project into latent space -> reconstruct
    x = np.zeros(len(titles))
    x[pos] = r - u_mean
    latent = x @ VT.T                      # same as TruncatedSVD.transform
    collab = latent @ VT + u_mean          # predicted ratings for all movies

    # Content-based: genre profile weighted by how much the user liked each movie
    w = r - u_mean if np.abs(r - u_mean).sum() > 0 else r - 3
    profile = w @ G[pos]
    denom = np.linalg.norm(profile) * np.linalg.norm(G, axis=1)
    content = np.divide(G @ profile, denom, out=np.zeros(len(titles)), where=denom > 0)
    content = content + 0.15 * minmax(bayes)       # small quality prior

    if mode == "collaborative":
        score = minmax(collab)
    elif mode == "content":
        score = minmax(content)
    else:  # hybrid
        score = 0.6 * minmax(collab) + 0.4 * minmax(content)

    score = score.copy()
    score[pos] = -1                        # never recommend already-rated movies
    score[votes < min_votes] = -1          # skip very obscure titles
    top = np.argsort(-score)[:n]
    out = []
    for i in top:
        out.append({
            "id": int(movie_ids[i]),
            "title": str(titles[i]),
            "score": round(float(score[i]), 3),
            "predicted_rating": round(float(np.clip(collab[i], 1, 5)), 2),
            "genres": [g for g, v in zip(genre_cols, G[i]) if v == 1],
        })
    return out


# ---------- 3. Flask routes ----------
app = Flask(__name__)


@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/api/search")
def search():
    q = request.args.get("q", "").strip().lower()
    if len(q) < 2:
        return jsonify([])
    idx = [i for i, t in enumerate(titles) if q in t.lower()]
    idx = sorted(idx, key=lambda i: -votes[i])[:8]
    return jsonify([{"id": int(movie_ids[i]), "title": str(titles[i])} for i in idx])


@app.route("/api/popular")
def popular():
    idx = np.argsort(-votes)[:12]
    return jsonify([{"id": int(movie_ids[i]), "title": str(titles[i])} for i in idx])


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    data = request.get_json(force=True)
    ratings = {int(k): float(v) for k, v in data.get("ratings", {}).items()}
    if len(ratings) < 1:
        return jsonify({"error": "Rate at least one movie."}), 400
    recs = recommend(ratings, data.get("mode", "hybrid"), int(data.get("n", 10)))
    return jsonify(recs)


PAGE = """
<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Movie Recommender</title>
<style>
 :root{--red:#E50914;--bg:#141414;--card:#1f1f1f;--muted:#9a9a9a}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:#fff;font-family:Segoe UI,Arial,sans-serif}
 header{padding:18px 32px;border-bottom:1px solid #2a2a2a}
 header h1{margin:0;color:var(--red);letter-spacing:2px;font-size:26px}
 header span{color:var(--muted);font-size:13px;margin-left:12px}
 main{display:grid;grid-template-columns:1fr 1.2fr;gap:24px;padding:24px 32px}
 @media(max-width:850px){main{grid-template-columns:1fr}}
 section{background:var(--card);border-radius:10px;padding:20px}
 h2{margin:0 0 12px;font-size:18px}
 input,select{width:100%;padding:10px;border-radius:6px;border:1px solid #333;background:#2b2b2b;color:#fff;font-size:14px}
 .chips{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}
 .chip{background:#2b2b2b;border:1px solid #3a3a3a;border-radius:16px;padding:5px 10px;font-size:12px;cursor:pointer}
 .chip:hover{border-color:var(--red)}
 .item{display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid #2c2c2c;font-size:14px;gap:8px}
 .stars button{background:none;border:none;color:#555;font-size:20px;cursor:pointer;padding:0 1px}
 .stars button.on{color:#f5c518}
 .x{color:var(--muted);cursor:pointer;margin-left:8px}
 .row{display:flex;gap:10px;margin-top:14px}
 .btn{background:var(--red);color:#fff;border:none;border-radius:6px;padding:11px 18px;font-weight:600;cursor:pointer;font-size:14px}
 .btn:hover{filter:brightness(1.15)}
 .sugg{margin-top:6px}.sugg div{padding:7px 10px;background:#2b2b2b;cursor:pointer;font-size:13px;border-bottom:1px solid #222}
 .sugg div:hover{background:#383838}
 .rec{display:flex;gap:12px;align-items:center;padding:12px;margin-bottom:10px;background:#262626;border-radius:8px}
 .rank{font-size:26px;font-weight:700;color:var(--red);width:34px;text-align:center}
 .meta{font-size:12px;color:var(--muted);margin-top:3px}
 .bar{height:5px;background:#3a3a3a;border-radius:3px;margin-top:6px}.bar i{display:block;height:100%;background:var(--red);border-radius:3px}
 .pred{margin-left:auto;text-align:right;font-size:13px}.pred b{font-size:18px;color:#f5c518}
 .empty{color:var(--muted);font-size:14px}
</style></head><body>
<header><h1>MOVIEFLIX <span>Collaborative (SVD) + Content-Based Recommender</span></h1></header>
<main>
 <section>
  <h2>1. Rate a few movies you know</h2>
  <input id="q" placeholder="Search a movie, e.g. Toy Story, Batman..." autocomplete="off">
  <div id="sugg" class="sugg"></div>
  <div class="meta" style="margin-top:12px">Or pick a popular one:</div>
  <div id="pop" class="chips"></div>
  <h2 style="margin-top:16px">Your ratings</h2>
  <div id="mine"><div class="empty">Nothing rated yet.</div></div>
  <div class="row">
   <select id="mode" style="flex:1">
     <option value="hybrid">Hybrid (best)</option>
     <option value="collaborative">Collaborative Filtering (SVD)</option>
     <option value="content">Content-Based (genres)</option>
   </select>
   <button class="btn" onclick="go()">Recommend</button>
  </div>
 </section>
 <section>
  <h2>2. Top picks for you</h2>
  <div id="out"><div class="empty">Rate at least 3 movies, then press Recommend.</div></div>
 </section>
</main>
<script>
let mine = {};   // id -> {title, rating}
const $ = id => document.getElementById(id);
function add(m){ if(!mine[m.id]) mine[m.id]={title:m.title,rating:4}; $('sugg').innerHTML=''; $('q').value=''; draw(); }
function setR(id,r){ mine[id].rating=r; draw(); }
function del(id){ delete mine[id]; draw(); }
function draw(){
  const ids = Object.keys(mine);
  if(!ids.length){ $('mine').innerHTML='<div class="empty">Nothing rated yet.</div>'; return; }
  $('mine').innerHTML = ids.map(id=>{
    const m=mine[id];
    const stars=[1,2,3,4,5].map(s=>`<button class="${s<=m.rating?'on':''}" onclick="setR(${id},${s})">&#9733;</button>`).join('');
    return `<div class="item"><span>${m.title}</span><span><span class="stars">${stars}</span><span class="x" onclick="del(${id})">&#10005;</span></span></div>`;
  }).join('');
}
$('q').addEventListener('input', async e=>{
  const v=e.target.value; if(v.length<2){$('sugg').innerHTML='';return;}
  const r=await (await fetch('/api/search?q='+encodeURIComponent(v))).json();
  $('sugg').innerHTML=r.map(m=>`<div data-id="${m.id}" data-t="${m.title.replace(/"/g,'&quot;')}">${m.title}</div>`).join('');
  [...$('sugg').children].forEach(d=>d.onclick=()=>add({id:d.dataset.id,title:d.dataset.t}));
});
(async()=>{
  const p=await (await fetch('/api/popular')).json();
  $('pop').innerHTML=p.map(m=>`<span class="chip" data-id="${m.id}" data-t="${m.title.replace(/"/g,'&quot;')}">${m.title}</span>`).join('');
  [...$('pop').children].forEach(d=>d.onclick=()=>add({id:d.dataset.id,title:d.dataset.t}));
})();
async function go(){
  const ids=Object.keys(mine);
  if(!ids.length){ $('out').innerHTML='<div class="empty">Rate at least one movie first.</div>'; return; }
  const ratings={}; ids.forEach(i=>ratings[i]=mine[i].rating);
  $('out').innerHTML='<div class="empty">Thinking...</div>';
  const r=await fetch('/api/recommend',{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify({ratings,mode:$('mode').value,n:10})});
  const recs=await r.json();
  $('out').innerHTML=recs.map((m,i)=>`
   <div class="rec"><div class="rank">${i+1}</div>
    <div style="flex:1"><div>${m.title}</div><div class="meta">${m.genres.join(' · ')}</div>
     <div class="bar"><i style="width:${Math.round(m.score*100)}%"></i></div></div>
    <div class="pred">predicted<br><b>${m.predicted_rating}</b>/5</div></div>`).join('');
}
</script></body></html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
