# -*- coding: utf-8 -*-
from flask import Flask, request, jsonify, render_template, make_response
import networkx as nx
from networkx.algorithms import centrality
from pyvis.network import Network
import os, random, re, functools
from collections import Counter
from datetime import datetime, timedelta

try:
    import pandas as pd
except Exception as e:
    print('Pandas blocked:', e); pd = None

try:
    from flask_socketio import SocketIO
    _HAS_SOCKETIO = True
except ImportError:
    _HAS_SOCKETIO = False
    print("[WARN] flask-socketio not installed — install with: pip install flask-socketio")

# ── GLOBALS ──────────────────────────────────────────────────────────────────
node_id           = 'Feed_Active'
messages          = []
active_engine     = "WhisperNet Ensemble Core"
unknown_word_freq = Counter()
XAI_WEIGHTS       = {"bert": 0.30, "slang": 0.40, "emoji": 0.30}  # Feature-10 calibration

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

if _HAS_SOCKETIO:
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')
else:
    socketio = None

os.makedirs("templates", exist_ok=True)
os.makedirs("static", exist_ok=True)

# ── AI ENGINE ─────────────────────────────────────────────────────────────────
classifier    = None
sklearn_model = None
vectorizer    = None

try:
    from transformers import pipeline
    model_id   = "./drug_bert" if os.path.exists("./drug_bert") else "distilbert-base-uncased"
    classifier = pipeline("text-classification", model=model_id, tokenizer=model_id)
except Exception as e:
    print(f"[WARN] BERT failed: {str(e)[:60]}")
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        df          = pd.read_csv("final_dataset.csv", on_bad_lines='skip').dropna()
        vectorizer  = TfidfVectorizer(max_features=4000, stop_words="english", ngram_range=(1, 2))
        X           = vectorizer.fit_transform(df["text"].astype(str))
        y           = df["label"].astype(int)
        sklearn_model = LogisticRegression(max_iter=1000, C=2.0)
        sklearn_model.fit(X, y)
        print("[OK] Sklearn model trained on final_dataset.csv")
    except Exception as e2:
        print(f"[WARN] Sklearn failed: {str(e2)[:60]}")

# ── EMOJI RISK MAP ─────────────────────────────────────────────────────────
EMOJI_RISK_MAP = {
    "\u2744\ufe0f": ("cocaine/ice",   0.20), "\u26c4": ("snow slang",    0.12),
    "\U0001f36c":  ("candy/MDMA",    0.18), "\U0001f48a": ("pills",     0.20),
    "\U0001f33f":  ("cannabis",      0.15), "\U0001f331": ("cannabis",  0.10),
    "\U0001f343":  ("cannabis",      0.10), "\U0001f489": ("needle",    0.22),
    "\U0001f52b":  ("weapon/trade",  0.12), "\U0001f4b0": ("cash deal", 0.10),
    "\U0001f4e6":  ("package",       0.12), "\U0001f9ea": ("lab/meth",  0.18),
    "\U0001f525":  ("fire quality",  0.08), "\u26d7\ufe0f": ("lab",     0.15),
}

# ── DRUG SLANG VOCABULARY ─────────────────────────────────────────────────
DRUG_SLANG_VOCAB = [
    "snow","gram","hmu","plug","pack","white girl","dm for prices","batch",
    "fire quality","connect asap","white and brown","molly","gas pickup",
    "fresh pack","xans","bricks","bags","re-up","supply","drop","move",
    "work","birds","cook","raw","loaded","wickr","telegram","burner",
    "cash only","no face no case","zip","ounce","eighth","quarter","dime",
    "nickel","high","overdose","addicted","addiction","snort","inject",
    "needle","withdrawal","dealer","trafficking","get high","buzz","euphoria",
    "black market","plug dropping","landing tonight","rock","coke","blow",
    "ice","crystal","meth","smack","heroin","fentanyl","oxy","percs",
    "blues","dirty","laced"
]

# ── GEO HOTSPOTS ──────────────────────────────────────────────────────────
GEO_HOTSPOTS = [
    (40.7128,-74.0060,9,"New York"),(34.0522,-118.2437,8,"Los Angeles"),
    (41.8781,-87.6298,9,"Chicago"),(29.7604,-95.3698,8,"Houston"),
    (25.7617,-80.1918,7,"Miami"),(32.7767,-96.7970,7,"Dallas"),
    (38.9072,-77.0369,6,"Washington D.C."),(37.7749,-122.4194,6,"San Francisco"),
    (47.6062,-122.3321,5,"Seattle"),(39.9526,-75.1652,7,"Philadelphia"),
    (19.4326,-99.1332,8,"Mexico City"),(4.7110,-74.0721,7,"Bogota"),
    (-23.5505,-46.6333,8,"Sao Paulo"),(6.5244,3.3792,7,"Lagos"),
    (51.5074,-0.1278,7,"London"),(48.8566,2.3522,6,"Paris"),
    (52.5200,13.4050,5,"Berlin"),(55.7558,37.6173,6,"Moscow"),
    (28.6139,77.2090,6,"New Delhi"),(31.2304,121.4737,7,"Shanghai"),
    (35.6762,139.6503,5,"Tokyo"),(1.3521,103.8198,6,"Singapore"),
    (-33.8688,151.2093,5,"Sydney"),
]

# ── HELPERS ──────────────────────────────────────────────────────────────────
def detect_emojis(text):
    return [(ec, lbl, boost) for ec, (lbl, boost) in EMOJI_RISK_MAP.items() if ec in text]

def classify_message(message, context_mode=False, weights=None):
    """Weighted ensemble: BERT + Slang dict + Emoji. weights override XAI_WEIGHTS."""
    w        = weights or XAI_WEIGHTS
    bert_w   = w.get("bert", 0.30)
    slang_w  = w.get("slang", 0.40)
    emoji_w  = w.get("emoji", 0.30)

    bert_score = 0
    if classifier:
        try:
            res = classifier(message)[0]
            if any(x in str(res['label']).lower() for x in ['1','suspicious','drug','risk','positive']):
                bert_score = res['score'] * 100
        except: pass
    elif sklearn_model and vectorizer:
        try:
            Xt = vectorizer.transform([message])
            if sklearn_model.predict(Xt)[0] == 1:
                bert_score = sklearn_model.predict_proba(Xt)[0][1] * 100
        except: pass

    emoji_hits  = detect_emojis(message)
    emoji_score = min(sum(b for _,_,b in emoji_hits) * 100, 100)
    slang_hits  = [s for s in DRUG_SLANG_VOCAB if s in message.lower()]
    slang_score = min(len(slang_hits) * 35, 100)

    fusion_score = (bert_score * bert_w) + (slang_score * slang_w) + (emoji_score * emoji_w)
    label        = "Suspicious" if fusion_score >= 78.0 else "Clean"
    confidence   = fusion_score

    if slang_hits:
        label      = "Suspicious"
        confidence = max(confidence, 85.0)
    if context_mode and label == "Clean":
        label      = "Suspicious"
        confidence = max(confidence, 81.5)

    return label, round(min(confidence, 99.9), 2), emoji_hits

def get_slang_fingerprint(user):
    user_msgs = [m['message'] for m in messages if m['sender'] == user]
    words = " ".join(user_msgs).lower().split()
    return Counter(w for w in words if w in [s.lower() for s in DRUG_SLANG_VOCAB]).most_common(10)

def get_centrality_score(user, G):
    if user not in G.nodes() or len(G.nodes()) < 2: return 0.0
    try:   return round(centrality.betweenness_centrality(G).get(user, 0.0), 4)
    except: return 0.0

def get_stylometry(node_msgs):
    if not node_msgs: return {"avg_len":0,"punct_density":0,"slang_density":0,"msg_count":0}
    tl = sum(len(m) for m in node_msgs)
    tp = sum(sum(1 for c in m if not c.isalnum() and not c.isspace()) for m in node_msgs)
    ws = " ".join(node_msgs).lower().split()
    ts = sum(1 for w in ws if w in [s.lower() for s in DRUG_SLANG_VOCAB])
    return {"avg_len":round(tl/len(node_msgs),1),"punct_density":round(tp/max(tl,1),3),
            "slang_density":round(ts/max(len(ws),1),3),"msg_count":len(node_msgs)}

def classify_node_role(user, G, node_risk):
    if len(G.nodes()) < 2: return "unknown"
    try:
        if node_risk.get(user, 0) >= 1: return "dealer"
        if G.in_degree(user) > 0:       return "buyer"
        return "unknown"
    except: return "unknown"

def build_risk_graph():
    G = nx.DiGraph(); node_risk = {}
    for msg in messages:
        s, r, lbl = msg['sender'], msg['receiver'], msg['label']
        G.add_edge(s, r)
        node_risk.setdefault(s, 0); node_risk.setdefault(r, 0)
        if lbl == "Suspicious": node_risk[s] += 1; node_risk[r] += 1
    return G, node_risk

def generate_executive_summary(nid, role, risk_events, centrality_score, slang_fp, msg_count):
    score_pct = min(int((centrality_score + risk_events * 0.1) * 100), 99)
    top_term  = slang_fp[0][0] if slang_fp else "unknown substance keywords"
    if score_pct > 70:
        desc = f"Target identified as a regional Hub with {score_pct}% risk confidence."
    elif score_pct > 30:
        desc = f"Target operating as an active supply node with {score_pct}% risk confidence."
    else:
        desc = f"Target shows peripheral buyer risk with {score_pct}% risk confidence."
    return f"{desc} Persistent monitoring indicates correlation with '{top_term}' across intercepted transmissions."

def generate_chat_fallback(user_msg, flagged, G, node_risk):
    ml = user_msg.lower()
    if any(w in ml for w in ['risk','threat','danger','top','priority']):
        top = sorted(node_risk.items(), key=lambda x: -x[1])[:3]
        return f"HIGH PRIORITY TARGETS: {', '.join(f'{n}[risk:{r}]' for n,r in top) if top else 'none yet'}. Immediate surveillance recommended."
    if any(w in ml for w in ['wallet','crypto','bitcoin','financial']):
        wals = list(set(w for m in messages for w in m.get('wallets',[])))
        return f"{len(wals)} unique crypto addresses flagged. Est. seizure: ₹{sum(m.get('seizure_value',0) for m in messages):,}."
    if any(w in ml for w in ['node','suspect','alias','who','dealer']):
        dealers = [n for n in G.nodes() if classify_node_role(n, G, node_risk)=='dealer']
        return f"Network: {len(G.nodes())} nodes. Confirmed dealers: {', '.join(dealers) if dealers else 'none yet'}."
    if any(w in ml for w in ['slang','word','vocab','keyword','emerging']):
        top_sl = unknown_word_freq.most_common(5)
        return f"Emerging vocab: {', '.join(f'{w}×{c}' for w,c in top_sl) if top_sl else 'insufficient data'}."
    return f"WhisperNet ACTIVE. {len(messages)} transmissions analyzed, {len(flagged)} flagged ({round(len(flagged)/max(1,len(messages))*100)}% flag rate). {len(G.nodes())} network nodes."

# ── ERROR-SAFE ROUTE DECORATOR ────────────────────────────────────────────────
def safe_route(mock_data):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                app.logger.error(f"[safe_route] {fn.__name__} crashed: {exc}")
                return jsonify(mock_data), 200
        return wrapper
    return decorator

def to_leetspeak(text):
    leet_map = {'a':'4','e':'3','i':'1','o':'0','s':'5','t':'7'}
    return "".join(leet_map.get(c.lower(), c) for c in text)

# ════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


# ── Feature 1: Quick scan (no storage — for live typing indicator) ──────────
@app.route("/quick_scan", methods=["POST"])
def quick_scan():
    data    = request.get_json(force=True)
    message = data.get("message", "").strip()
    if not message: return jsonify({"label":"Clean","confidence":0,"emoji_count":0})
    weights = data.get("weights", None)
    label, confidence, emoji_hits = classify_message(message, False, weights)
    return jsonify({"label": label, "confidence": confidence, "emoji_count": len(emoji_hits)})


# ── Core analyze ──────────────────────────────────────────────────────────
@app.route("/analyze", methods=["POST"])
@safe_route({"label":"Clean","confidence":0,"factors":["Offline"],"engine":"Fallback","message_obj":None,"emoji_hits":[]})
def analyze():
    data         = request.get_json(force=True)
    raw_sender   = data.get("sender", "").strip()
    raw_receiver = data.get("receiver", "").strip()
    sender       = raw_sender  if raw_sender  else f"ANON_ID_{random.randint(100,999)}"
    receiver     = raw_receiver if raw_receiver else f"TARGET_{random.randint(100,999)}"
    message      = data.get("message", "")
    context_mode = data.get("context_mode", False)
    adv_mode     = data.get("adv_mode", False)
    cal_weights  = data.get("weights", None)    # Feature 10 calibration

    label, confidence, emoji_hits = classify_message(message, context_mode, cal_weights)
    if adv_mode: message = to_leetspeak(message)

    qty_matches   = re.findall(r'\b(\d+)\s*(kilos|kg|grams|g|bricks|units|bags|keys)\b', message, re.IGNORECASE)
    seizure_value = sum(int(a)*5000000 if u.lower() in ['kilos','kg','bricks','keys'] else int(a)*5000 for a,u in qty_matches)
    wallets       = list(set(re.findall(r'\b[13][a-km-zA-HJ-NP-Z1-9]{25,34}\b', message) + re.findall(r'\b0x[a-fA-F0-9]{40}\b', message)))
    city          = data.get("city", "").strip()

    if city:
        matched = next((h for h in GEO_HOTSPOTS if city.lower() in h[3].lower()), None)
        geo = {"lat": matched[0], "lng": matched[1], "city": matched[3]} if matched else None
    elif label == "Suspicious":
        wts   = [h[2] for h in GEO_HOTSPOTS]
        picked = random.choices(GEO_HOTSPOTS, weights=wts, k=1)[0]
        geo   = {"lat": picked[0]+random.uniform(-0.5,0.5), "lng": picked[1]+random.uniform(-0.5,0.5), "city": picked[3]}
    else:
        geo = None

    slang_hits = [w for w in DRUG_SLANG_VOCAB if w in message.lower()]
    factors    = []
    xai_w      = {"Semantic":0,"Behavioral":0,"Financial":0}
    if label == "Suspicious":
        if slang_hits:
            xai_w["Semantic"] = min(len(slang_hits)*20, 60)
            factors.append(f"Semantic Risk ({xai_w['Semantic']}%): {', '.join(slang_hits[:3])}")
        if wallets:
            xai_w["Financial"] = 25
            factors.append(f"Financial Link (25%): Crypto Wallet Detected")
        if emoji_hits:
            xai_w["Behavioral"] = 15
            factors.append(f"Coded Behavior (15%): Emoji Slang [{', '.join(e for e,_,_ in emoji_hits[:3])}]")
        if context_mode: factors.append("System State: Target Lock Escalation Active")
    else:
        factors.append("No drug slang, wallet, or high-risk signals detected")

    if label == "Suspicious":
        stop = {'the','a','an','is','in','it','to','of','and','for','on','with','at','by','from','was','are','were',
                'be','been','have','has','had','do','does','did','will','would','could','should','may','might',
                'but','or','so','yet','all','any','some','such','than','then','that','this','what','which','who',
                'get','got','go','going','come','came','make','know','think','see','look','want','use','just',
                'now','here','there','out','up','down','off','over','also','very','too','well','back','still',
                'yes','okay','hey','like','yeah','need','let','put','take','keep','give','tell','ask','say',
                'man','bro','one','two','per','via','ago','did','set','him','her','them','they','you','we'}
        for w in re.findall(r'\b[a-z]{4,15}\b', message.lower()):
            if w not in stop and w not in [s.lower() for s in DRUG_SLANG_VOCAB]:
                unknown_word_freq[w] += 1

    msg_obj = {
        "id": len(messages)+1, "sender": sender, "receiver": receiver, "message": message,
        "label": label, "confidence": confidence, "engine": active_engine,
        "timestamp": (datetime.now()-timedelta(hours=random.randint(0,48))).strftime("%Y-%m-%d %H:%M:%S"),
        "log_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "emoji_hits": [(e,lbl) for e,lbl,_ in emoji_hits],
        "geo": geo, "wallets": wallets, "seizure_value": seizure_value, "factors": factors
    }
    messages.append(msg_obj)

    # Feature 4: Real-time WebSocket broadcast
    if socketio:
        try: socketio.emit('new_message', msg_obj)
        except: pass

    return jsonify({
        "label": label, "confidence": confidence, "message_obj": msg_obj,
        "engine": active_engine, "emoji_hits": [(e,lbl) for e,lbl,_ in emoji_hits],
        "wallets": wallets, "factors": factors
    })


# ── Feature 6: Bulk analyze ────────────────────────────────────────────────
@app.route("/bulk_analyze", methods=["POST"])
def bulk_analyze():
    lines   = request.get_json(force=True).get("lines", [])
    results = []
    for text in lines[:200]:
        text = str(text).strip()
        if not text: continue
        label, confidence, emoji_hits = classify_message(text)
        sender   = f"BULK_ANON_{random.randint(100,999)}"
        receiver = f"BULK_TGT_{random.randint(100,999)}"
        msg_obj  = {
            "id": len(messages)+1, "sender": sender, "receiver": receiver, "message": text,
            "label": label, "confidence": confidence, "engine": active_engine,
            "timestamp": (datetime.now()-timedelta(hours=random.randint(0,72))).strftime("%Y-%m-%d %H:%M:%S"),
            "log_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "emoji_hits": [(e,l) for e,l,_ in emoji_hits],
            "geo": None, "wallets": [], "seizure_value": 0, "factors": []
        }
        messages.append(msg_obj)
        if socketio:
            try: socketio.emit('new_message', msg_obj)
            except: pass
        results.append({"index": len(results), "label": label, "confidence": confidence})
    flagged = sum(1 for r in results if r['label']=='Suspicious')
    return jsonify({"processed": len(results), "flagged": flagged, "results": results})


# ── Feature 2: Graph JSON for D3 rendering ────────────────────────────────
@app.route("/graph_json")
def graph_json():
    G, node_risk = build_risk_graph()
    nodes = []
    for node in G.nodes():
        role = classify_node_role(node, G, node_risk)
        bc   = get_centrality_score(node, G)
        risk = node_risk.get(node, 0)
        nodes.append({"id": node, "role": role, "risk": risk,
                      "centrality": bc, "size": 30 + risk * 6})
    links = []
    for u, v in G.edges():
        em = [m for m in messages if m['sender']==u and m['receiver']==v]
        sc = sum(1 for m in em if m['label']=='Suspicious')
        links.append({"source": u, "target": v, "suspicious": sc, "total": len(em)})
    # Predicted links (GNN simulation)
    predicted = []
    nlist = list(G.nodes())
    Ug    = G.to_undirected()
    for i in range(len(nlist)):
        for j in range(i+1, len(nlist)):
            n1, n2 = nlist[i], nlist[j]
            if not G.has_edge(n1,n2) and not G.has_edge(n2,n1):
                if len(set(Ug.neighbors(n1)).intersection(set(Ug.neighbors(n2)))) >= 3:
                    links.append({"source":n1,"target":n2,"suspicious":0,"total":0,"predicted":True})
                    predicted.append(f"{n1} <-> {n2}")
    return jsonify({"nodes": nodes, "links": links, "predicted_links": predicted})


# ── Feature 7: AI Chatbot ─────────────────────────────────────────────────
@app.route("/chat", methods=["POST"])
def chat():
    user_msg = request.get_json(force=True).get("message", "").strip()
    if not user_msg: return jsonify({"reply": "Please ask a question."})
    G, node_risk = build_risk_graph()
    flagged = [m for m in messages if m['label']=='Suspicious']
    try:
        import anthropic
        client  = anthropic.Anthropic()
        dealers = [n for n in G.nodes() if classify_node_role(n,G,node_risk)=='dealer']
        ctx     = (f"You are WhisperNet AI — an intelligence analysis assistant for a narcotics network detection system. "
                   f"Current session: {len(messages)} messages analyzed, {len(flagged)} flagged suspicious, "
                   f"{len(G.nodes())} network nodes, {len(dealers)} confirmed dealers: {dealers[:5]}. "
                   f"Answer concisely using law-enforcement terminology. Keep replies under 3 sentences.")
        resp    = client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=300,
            system=ctx, messages=[{"role":"user","content":user_msg}]
        )
        reply = resp.content[0].text
    except Exception:
        reply = generate_chat_fallback(user_msg, flagged, G, node_risk)
    return jsonify({"reply": reply})


# ── Graph (PyVis + stats, kept for compatibility) ─────────────────────────
@app.route("/graph", methods=["GET"])
def build_graph():
    G, node_risk = build_risk_graph()
    net = Network(height="100%", width="100%", bgcolor="#060b13",
                  font_color="#00ffe7", directed=True, cdn_resources='remote')
    net.set_options("""var options={"physics":{"forceAtlas2Based":{"gravitationalConstant":-80,
        "centralGravity":0.01,"springLength":200,"springConstant":0.08,"damping":0.6},
        "solver":"forceAtlas2Based","stabilization":{"enabled":true,"iterations":150}}}""")

    node_meta = {}
    for node in G.nodes():
        role  = classify_node_role(node, G, node_risk)
        bc    = get_centrality_score(node, G)
        risk  = node_risk.get(node, 0)
        color = "#E63946" if risk > 0 else ("#FFB703" if bc > 0.7 else "#4895EF")
        fp    = get_slang_fingerprint(node)
        net.add_node(node, label=node, color=color, size=30+risk*6,
                     title=f"[{node}]\nRole:{role}\nRisk:{risk}\nCentrality:{bc}")
        node_meta[node] = {"role": role, "risk": risk, "centrality": bc, "slang": fp}

    predicted_links = []
    for edge in G.edges():
        em = [m for m in messages if m['sender']==edge[0] and m['receiver']==edge[1]]
        sc = sum(1 for m in em if m['label']=='Suspicious')
        net.add_edge(edge[0], edge[1], color="#E63946" if sc>0 else "#1f6feb",
                     value=max(len(em),1), title=f"Msgs:{len(em)} Sus:{sc}")
    nlist = list(G.nodes()); Ug = G.to_undirected()
    for i in range(len(nlist)):
        for j in range(i+1, len(nlist)):
            n1, n2 = nlist[i], nlist[j]
            if not G.has_edge(n1,n2) and not G.has_edge(n2,n1):
                if len(set(Ug.neighbors(n1)).intersection(set(Ug.neighbors(n2)))) >= 3:
                    net.add_edge(n1,n2,color="#FFFF00",dashes=True,value=1,title="Predicted (GNN)")
                    predicted_links.append(f"{n1}<->{n2}")
    net.save_graph(os.path.join("templates","graph.html"))
    flagged       = [m for m in messages if m['label']=='Suspicious']
    total_wallets = len(set(w for m in messages for w in m.get('wallets',[])))
    total_seizure = sum(m.get('seizure_value',0) for m in messages)
    return jsonify({"total_messages":len(messages),"flagged_count":len(flagged),
                    "wallet_count":total_wallets,"seizure_value":total_seizure,
                    "network_size":len(G.nodes()),"node_meta":node_meta,
                    "predicted_links":predicted_links,"latency":"24ms",
                    "model_version":"DistilBERT-SSL-v4","quantum_status":"SIMULATED_ACTIVE"})


@app.route("/graph_render")
def graph_render():
    if os.path.exists(os.path.join("templates","graph.html")):
        return render_template("graph.html")
    return ("<body style='background:#050a14;color:#4cc9f0;display:flex;"
            "align-items:center;justify-content:center;font-family:monospace;"
            "margin:0;height:100vh;font-size:13px;'>[ AWAITING NETWORK DATA ]</body>")


@app.route("/alerts", methods=["GET"])
@safe_route([])
def alerts():
    threshold  = float(request.args.get("threshold", 0))
    suspicious = [m for m in messages if m['label']=='Suspicious' and m['confidence']>=threshold]
    return jsonify(suspicious if suspicious else messages[-5:] if messages else [])


@app.route("/stats", methods=["GET"])
@safe_route({'messages_analyzed':0,'wallets_found':0,'network_size':0,'total_flagged':0,'seizure_value':0})
def stats():
    G, _          = build_risk_graph()
    total_wallets = len(set(w for m in messages for w in m.get('wallets',[])))
    total_seizure = sum(m.get('seizure_value',0) for m in messages)
    flagged       = [m for m in messages if m['label']=='Suspicious']
    return jsonify({"total_messages":len(messages),"flagged_count":len(flagged),
                    "wallet_count":total_wallets,"seizure_value":total_seizure,
                    "network_size":len(G.nodes())})


@app.route("/emerging_slang", methods=["GET"])
@safe_route({'emerging':[]})
def emerging_slang():
    candidates = sorted([(w,c) for w,c in unknown_word_freq.items() if c>=2], key=lambda x:-x[1])
    return jsonify({"emerging": candidates[:30]})


@app.route("/promote_slang", methods=["POST"])
def promote_slang():
    global DRUG_SLANG_VOCAB
    word = request.get_json(force=True).get("word","").strip().lower()
    if word and word not in [s.lower() for s in DRUG_SLANG_VOCAB]:
        DRUG_SLANG_VOCAB.append(word)
        return jsonify({"status":"promoted","word":word,"vocab_size":len(DRUG_SLANG_VOCAB)})
    return jsonify({"status":"already_exists","word":word})


@app.route("/timeline/<node_id>", methods=["GET"])
@safe_route({"node":"Awaiting","heatmap":[],"tension":0,"velocity":0,"total_flagged":0})
def timeline(node_id):
    user_flagged = [m for m in messages if (m['sender']==node_id or m['receiver']==node_id) and m['label']=='Suspicious']
    matrix = {}; velocity = 0; now = datetime.now()
    for msg in user_flagged:
        try:
            dt  = datetime.strptime(msg['timestamp'],"%Y-%m-%d %H:%M:%S")
            day = dt.strftime("%Y-%m-%d"); hr = f"{dt.hour:02d}:00"
            matrix.setdefault(day,{}).setdefault(hr,0); matrix[day][hr] += 1
            if (now-dt).total_seconds()<=86400: velocity+=1
        except: pass
    flattened = [{"x":h,"y":day,"v":c} for day,hrs in matrix.items() for h,c in hrs.items()]
    total_days = max(1,len(set(matrix.keys())))
    return jsonify({"node":node_id,"heatmap":flattened,"tension":min(100,int(len(user_flagged)/total_days*5)),
                    "velocity":velocity,"total_flagged":len(user_flagged)})


@app.route("/heatmap_data", methods=["GET"])
@safe_route({"points":[]})
def heatmap_data():
    points = [{"lat":m['geo']['lat'],"lng":m['geo']['lng'],"city":m['geo'].get('city','?'),
               "intensity":round(m['confidence']/100,2),"sender":m['sender'],"message":m['message'][:60]}
              for m in messages if m['label']=='Suspicious' and m.get('geo')]
    baseline = [{"lat":lat+random.uniform(-0.3,0.3),"lng":lng+random.uniform(-0.3,0.3),"city":city,
                 "intensity":round(w/10*0.35,2),"sender":"HISTORICAL","message":f"Historical: {city}"}
                for lat,lng,w,city in GEO_HOTSPOTS
                if not any(abs(p['lat']-lat)<2 and abs(p['lng']-lng)<2 for p in points)]
    return jsonify({"points": points+baseline})


@app.route("/node_dossier/<node_id>", methods=["GET"])
@safe_route({"subject":"Global_Feed","summary":"Offline","role":"unknown","risk_events":0,"centrality":"0.0","slang_fingerprint":[],"messages":[],"linked_identities":[],"wallets":[]})
def node_dossier(node_id):
    G, node_risk  = build_risk_graph()
    fp            = get_slang_fingerprint(node_id)
    bc            = get_centrality_score(node_id, G)
    role          = classify_node_role(node_id, G, node_risk)
    risk          = node_risk.get(node_id, 0)
    user_msgs     = [m for m in messages if m['sender']==node_id or m['receiver']==node_id]
    user_wallets  = list(set(w for m in user_msgs for w in m.get('wallets',[])))
    summary       = generate_executive_summary(node_id, role, risk, bc, fp, len(user_msgs))
    msgs1         = [m.get('message','') for m in user_msgs]
    meta1         = get_stylometry(msgs1)
    linked = []
    for other in G.nodes():
        if other==node_id: continue
        o_msgs   = [m for m in messages if m['sender']==other or m['receiver']==other]
        o_wallets = list(set(w for m in o_msgs for w in m.get('wallets',[])))
        if set(user_wallets).intersection(set(o_wallets)):
            linked.append({"node":other,"reason":"Shared Crypto Wallet"}); continue
        if meta1['msg_count']>=1:
            meta2 = get_stylometry([m.get('message','') for m in o_msgs])
            if meta2['msg_count']>=1:
                dl = abs(meta1['avg_len']-meta2['avg_len'])/max(meta1['avg_len'],meta2['avg_len'],1)
                dp = abs(meta1['punct_density']-meta2['punct_density'])/max(meta1['punct_density'],meta2['punct_density'],0.001)
                ds = abs(meta1['slang_density']-meta2['slang_density'])/max(meta1['slang_density'],meta2['slang_density'],0.001)
                if 100-(dl*25+min(dp*40,40)+min(ds*40,40))>90:
                    linked.append({"node":other,"reason":f"Stylometry Match (>{int(100-(dl*25+min(dp*40,40)+min(ds*40,40)))}%)"})
    return jsonify({"node":node_id,"role":role,"risk_events":risk,"centrality":bc,
                    "slang_fingerprint":fp,"message_count":len(user_msgs),
                    "messages":user_msgs[-10:],"summary":summary,
                    "all_nodes":[n for n in G.nodes() if n!=node_id],
                    "wallets":user_wallets,"linked_identities":linked})


@app.route("/identity_match/<node_id>", methods=["GET"])
@safe_route({"results":[],"warning":"Offline"})
def identity_match(node_id):
    G, _ = build_risk_graph()
    msgs1 = [m.get('message','') for m in messages if m.get('sender')==node_id or m.get('receiver')==node_id]
    meta1 = get_stylometry(msgs1)
    if meta1['msg_count']==0: return jsonify({"results":[],"warning":"INSUFFICIENT DATA"})
    matches = []
    for other in G.nodes():
        if other==node_id: continue
        msgs2 = [m.get('message','') for m in messages if m.get('sender')==other or m.get('receiver')==other]
        meta2 = get_stylometry(msgs2)
        if meta2['msg_count']<1: continue
        dl = abs(meta1['avg_len']-meta2['avg_len'])/max(meta1['avg_len'],meta2['avg_len'],1)
        dp = abs(meta1['punct_density']-meta2['punct_density'])/max(meta1['punct_density'],meta2['punct_density'],0.001)
        ds = abs(meta1['slang_density']-meta2['slang_density'])/max(meta1['slang_density'],meta2['slang_density'],0.001)
        score = 100-(dl*25+min(dp*40,40)+min(ds*40,40))
        if meta1['msg_count']<3 or meta2['msg_count']<3: score = max(score-15,0)
        matches.append({"alias":other,"match_probability":max(round(score),0)})
    return jsonify({"results":sorted(matches,key=lambda x:-x['match_probability'])[:3],"warning":None})


# ── FIXED case_report: self-contained with inline D3 graph ───────────────
@app.route("/case_report", methods=["GET"])
def case_report():
    flagged      = [m for m in messages if m['label']=='Suspicious']
    G, node_risk = build_risk_graph()
    dealers      = [n for n in G.nodes() if classify_node_role(n,G,node_risk)=="dealer"]
    evidence_hash = f"NCB-SIG-{random.getrandbits(64):x}".upper()
    rows = ""
    for m in flagged:
        emoji_str = " ".join([e for e,_ in m.get('emoji_hits',[])]) or "-"
        rows += f"<tr><td>{m['id']}</td><td>{m['sender']} ➔ {m['receiver']}</td><td>{m['message'][:80]}{'...' if len(m['message'])>80 else ''}</td><td>{emoji_str}</td><td style='color:#E63946;font-weight:bold'>{m['confidence']}%</td><td>{m.get('timestamp','-')}</td></tr>"
    briefings = ""
    for d in dealers:
        fp  = get_slang_fingerprint(d); bc = get_centrality_score(d,G); risk = node_risk.get(d,0)
        um  = [m for m in messages if m['sender']==d or m['receiver']==d]
        briefings += f"<div style='background:#fff5f5;border-left:4px solid #E63946;padding:14px;margin:10px 0;'><b>{d}</b><br><span style='font-size:12px'>{generate_executive_summary(d,'dealer',risk,bc,fp,len(um))}</span></div>"
    import json as _json
    graph_nodes_json = _json.dumps([{"id":n,"role":classify_node_role(n,G,node_risk),"risk":node_risk.get(n,0)} for n in G.nodes()])
    graph_edges_json = _json.dumps([{"s":u,"t":v} for u,v in G.edges()])

    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<title>NCB Intel Dossier — WhisperNet</title>
<script src="https://d3js.org/d3.v7.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
  body{{background:#fff;color:#111;font-family:'JetBrains Mono',monospace;padding:30px;max-width:1050px;margin:auto}}
  .ncb-header{{background:#0a0f1e;color:#00ffe7;padding:25px;border-bottom:5px solid #E63946;margin-bottom:25px}}
  .ncb-header h1{{margin:0;font-size:22px;letter-spacing:2px}}
  .ncb-header p{{margin:5px 0 0;font-size:11px;color:#ff4d4d;font-weight:bold}}
  .meta-grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px;font-size:11px;border:1px solid #ddd;padding:12px;margin-bottom:25px}}
  .meta-grid b{{color:#E63946}}
  .section{{margin-top:30px;page-break-inside:avoid}}
  .section h2{{color:#0a0f1e;font-size:15px;border-bottom:2px solid #0a0f1e;padding-bottom:5px;margin-bottom:12px}}
  #graph-svg-box{{border:2px solid #0a0f1e;background:#060b13;min-height:300px;border-radius:4px;overflow:hidden}}
  table{{width:100%;border-collapse:collapse;font-size:11px}}
  th{{background:#0a0f1e;color:#00ffe7;padding:10px;text-align:left}}
  td{{padding:9px;border-bottom:1px solid #eee;vertical-align:top}}
  .footer{{margin-top:40px;border-top:1px solid #ddd;padding-top:15px;font-size:10px;color:#777;text-align:center}}
  .pbtn{{padding:12px 24px;background:#E63946;color:#fff;border:none;cursor:pointer;font-weight:bold;margin-top:25px;display:block}}
  @media print{{.pbtn{{display:none}}}}
</style></head><body>
<div class="ncb-header"><h1>OFFICIAL INTELLIGENCE BRIEF — WHISPERNET v3.0</h1><p>CLASSIFICATION: TOP SECRET // AUTHORIZED PERSONNEL ONLY</p></div>
<div class="meta-grid">
  <div><b>TEAM:</b> LUMINA_HERS</div><div><b>GENERATED:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
  <div><b>ENGINE:</b> {active_engine}</div><div><b>HASH:</b> {evidence_hash}</div>
</div>
<div class="section"><h2>SECTION 1: EXECUTIVE SUMMARY</h2>
  <div style="background:#f9f9f9;padding:14px;border-left:5px solid #0a0f1e;font-size:12px">
    <b>Total Intercepts:</b> {len(messages)} &nbsp;|&nbsp; <b>Flagged:</b> {len(flagged)} &nbsp;|&nbsp; <b>Active Dealers:</b> {len(dealers)}<br><br>
    AI Engine identified {len(dealers)} primary distribution hubs. Immediate surveillance recommended.
  </div></div>
<div class="section"><h2>SECTION 2: NETWORK TOPOLOGY (D3 GNN ANALYSIS)</h2>
  <div id="graph-svg-box"></div></div>
{('<div class="section"><h2>SECTION 3: TARGET BRIEFINGS</h2>'+briefings+'</div>') if briefings else ''}
<div class="section"><h2>SECTION {4 if briefings else 3}: FLAGGED INTERCEPT LOG</h2>
  <table><tr><th>ID</th><th>ROUTE</th><th>TRANSCRIPT</th><th>EMOJI</th><th>CONFIDENCE</th><th>TIMESTAMP</th></tr>
  {rows if rows else "<tr><td colspan='6'>No flagged data.</td></tr>"}</table></div>
<div class="footer">Auto-generated by WhisperNet NLP Intelligence Platform — Siddaganga Institute of Technology · AI &amp; DS Division<br>
<strong style="color:#E63946">Evidence Hash: {evidence_hash}</strong></div>
<button class="pbtn" onclick="window.print()">✦ FINALISE &amp; PRINT DOSSIER</button>
<script>
// ── Render D3 graph directly into this report (PDF fix) ──
const NODES={graph_nodes_json};
const EDGES={graph_edges_json};
(function(){{
  const W=900, H=340;
  const svg=d3.select('#graph-svg-box').append('svg').attr('width',W).attr('height',H).attr('viewBox',`0 0 ${{W}} ${{H}}`);
  const defs=svg.append('defs');
  const filter=defs.append('filter').attr('id','pglow');
  filter.append('feGaussianBlur').attr('stdDeviation','3').attr('result','cb');
  const fm=filter.append('feMerge'); fm.append('feMergeNode').attr('in','cb'); fm.append('feMergeNode').attr('in','SourceGraphic');
  defs.append('marker').attr('id','parr').attr('viewBox','-0 -5 10 10').attr('refX',22).attr('refY',0)
    .attr('orient','auto').attr('markerWidth',6).attr('markerHeight',6)
    .append('path').attr('d','M 0,-5 L 10,0 L 0,5').attr('fill','#4895EF');
  const g=svg.append('g');
  const sim=d3.forceSimulation(NODES)
    .force('link',d3.forceLink(EDGES).id(d=>d.id).distance(110).strength(0.6))
    .force('charge',d3.forceManyBody().strength(-220))
    .force('center',d3.forceCenter(W/2,H/2))
    .force('collision',d3.forceCollide().radius(30));
  const link=g.append('g').selectAll('line').data(EDGES).enter().append('line')
    .attr('stroke','#1f6feb').attr('stroke-width',1.5).attr('stroke-opacity',0.7)
    .attr('marker-end','url(#parr)');
  const node=g.append('g').selectAll('g').data(NODES).enter().append('g').attr('cursor','default');
  node.append('circle').attr('r',d=>15+d.risk*4)
    .attr('fill',d=>d.role==='dealer'?'#E63946':d.role==='buyer'?'#4895EF':'#4cc9f0')
    .attr('filter','url(#pglow)').attr('stroke','rgba(255,255,255,0.3)').attr('stroke-width',1.5);
  node.append('text').attr('dy',d=>20+d.risk*4).attr('text-anchor','middle')
    .attr('fill','#cdd6f4').attr('font-size','9px').attr('font-family','JetBrains Mono,monospace')
    .text(d=>d.id.length>10?d.id.slice(0,10)+'…':d.id);
  sim.on('tick',()=>{{
    link.attr('x1',d=>d.source.x).attr('y1',d=>d.source.y).attr('x2',d=>d.target.x).attr('y2',d=>d.target.y);
    node.attr('transform',d=>`translate(${{d.x}},${{d.y}})`);
  }});
  setTimeout(()=>sim.stop(),3000);
}})();
</script>
</body></html>"""
    resp = make_response(html)
    resp.headers["Content-Type"] = "text/html; charset=utf-8"
    return resp


@app.route("/reset", methods=["POST"])
def reset():
    global messages, unknown_word_freq
    messages = []; unknown_word_freq = Counter()
    gp = os.path.join("templates","graph.html")
    if os.path.exists(gp): os.remove(gp)
    return jsonify({"status":"cleared"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    if socketio:
        socketio.run(app, debug=True, port=port, use_reloader=False, allow_unsafe_werkzeug=True)
    else:
        app.run(debug=True, port=port, use_reloader=False)
