import hmac
import io
import json
import logging
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request, send_file, session
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from PIL import Image, UnidentifiedImageError
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, desc
from sqlalchemy.orm import declarative_base, sessionmaker

# -------------------- Configuration --------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MASKY_DATA_DIR", str(BASE_DIR / "data"))).resolve()
CAPTURE_DIR = DATA_DIR / "captures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = Path(os.environ.get("MASKY_MODEL_PATH", str(BASE_DIR / "saved_model" / "mask_detector.keras")))
IMAGE_SIZE = (128, 128)
THRESHOLD = 0.5
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ADMIN_PASSWORD = os.environ.get("MASKY_ADMIN_PASSWORD", "")
SECRET_KEY = os.environ.get("SECRET_KEY")
if not SECRET_KEY:
    # Local development fallback only. Set a stable SECRET_KEY in Render.
    SECRET_KEY = secrets.token_hex(32)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("masky-detecto")

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.secret_key = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("COOKIE_SECURE", "false").lower() == "true"
limiter = Limiter(get_remote_address, app=app, default_limits=[])

# SQLite fallback makes the project easy to test locally. On Render, set DATABASE_URL.
database_url = os.environ.get("DATABASE_URL", "sqlite:///" + str(DATA_DIR / "masky_history.db"))
if database_url.startswith("postgres://"):
    database_url = "postgresql+psycopg://" + database_url[len("postgres://"):]
elif database_url.startswith("postgresql://"):
    database_url = "postgresql+psycopg://" + database_url[len("postgresql://"):]

engine_options = {"pool_pre_ping": True}
if database_url.startswith("sqlite:"):
    engine_options["connect_args"] = {"check_same_thread": False}
engine = create_engine(database_url, **engine_options)
DBSession = sessionmaker(bind=engine, expire_on_commit=False)
Base = declarative_base()


class Screening(Base):
    __tablename__ = "screenings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    source = Column(String(30), nullable=False, default="upload")
    faces_detected = Column(Integer, nullable=False, default=0)
    with_mask = Column(Integer, nullable=False, default=0)
    without_mask = Column(Integer, nullable=False, default=0)
    predictions_json = Column(Text, nullable=False, default="[]")
    image_filename = Column(String(255), nullable=True)


Base.metadata.create_all(engine)

# -------------------- AI Model --------------------
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}. Expected saved_model/mask_detector.keras."
    )

from tensorflow.keras.models import load_model  # Import after config is established

model = load_model(str(MODEL_PATH), compile=False)
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if face_detector.empty():
    raise RuntimeError("Could not load OpenCV Haar Cascade face detector.")
logger.info("Masky Detecto model loaded.")

# -------------------- HTML --------------------
HTML = r'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Masky Detecto | AI Face Mask Detection</title><meta name="theme-color" content="#0b1729">
<style>
:root{--navy:#0b1729;--navy2:#17354d;--teal:#18c7bd;--teald:#087f86;--bg:#f2f6fa;--text:#172b40;--muted:#77869a;--border:#e0e8ef;--green:#16865b;--orange:#b96216;--red:#b83232}*{box-sizing:border-box}body{margin:0;font-family:Inter,"Segoe UI",Arial,sans-serif;background:var(--bg);color:var(--text)}button,input{font:inherit}button{cursor:pointer}.sidebar{position:fixed;inset:0 auto 0 0;width:258px;background:var(--navy);color:#e8f1f8;padding:20px 14px;display:flex;flex-direction:column;overflow:auto;z-index:5}.brand{display:flex;align-items:center;gap:12px;padding:0 7px 22px;border-bottom:1px solid #294056}.brand img{width:57px;height:57px;object-fit:contain}.fallback{display:none;width:52px;height:52px;border-radius:14px;background:linear-gradient(145deg,#075d70,#18c7bd);color:#fff;place-items:center;font-weight:900;font-size:25px}.brand h1{font-size:19px;margin:0;color:#fff}.brand p{font-size:11px;color:#a9bfd1;margin:5px 0 0;line-height:1.4}.nav-heading{margin:25px 10px 10px;font-size:10px;font-weight:800;letter-spacing:1.5px;color:#8da9bf}.nav-button{width:100%;display:flex;align-items:center;gap:11px;text-align:left;border:0;border-left:3px solid transparent;border-radius:9px;padding:13px 11px;margin-bottom:5px;background:transparent;color:#d7e5f0}.nav-button:hover{background:#193750}.nav-button.active{background:#20465d;border-left-color:var(--teal);color:#fff}.ico{width:22px;text-align:center}.note{margin-top:auto;background:#16344d;border:1px solid #23455e;border-radius:12px;padding:14px;color:#c5d8e7;font-size:11px;line-height:1.7}.note strong{display:block;color:#fff}.main{margin-left:258px;min-height:100vh}.topbar{min-height:78px;background:#fff;border-bottom:1px solid var(--border);padding:14px 30px;display:flex;align-items:center;justify-content:space-between;gap:15px}.topbar h2{font-size:16px;margin:0 0 5px}.topbar p{font-size:12px;color:var(--muted);margin:0}.pill{background:#e9f8f0;color:#16865b;border-radius:30px;padding:9px 12px;font-size:11px;white-space:nowrap}.content{max-width:1550px;margin:auto;padding:29px 30px 40px}.page{display:none}.page.active{display:block}.heading{display:flex;justify-content:space-between;align-items:flex-start;gap:18px;margin-bottom:23px}.heading h1{font-size:clamp(25px,3vw,34px);letter-spacing:-.8px;margin:0 0 9px}.heading p{color:var(--muted);line-height:1.6;margin:0}.tag{font-size:10px;font-weight:800;color:#087f86;background:#e4f6f6;border-radius:8px;padding:10px;white-space:nowrap}.stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:22px}.card{background:#fff;border:1px solid var(--border);border-radius:15px;box-shadow:0 7px 22px #152a4108;min-width:0}.stat{padding:22px}.label{font-size:12px;color:var(--muted)}.value{font-size:27px;font-weight:750;margin:15px 0 7px}.sub{font-size:11px;color:var(--muted);line-height:1.5}.grid{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(280px,.9fr);gap:20px;align-items:start}.ch{padding:21px 23px;border-bottom:1px solid var(--border)}.ch h3{font-size:17px;margin:0 0 7px}.ch p{font-size:12px;color:var(--muted);margin:0;line-height:1.5}.cb{padding:22px}.tabs{display:flex;gap:9px;flex-wrap:wrap;margin-bottom:17px}.tab,.btn{border:1px solid var(--border);border-radius:9px;padding:11px 14px;font-size:12px;font-weight:700;background:#fff;color:#4f6275}.tab.active{background:#e8f7f6;color:#087f86;border-color:#a7dedb}.btn.primary{background:var(--teald);border-color:var(--teald);color:white}.btn.secondary{background:#edf2f7}.btn:disabled{opacity:.5;cursor:not-allowed}.zone{border:1px dashed #c8d6e2;border-radius:13px;background:#f7fafc;min-height:190px;padding:22px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;gap:10px}.zone h4{margin:0}.zone p{margin:0;font-size:12px;line-height:1.6;color:var(--muted)}input[type=file]{max-width:100%;font-size:11px;margin-top:4px}.preview,video{display:none;width:100%;max-height:330px;object-fit:contain;background:#101820;border-radius:10px;margin-top:14px}.actions{display:flex;flex-wrap:wrap;gap:9px;margin-top:15px}.checkline{display:flex;gap:9px;align-items:flex-start;margin-top:15px;font-size:12px;line-height:1.5;color:#536579}.status{display:none;margin-top:13px;padding:11px 13px;border-radius:9px;font-size:12px;line-height:1.5}.status.info{display:block;background:#eaf5fb;color:#285b79}.status.ok{display:block;background:#e9f8f0;color:#176d4c}.status.err{display:block;background:#fff0f0;color:#a52f2f}.placeholder{padding:23px;border-radius:12px;border:1px solid var(--border);background:#f6f9fb;text-align:center;color:var(--muted);font-size:12px;line-height:1.7}.result{padding:17px;border:1px solid var(--border);background:#f6f9fb;border-radius:12px;margin-bottom:11px}.result h4{margin:0 0 8px;font-size:17px}.result.mask h4{color:var(--green)}.result.nomask h4{color:var(--orange)}.result p{font-size:11px;color:var(--muted);line-height:1.5}.track{height:7px;background:#dce6ec;border-radius:20px;overflow:hidden}.bar{height:100%;background:linear-gradient(90deg,#17b6aa,#087f86)}.section-card{padding:24px;margin-bottom:17px}.section-card h3{margin-top:0}.section-card p,.section-card li{font-size:13px;color:#65778a;line-height:1.8}.infogrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px}.infobox{background:#f6f9fb;border:1px solid var(--border);border-radius:10px;padding:17px}.infobox small{display:block;color:var(--muted);margin-bottom:8px}.infobox strong{font-size:14px;overflow-wrap:anywhere}.history-tools{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:15px}.tablewrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;padding:13px 11px;border-bottom:1px solid var(--border);white-space:nowrap}th{color:#5c6e81;background:#f7fafc}.smallbtn{border:0;border-radius:7px;background:#e8f7f6;color:#087f86;padding:7px 9px;font-size:11px;font-weight:700}.foot{margin-top:20px;color:#8593a3;font-size:10px;line-height:1.7}.mobile-menu{display:none}
@media(max-width:1080px){.grid{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:740px){.sidebar{transform:translateX(-100%);transition:transform .2s;box-shadow:15px 0 35px #0002}.sidebar.open{transform:translateX(0)}.main{margin-left:0}.topbar{padding:13px 15px}.content{padding:22px 14px}.mobile-menu{display:inline-block;margin-right:9px;border:1px solid var(--border);border-radius:7px;background:#fff;padding:8px}.top-left{display:flex;align-items:center}.topbar h2{font-size:14px}.topbar p{font-size:10px}.pill{font-size:9px;padding:8px}.heading{flex-direction:column}.stats{grid-template-columns:1fr}.infogrid{grid-template-columns:1fr}.ch,.cb{padding:17px}}
</style></head><body>
<aside class="sidebar" id="sidebar"><div class="brand"><img id="brandLogo" src="/static/masky-logo.png" alt="Masky Detecto logo"><div class="fallback" id="fallback">M</div><div><h1>Masky Detecto</h1><p>AI Face Mask Detection</p></div></div>
<div class="nav-heading">WORKSPACE</div>
<button class="nav-button active" data-page="dashboard"><span class="ico">▦</span>Detection Dashboard</button>
<button class="nav-button" data-page="screening"><span class="ico">◎</span>Face Mask Screening</button>
<button class="nav-button" data-page="overview"><span class="ico">▤</span>System Overview</button>
<div class="nav-heading">SYSTEM</div><button class="nav-button" data-page="model-info"><span class="ico">⚙</span>Model Information</button>
<button class="nav-button" data-page="history"><span class="ico">◷</span>Screening History</button>
<div class="note"><strong>Safety screening</strong>AI-assisted demonstration. Verify results independently. Image saving is optional and off by default.</div></aside>
<main class="main"><header class="topbar"><div class="top-left"><button class="mobile-menu" id="mobileMenu">☰</button><div><h2 id="topTitle">Clinical Safety Workspace</h2><p id="topSubtitle">Face mask screening and monitoring</p></div></div><span class="pill" id="apiStatus">Checking API…</span></header>
<div class="content">
<section class="page active" id="page-dashboard"><div class="heading"><div><h1>Detection Dashboard</h1><p>Screen face images and review AI predictions.</p></div><span class="tag">AI SCREENING · DEMO</span></div>
<div class="stats"><div class="card stat"><div class="label">Detection Engine</div><div class="value" style="color:#16865b">Online</div><div class="sub">MobileNetV2 model loaded</div></div><div class="card stat"><div class="label">Faces in Latest Frame</div><div class="value" id="faceCount">—</div><div class="sub">Updated after analysis</div></div><div class="card stat"><div class="label">Latest Screening</div><div class="value" id="latest" style="font-size:19px">No analysis yet</div><div class="sub" id="latestTime">Ready when you are</div></div></div>
<div class="grid"><div class="card" id="screenWorkspace"><div class="ch"><h3>Screening Workspace</h3><p>Upload an image or continuously analyze your browser camera.</p></div><div class="cb"><div class="tabs"><button class="tab active" data-tab="upload">Image Upload</button><button class="tab" data-tab="camera">Continuous Camera</button></div>
<div id="uploadPanel"><div class="zone"><div style="font-size:30px;color:#087f86">▧</div><h4>Select a face image</h4><p>JPG, JPEG or PNG, maximum 10 MB.</p><input type="file" id="imageInput" accept="image/jpeg,image/png,.jpg,.jpeg,.png"></div><img class="preview" id="preview" alt="Image preview"><div class="actions"><button class="btn primary" id="analyzeBtn" disabled>Analyze Image</button><button class="btn secondary" id="clearBtn">Clear</button></div></div>
<div id="cameraPanel" style="display:none"><div class="zone"><div style="font-size:30px;color:#087f86">◎</div><h4>Continuous browser camera</h4><p>Camera permission is required. Frames are analyzed every 2.5 seconds while running. A history entry is saved approximately every 10 seconds.</p></div><video id="video" autoplay playsinline muted></video><canvas id="canvas" style="display:none"></canvas><div class="actions"><button class="btn primary" id="startBtn">Start Continuous Detection</button><button class="btn secondary" id="stopBtn" disabled>Stop Detection</button></div><div class="sub" id="cameraState" style="margin-top:10px">Camera stopped.</div></div>
<label class="checkline"><input type="checkbox" id="saveImages"><span><strong>Save analyzed images</strong><br>Optional. When enabled, the image associated with a saved history entry is retained on the configured persistent disk.</span></label>
<div class="status" id="status" role="status"></div></div></div>
<div class="card"><div class="ch"><h3>Screening Results</h3><p>Prediction from your trained model.</p></div><div class="cb" id="results"><div class="placeholder">No results yet.<br>Upload an image or start the camera.</div></div></div></div><p class="foot">Prototype only, not a certified medical device. Avoid uploading identifiable images without appropriate authorization. Do not use model predictions as the sole basis for consequential decisions.</p></section>
<section class="page" id="page-screening"><div class="heading"><div><h1>Face Mask Screening</h1><p>Upload a photo or continuously analyze a browser camera.</p></div></div><div class="card section-card"><h3>Run a screening</h3><p>The screening tools are available on the dashboard.</p><button class="btn primary" id="goWorkspace">Open Screening Workspace</button></div><div class="card section-card"><h3>Continuous detection behavior</h3><ul><li>Frames are captured in your browser and sent to the server for inference.</li><li>The camera stops when you click Stop Detection or leave the page.</li><li>To limit database growth, continuous mode records a history item about every 10 seconds.</li><li>Image saving is optional and off by default.</li></ul></div></section>
<section class="page" id="page-overview"><div class="heading"><div><h1>System Overview</h1><p>How Masky Detecto processes frames.</p></div></div><div class="card section-card"><div class="infogrid"><div class="infobox"><small>01 · Input</small><strong>Upload or browser camera</strong><p>Image input is submitted to the Flask API.</p></div><div class="infobox"><small>02 · Face detection</small><strong>OpenCV Haar Cascade</strong><p>Finds candidate face regions.</p></div><div class="infobox"><small>03 · Preprocessing</small><strong>RGB · 128 × 128</strong><p>Face regions are resized and normalized.</p></div><div class="infobox"><small>04 · Classification</small><strong>TensorFlow / Keras</strong><p>The trained classifier predicts mask status.</p></div></div></div><div class="card section-card"><h3>Limitations</h3><p>Detection can fail due to lighting, pose, occlusion, camera quality, or model limitations. Confidence is not a guarantee of correctness. This prototype has not been certified for clinical use.</p></div></section>
<section class="page" id="page-model-info"><div class="heading"><div><h1>Model Information</h1><p>Current classifier configuration.</p></div></div><div class="card section-card"><div class="infogrid"><div class="infobox"><small>Architecture</small><strong>MobileNetV2-based classifier</strong></div><div class="infobox"><small>Framework</small><strong>TensorFlow / Keras</strong></div><div class="infobox"><small>Input size</small><strong>128 × 128 pixels</strong></div><div class="infobox"><small>Channels</small><strong>RGB, 3 channels</strong></div><div class="infobox"><small>Preprocessing</small><strong>Pixel values divided by 255</strong></div><div class="infobox"><small>Model file</small><strong>saved_model/mask_detector.keras</strong></div></div></div><div class="card section-card"><h3>Prediction threshold</h3><p>This app assumes sigmoid output ≥ 0.5 means With Mask and below 0.5 means Without Mask. Confirm that this matches the label mapping used during model training.</p></div></section>
<section class="page" id="page-history"><div class="heading"><div><h1>Screening History</h1><p>Persistent records saved by Masky Detecto.</p></div><span class="tag">ADMIN ACCESS</span></div><div class="card section-card"><div class="history-tools"><button class="btn primary" id="loadHistory">Load History</button><button class="btn secondary" id="forgetAdmin">Forget Admin Key</button></div><div class="status" id="historyStatus"></div><div class="tablewrap"><table><thead><tr><th>ID</th><th>Time (UTC)</th><th>Source</th><th>Faces</th><th>With mask</th><th>Without mask</th><th>Image</th></tr></thead><tbody id="historyRows"><tr><td colspan="7">Select Load History to view saved records.</td></tr></tbody></table></div></div></section>
</div></main>
<script>
const pageTitles={dashboard:['Clinical Safety Workspace','Face mask screening and monitoring'],screening:['Face Mask Screening','Upload and analyze face images'],overview:['System Overview','Detection pipeline and limitations'],'model-info':['Model Information','AI model configuration and predictions'],history:['Screening History','Persistent screening records']};
const pages=[...document.querySelectorAll('.page')],nav=[...document.querySelectorAll('.nav-button')];
function go(page){if(!pageTitles[page])return;pages.forEach(p=>p.classList.toggle('active',p.id==='page-'+page));nav.forEach(b=>b.classList.toggle('active',b.dataset.page===page));document.getElementById('topTitle').textContent=pageTitles[page][0];document.getElementById('topSubtitle').textContent=pageTitles[page][1];document.getElementById('sidebar').classList.remove('open');window.scrollTo({top:0,behavior:'smooth'});if(page==='history')loadHistory();}
nav.forEach(b=>b.addEventListener('click',()=>go(b.dataset.page)));document.getElementById('mobileMenu').onclick=()=>document.getElementById('sidebar').classList.toggle('open');document.getElementById('goWorkspace').onclick=()=>{go('dashboard');document.getElementById('screenWorkspace').scrollIntoView({behavior:'smooth'});};
document.getElementById('brandLogo').onerror=()=>{document.getElementById('brandLogo').style.display='none';document.getElementById('fallback').style.display='grid';};
const statusEl=document.getElementById('status');function status(msg,type='info'){statusEl.className='status '+type;statusEl.textContent=msg;}function clearStatus(){statusEl.className='status';statusEl.textContent='';}
const tabs=[...document.querySelectorAll('.tab')];tabs.forEach(t=>t.onclick=()=>{tabs.forEach(x=>x.classList.toggle('active',x===t));const cam=t.dataset.tab==='camera';document.getElementById('uploadPanel').style.display=cam?'none':'block';document.getElementById('cameraPanel').style.display=cam?'block':'none';clearStatus();if(!cam)stopCamera();});
const input=document.getElementById('imageInput'),preview=document.getElementById('preview'),analyzeBtn=document.getElementById('analyzeBtn');let selectedFile=null,previewUrl=null;
input.onchange=()=>{clearStatus();selectedFile=input.files?.[0]||null;if(!selectedFile){analyzeBtn.disabled=true;return;}if(!['image/jpeg','image/png'].includes(selectedFile.type)||selectedFile.size>10*1024*1024){selectedFile=null;input.value='';analyzeBtn.disabled=true;status('Choose a JPG or PNG image smaller than 10 MB.','err');return;}if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=URL.createObjectURL(selectedFile);preview.src=previewUrl;preview.style.display='block';analyzeBtn.disabled=false;};
document.getElementById('clearBtn').onclick=()=>{input.value='';selectedFile=null;analyzeBtn.disabled=true;preview.style.display='none';preview.removeAttribute('src');if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=null;clearStatus();};
const results=document.getElementById('results');function renderResults(data){document.getElementById('faceCount').textContent=data.faces_detected;document.getElementById('latest').textContent=data.faces_detected===1?'1 face':`${data.faces_detected} faces`;document.getElementById('latestTime').textContent='Last analyzed: '+new Date().toLocaleTimeString();results.replaceChildren();if(!data.predictions?.length){const d=document.createElement('div');d.className='placeholder';d.textContent='No faces detected. Try a clearer, front-facing image with better lighting.';results.appendChild(d);return;}data.predictions.forEach((p,i)=>{const d=document.createElement('div');d.className='result '+(p.label==='With Mask'?'mask':'nomask');const h=document.createElement('h4');h.textContent=p.label;const detail=document.createElement('p');detail.textContent=`Face ${i+1} · Confidence ${p.confidence.toFixed(2)}%`;const track=document.createElement('div');track.className='track';const bar=document.createElement('div');bar.className='bar';bar.style.width=Math.min(100,Math.max(0,p.confidence))+'%';track.appendChild(bar);const region=document.createElement('p');region.textContent=`Face region: ${p.box.width} × ${p.box.height} pixels`;d.append(h,detail,track,region);results.appendChild(d);});}
let busy=false;async function sendFrame(blob,source,saveHistory=true){if(busy)return;busy=true;const fd=new FormData();fd.append('image',blob,'frame.jpg');fd.append('source',source);fd.append('save_history',saveHistory?'true':'false');fd.append('save_image',document.getElementById('saveImages').checked&&saveHistory?'true':'false');try{const r=await fetch('/predict',{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw new Error(d.error||'Analysis failed');renderResults(d);if(source==='upload')status(`Analysis complete. ${d.faces_detected} face(s) detected. History ${d.record_id?'saved':'not requested'}.`,'ok');else if(d.record_id)document.getElementById('cameraState').textContent=`Continuous detection running · Last saved history record #${d.record_id}`;}catch(e){status(e.message||'Unable to reach the server.','err');}finally{busy=false;}}
analyzeBtn.onclick=()=>{if(selectedFile)sendFrame(selectedFile,'upload',true);};
// Continuous webcam: analyze every 2.5 seconds; save one history record about every 10 seconds.
const video=document.getElementById('video'),canvas=document.getElementById('canvas'),startBtn=document.getElementById('startBtn'),stopBtn=document.getElementById('stopBtn');let stream=null,timer=null,frameCount=0,cameraBusy=false;
startBtn.onclick=startCamera;stopBtn.onclick=stopCamera;
async function startCamera(){clearStatus();if(!navigator.mediaDevices?.getUserMedia){status('Webcam access requires a supported browser on localhost or HTTPS.','err');return;}try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'},audio:false});video.srcObject=stream;video.style.display='block';await video.play();startBtn.disabled=true;stopBtn.disabled=false;document.getElementById('cameraState').textContent='Camera active. Analyzing frames every 2.5 seconds.';frameCount=0;timer=setInterval(captureAndAnalyze,2500);captureAndAnalyze();}catch(e){stopCamera();status('Could not start camera. Allow camera permission and close other apps using it.','err');}}
async function captureAndAnalyze(){if(!stream||cameraBusy||video.readyState<2||!video.videoWidth)return;cameraBusy=true;try{canvas.width=video.videoWidth;canvas.height=video.videoHeight;canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',0.86));if(!blob)return;frameCount++;const persist=frameCount===1||frameCount%4===0;await sendFrame(blob,'camera',persist);}finally{cameraBusy=false;}}
function stopCamera(){if(timer){clearInterval(timer);timer=null;}if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}video.pause();video.srcObject=null;video.style.display='none';startBtn.disabled=false;stopBtn.disabled=true;document.getElementById('cameraState').textContent='Camera stopped.';}
window.addEventListener('pagehide',stopCamera);
// Admin-only history API. Password is kept only in this browser tab's session storage.
function getAdminKey(){return sessionStorage.getItem('maskyAdminKey')||'';}async function loadHistory(){const hs=document.getElementById('historyStatus'),tbody=document.getElementById('historyRows');hs.className='status';let key=getAdminKey();if(!key){key=prompt('Enter the Masky Detecto administrator password to view screening history:');if(!key)return;sessionStorage.setItem('maskyAdminKey',key);}hs.className='status info';hs.textContent='Loading history…';try{const r=await fetch('/api/history?limit=100',{headers:{'X-Admin-Key':key}});const d=await r.json();if(!r.ok){if(r.status===401)sessionStorage.removeItem('maskyAdminKey');throw new Error(d.error||'Could not load history');}tbody.replaceChildren();if(!d.records.length){tbody.innerHTML='<tr><td colspan="7">No saved screenings yet.</td></tr>';}d.records.forEach(rec=>{const tr=document.createElement('tr');const vals=[rec.id,rec.created_at,rec.source,rec.faces_detected,rec.with_mask,rec.without_mask];vals.forEach(v=>{const td=document.createElement('td');td.textContent=v??'';tr.appendChild(td);});const td=document.createElement('td');if(rec.has_image){const b=document.createElement('button');b.className='smallbtn';b.textContent='View image';b.onclick=()=>viewSavedImage(rec.id,key);td.appendChild(b);}else td.textContent='Not saved';tr.appendChild(td);tbody.appendChild(tr);});hs.className='status ok';hs.textContent=`Loaded ${d.records.length} record(s).`;}catch(e){hs.className='status err';hs.textContent=e.message;}}
async function viewSavedImage(id,key){try{const r=await fetch(`/api/history/${id}/image`,{headers:{'X-Admin-Key':key}});if(!r.ok){const d=await r.json();throw new Error(d.error||'Unable to load image');}const blob=await r.blob();const url=URL.createObjectURL(blob);const win=window.open();if(!win){URL.revokeObjectURL(url);alert('Allow pop-ups to view the saved image.');return;}win.document.write(`<title>Masky Detecto saved image</title><img src="${url}" style="max-width:100%;height:auto">`);}catch(e){alert(e.message);}}
document.getElementById('loadHistory').onclick=loadHistory;document.getElementById('forgetAdmin').onclick=()=>{sessionStorage.removeItem('maskyAdminKey');document.getElementById('historyStatus').className='status ok';document.getElementById('historyStatus').textContent='Admin key cleared from this browser tab.';};
fetch('/health').then(r=>r.json()).then(d=>{document.getElementById('apiStatus').textContent=d.model_loaded?'API Connected':'Model Unavailable';}).catch(()=>document.getElementById('apiStatus').textContent='API Offline');
</script></body></html>'''

# -------------------- Helpers --------------------
def decode_image(raw: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(raw)) as image:
            return np.asarray(image.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError):
        raise ValueError("The uploaded file is not a valid image.")


def predict_faces(image_rgb: np.ndarray) -> list[dict]:
    height, width = image_rgb.shape[:2]
    if not height or not width:
        raise ValueError("The image is empty.")
    gray = cv2.cvtColor(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    output = []
    for (x, y, w, h) in faces:
        mx, my = int(w * 0.08), int(h * 0.08)
        x1, y1 = max(0, int(x - mx)), max(0, int(y - my))
        x2, y2 = min(width, int(x + w + mx)), min(height, int(y + h + my))
        face = image_rgb[y1:y2, x1:x2]
        if face.size == 0:
            continue
        face = cv2.resize(face, IMAGE_SIZE).astype(np.float32) / 255.0
        raw_prediction = model.predict(np.expand_dims(face, axis=0), verbose=0)
        probability = float(np.asarray(raw_prediction).reshape(-1)[0])
        if probability >= THRESHOLD:
            label, confidence = "With Mask", probability * 100
        else:
            label, confidence = "Without Mask", (1 - probability) * 100
        output.append({"label": label, "confidence": round(confidence, 2),
                       "box": {"x": x1, "y": y1, "width": x2-x1, "height": y2-y1}})
    return output


def admin_authorized() -> bool:
    if not ADMIN_PASSWORD:
        return False
    supplied = request.headers.get("X-Admin-Key", "")
    return bool(supplied) and hmac.compare_digest(supplied, ADMIN_PASSWORD)


def screening_to_dict(record: Screening) -> dict:
    predictions = json.loads(record.predictions_json or "[]")
    created_at = record.created_at
    if created_at and created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return {"id": record.id,
            "created_at": created_at.isoformat() if created_at else "",
            "source": record.source,
            "faces_detected": record.faces_detected,
            "with_mask": record.with_mask,
            "without_mask": record.without_mask,
            "predictions": predictions,
            "has_image": bool(record.image_filename)}

# -------------------- Routes --------------------
@app.get("/")
def home():
    return render_template_string(HTML)


@app.get("/health")
def health():
    db_ok = False
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("SELECT 1")
        db_ok = True
    except Exception:
        logger.exception("Database health check failed")
    return jsonify({"application": "Masky Detecto", "status": "online" if db_ok else "degraded",
                    "model_loaded": model is not None, "database_connected": db_ok,
                    "image_storage_configured": CAPTURE_DIR.exists()}), (200 if db_ok else 503)


@app.post("/predict")
@limiter.limit("60 per minute")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded. Select an image and try again."}), 400
    uploaded = request.files["image"]
    if not uploaded.filename:
        return jsonify({"error": "Please select an image file."}), 400
    if Path(uploaded.filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        return jsonify({"error": "Only JPG, JPEG, and PNG images are supported."}), 400
    raw = uploaded.read(MAX_IMAGE_BYTES + 1)
    if not raw:
        return jsonify({"error": "The uploaded image is empty."}), 400
    if len(raw) > MAX_IMAGE_BYTES:
        return jsonify({"error": "Image is too large. Maximum size is 10 MB."}), 413

    try:
        image_rgb = decode_image(raw)
        predictions = predict_faces(image_rgb)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Check application logs."}), 500

    save_history = request.form.get("save_history", "true").lower() in {"true", "1", "yes"}
    save_image = request.form.get("save_image", "false").lower() in {"true", "1", "yes"}
    source = request.form.get("source", "upload")[:30]
    record_id = None

    if save_history:
        db = DBSession()
        try:
            with_mask = sum(1 for p in predictions if p["label"] == "With Mask")
            without_mask = sum(1 for p in predictions if p["label"] == "Without Mask")
            record = Screening(source=source, faces_detected=len(predictions), with_mask=with_mask,
                               without_mask=without_mask, predictions_json=json.dumps(predictions))
            db.add(record)
            db.commit()
            record_id = record.id
            if save_image:
                # Save normalized JPEG bytes under the configured persistent data directory.
                image_path = CAPTURE_DIR / f"screening_{record_id}.jpg"
                Image.fromarray(image_rgb).save(image_path, format="JPEG", quality=88, optimize=True)
                record.image_filename = image_path.name
                db.commit()
        except Exception:
            db.rollback()
            logger.exception("Could not persist screening history")
            return jsonify({"error": "Prediction succeeded but history could not be saved. Check database/storage configuration."}), 500
        finally:
            db.close()

    return jsonify({"application": "Masky Detecto", "faces_detected": len(predictions),
                    "predictions": predictions, "record_id": record_id,
                    "history_saved": record_id is not None,
                    "image_saved": bool(record_id is not None and save_image),
                    "timestamp": datetime.now(timezone.utc).isoformat()})


@app.get("/api/history")
@limiter.limit("20 per minute")
def history():
    if not ADMIN_PASSWORD:
        return jsonify({"error": "History is disabled until MASKY_ADMIN_PASSWORD is configured."}), 503
    if not admin_authorized():
        return jsonify({"error": "Administrator password is missing or incorrect."}), 401
    try:
        limit = max(1, min(int(request.args.get("limit", "100")), 200))
    except ValueError:
        limit = 100
    db = DBSession()
    try:
        records = db.query(Screening).order_by(desc(Screening.created_at)).limit(limit).all()
        return jsonify({"records": [screening_to_dict(record) for record in records]})
    except Exception:
        logger.exception("Could not load history")
        return jsonify({"error": "Unable to load screening history."}), 500
    finally:
        db.close()


@app.get("/api/history/<int:record_id>/image")
def history_image(record_id: int):
    if not ADMIN_PASSWORD:
        return jsonify({"error": "History is disabled until MASKY_ADMIN_PASSWORD is configured."}), 503
    if not admin_authorized():
        return jsonify({"error": "Administrator password is missing or incorrect."}), 401
    db = DBSession()
    try:
        record = db.get(Screening, record_id)
        if not record or not record.image_filename:
            return jsonify({"error": "No saved image exists for this screening."}), 404
        # Resolve and verify that the file remains inside CAPTURE_DIR.
        image_path = (CAPTURE_DIR / record.image_filename).resolve()
        if image_path.parent != CAPTURE_DIR.resolve() or not image_path.is_file():
            return jsonify({"error": "Saved image was not found."}), 404
        return send_file(image_path, mimetype="image/jpeg", as_attachment=False,
                         download_name=f"masky-screening-{record_id}.jpg")
    except Exception:
        logger.exception("Could not retrieve saved image")
        return jsonify({"error": "Unable to retrieve the saved image."}), 500
    finally:
        db.close()


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Request too large. Images must be 10 MB or smaller."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
