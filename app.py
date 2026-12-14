"""Dashboard segmentasi nasabah kartu kredit (mengikuti notebook Final Project DMV)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

st.set_page_config(page_title="Intelijen Kartu Kredit", page_icon="💳", layout="wide")

GOLD, BG, PANEL, TEXT, MUTED = "#C9A24A", "#0D0B09", "#17140F", "#F3EFE6", "#9C968A"

FITUR_TURUNAN = ["CREDIT_UTIL", "PAYMENT_RATIO", "CASH_SHARE", "INST_SHARE", "AVG_TICKET"]
FITUR_FINAL = ["BALANCE", "BALANCE_FREQUENCY", "CREDIT_LIMIT", "PURCHASES_FREQUENCY",
               "CASH_ADVANCE_FREQUENCY", "PRC_FULL_PAYMENT"] + FITUR_TURUNAN

SEGMEN = {
    "Revolver Pembelian": dict(
        warna="#E0784F", julukan="Belanja aktif, saldo dibawa",
        ciri="Sering berbelanja, saldo besar, jarang melunasi penuh.",
        aksi="Tawarkan konversi saldo ke cicilan dan pantau rasio pembayaran."),
    "Pengguna Cash Advance": dict(
        warna="#C95D6B", julukan="Mengandalkan tarik tunai",
        ciri="Hampir tidak berbelanja, rutin menarik tunai, utilisasi tinggi.",
        aksi="Pemantauan risiko ketat, tawarkan pembiayaan berbunga lebih rendah."),
    "Transactor (Pelunas Tagihan)": dict(
        warna="#C9A24A", julukan="Belanja rutin, saldo kecil",
        ciri="Paling sering berbelanja (banyak cicilan) dengan saldo kecil.",
        aksi="Pertahankan dengan reward dan cicilan 0%, kenaikan limit terukur."),
    "Pengguna Pasif": dict(
        warna="#7F9AA8", julukan="Kartu jarang dipakai",
        ciri="Saldo hampir tidak bergerak dan belanja jarang.",
        aksi="Program aktivasi: cashback transaksi pertama, promo merchant."),
}

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&family=JetBrains+Mono:wght@400;700&display=swap');
.stApp{{background:{BG};color:{TEXT};}}
.stApp,.stMarkdown p{{font-family:'Plus Jakarta Sans',sans-serif;}}
header[data-testid="stHeader"]{{background:transparent;}}
.block-container{{max-width:1500px;padding-top:2.5rem;}}
.stTabs [role="tab"] p{{text-transform:uppercase;font-weight:600;}}
.eyebrow{{font-family:'JetBrains Mono',monospace;color:{GOLD};letter-spacing:.14em;font-size:.78rem;
  text-transform:uppercase;margin:1.6rem 0 .5rem;}}
.grid4{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;}}
.seg{{background:{PANEL};border:1px solid #2b261c;border-top:3px solid var(--c);border-radius:16px;
  padding:18px;transition:transform .25s,box-shadow .25s,border-color .25s;animation:naik .7s both;
  animation-delay:var(--d);}}
.seg:hover{{transform:translateY(-8px);box-shadow:0 18px 34px rgba(0,0,0,.55);border-color:var(--c);}}
.seg .t{{font-weight:800;font-size:1.02rem;color:var(--c);}}
.seg .n{{font-family:'JetBrains Mono',monospace;font-size:1.7rem;font-weight:700;}}
.seg p{{margin:.35rem 0;color:{MUTED};font-size:.86rem;}}
.seg b{{color:{TEXT};}}
.bar{{height:5px;background:#2b261c;border-radius:9px;overflow:hidden;}}
.bar i{{display:block;height:100%;background:var(--c);width:var(--w);animation:isi 1.4s ease-out both;}}
@keyframes naik{{from{{opacity:0;transform:translateY(24px)}}to{{opacity:1;transform:none}}}}
@keyframes isi{{from{{width:0}}}}
@media (prefers-reduced-motion:reduce){{.seg,.bar i{{animation:none;}}}}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data & model
def baca_csv(sumber):
    return pd.read_csv(sumber, sep=None, engine="python")


def siapkan(raw):
    """Preprocessing dan feature engineering, sama dengan notebook."""
    df = raw.copy().set_index("CUST_ID")
    for kol in ["MINIMUM_PAYMENTS", "CREDIT_LIMIT"]:
        df[kol] = df[kol].fillna(df[kol].median())
    df["CASH_ADVANCE_FREQUENCY"] = df["CASH_ADVANCE_FREQUENCY"].clip(upper=1)
    df["CREDIT_UTIL"] = df["BALANCE"] / df["CREDIT_LIMIT"]
    df["PAYMENT_RATIO"] = df["PAYMENTS"] / (df["BALANCE"] + 1)
    df["CASH_SHARE"] = df["CASH_ADVANCE"] / (df["CASH_ADVANCE"] + df["PURCHASES"])
    df["INST_SHARE"] = df["INSTALLMENTS_PURCHASES"] / df["PURCHASES"]
    df["AVG_TICKET"] = df["PURCHASES"] / df["PURCHASES_TRX"]
    df[FITUR_TURUNAN] = df[FITUR_TURUNAN].replace([np.inf, -np.inf], np.nan).fillna(0)
    df["INST_SHARE"] = df["INST_SHARE"].clip(upper=1)
    return df


def beri_nama(median):
    """Aturan penamaan segmen dari notebook (berdasarkan median tiap cluster)."""
    nama = {}
    for c, m in median.iterrows():
        beli, tarik = m["PURCHASES_FREQUENCY"], m["CASH_ADVANCE_FREQUENCY"]
        if beli < 0.3 and tarik < 0.05:
            nama[c] = "Pengguna Pasif"
        elif beli < 0.3 and tarik >= 0.1:
            nama[c] = "Pengguna Cash Advance"
        elif m["PRC_FULL_PAYMENT"] >= 0.3 and tarik < 0.1:
            nama[c] = "Transactor (Pelunas Tagihan)"
        else:
            nama[c] = "Revolver Pembelian"
    return nama


@st.cache_resource(show_spinner="Melatih model K-Means...")
def latih(raw):
    df = siapkan(raw)
    scaler = StandardScaler()
    Z = scaler.fit_transform(np.log1p(df[FITUR_FINAL]))
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Z)
    df["CLUSTER"] = km.labels_
    nama = beri_nama(df.groupby("CLUSTER")[["PURCHASES_FREQUENCY", "CASH_ADVANCE_FREQUENCY",
                                             "PRC_FULL_PAYMENT"]].median())
    df["SEGMEN"] = df["CLUSTER"].map(nama)
    pca = PCA(random_state=42).fit(Z)
    return df, Z, scaler, km, nama, pca.transform(Z)[:, :3], pca.explained_variance_ratio_


@st.cache_data(show_spinner="Mengevaluasi jumlah klaster (sekitar 20 detik, sekali saja)...")
def evaluasi(Z):
    tautan = linkage(Z, method="ward")
    baris = []
    for k in range(2, 9):
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        baris.append((k, m.inertia_, silhouette_score(Z, m.labels_),
                      silhouette_score(Z, fcluster(tautan, t=k, criterion="maxclust") - 1)))
    return pd.DataFrame(baris, columns=["k", "inertia", "K-Means", "Hierarchical Ward"]), tautan


def cari_data():
    folder = Path(__file__).parent
    for nama in ["DATASET_FP_DMV.csv", "CC GENERAL.csv"]:
        if (folder / nama).exists():
            return baca_csv(folder / nama)
    return None


raw = cari_data()
if raw is None:
    st.title("💳 Intelijen Kartu Kredit")
    st.info("File **DATASET_FP_DMV.csv** belum ada di repository. Unggah di sini untuk mencoba.")
    berkas = st.file_uploader("Unggah dataset (.csv)", type="csv")
    if berkas is None:
        st.stop()
    raw = baca_csv(berkas)

WAJIB = {"CUST_ID", "BALANCE", "BALANCE_FREQUENCY", "PURCHASES", "INSTALLMENTS_PURCHASES", "CASH_ADVANCE",
         "PURCHASES_FREQUENCY", "CASH_ADVANCE_FREQUENCY", "PURCHASES_TRX", "CREDIT_LIMIT", "PAYMENTS",
         "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT"}
if WAJIB - set(raw.columns):
    st.error(f"Kolom tidak ditemukan: {', '.join(sorted(WAJIB - set(raw.columns)))}")
    st.stop()

df, Z, scaler, km, nama_segmen, PC, var_ratio = latih(raw)
urutan = [s for s in SEGMEN if s in set(df["SEGMEN"])]
warna = {s: SEGMEN[s]["warna"] for s in urutan}
jumlah = df["SEGMEN"].value_counts()


def ribuan(n):
    return f"{n:,}".replace(",", ".")


def gaya(fig, tinggi=380):
    fig.update_layout(height=tinggi, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=TEXT, family="Plus Jakarta Sans"),
                      margin=dict(l=70, r=20, t=50, b=50), legend_title_text="")
    fig.update_xaxes(gridcolor="#2b261c", zerolinecolor="#2b261c")
    fig.update_yaxes(gridcolor="#2b261c", zerolinecolor="#2b261c")
    return fig


def grafik(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def judul(teks):
    st.markdown(f"<div class='eyebrow'>{teks}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- hero interaktif
kartu = []
for i, s in enumerate(urutan):
    g = df[df["SEGMEN"] == s]
    kartu.append(dict(
        nama=s, julukan=SEGMEN[s]["julukan"], warna=warna[s], aksi=SEGMEN[s]["aksi"],
        porsi=f"{jumlah[s] / len(df):.1%}", n=ribuan(int(jumlah[s])),
        limit=f"${g['CREDIT_LIMIT'].mean():,.0f}", saldo=f"${g['BALANCE'].mean():,.0f}",
        util=f"{g['CREDIT_UTIL'].median():.1%}", nomor=str(4001 + i)))

statistik = [
    ("Nasabah dianalisis", len(df), 0, "", ""),
    ("Total saldo berjalan", float(df["BALANCE"].sum() / 1e6), 2, "$", " jt"),
    ("Total belanja", float(df["PURCHASES"].sum() / 1e6), 2, "$", " jt"),
    ("Utilisasi median", float(df["CREDIT_UTIL"].median() * 100), 1, "", "%"),
]

HERO = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0D0B09;color:#F3EFE6;font-family:'Plus Jakarta Sans',sans-serif;overflow:hidden}
.mono,.eye,.chip{font-family:'JetBrains Mono',monospace}
.top{display:flex;justify-content:space-between;align-items:center;gap:10px;background:#17140F;border:1px solid #262118;
  border-radius:40px;padding:14px 26px;font-weight:800;font-size:15px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:#C9A24A;margin-right:12px;
  box-shadow:0 0 12px #C9A24A;animation:denyut 1.8s infinite}
button{font-family:inherit;cursor:pointer;border-radius:40px;font-weight:600;transition:.2s}
button:hover{transform:translateY(-2px);filter:brightness(1.15)}
.ghost{background:#17140F;color:#F3EFE6;border:1px solid #3a3222;padding:12px 22px}
#gerak{color:#C9A24A;padding:6px 16px;white-space:nowrap}
.hero{margin-top:18px;border:1px solid #262118;border-radius:24px;padding:44px 50px;display:grid;
  grid-template-columns:1.1fr .9fr;gap:30px;align-items:center;min-height:430px;
  background:linear-gradient(115deg,#17140F 30%,#2a2113 75%,#17140F);background-size:220% 100%;
  animation:kilau 12s ease-in-out infinite alternate}
.eye{color:#C9A24A;letter-spacing:.14em;font-size:13px;font-weight:700}
h1{font-size:clamp(30px,4vw,54px);line-height:1.1;margin:16px 0;font-weight:800;letter-spacing:-.02em}
h1 span{color:#C9A24A}
p{color:#9C968A;line-height:1.7;max-width:620px}
p b{color:#cfc8ba}
.aksi{display:flex;gap:14px;margin-top:24px;flex-wrap:wrap}
.emas{background:#C9A24A;border:0;color:#17140F;padding:12px 24px}
.panggung{perspective:1100px;justify-self:center;width:100%;max-width:560px;position:relative;animation:apung 5s ease-in-out infinite}
.miring,.putar{transform-style:preserve-3d;transition:transform .15s ease-out}
.kartu{position:relative;height:320px;transform-style:preserve-3d;transition:transform .8s cubic-bezier(.3,1.3,.4,1);cursor:pointer}
.kartu.balik{transform:rotateY(180deg)}
.sisi{position:absolute;inset:0;backface-visibility:hidden;-webkit-backface-visibility:hidden;border-radius:24px;
  border:1px solid var(--c);padding:30px;background:linear-gradient(135deg,#221c10,#100e0a 55%,#251c0f);
  box-shadow:0 26px 50px rgba(0,0,0,.6);overflow:hidden;display:flex;flex-direction:column;justify-content:space-between}
.sisi::after{content:"";position:absolute;top:-50%;left:-60%;width:35%;height:200%;transform:rotate(20deg);
  background:linear-gradient(90deg,transparent,rgba(255,235,180,.13),transparent);animation:sapu 4.5s infinite}
.belakang{transform:rotateY(180deg)}
.baris{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}
.chipkartu{flex:0 0 54px;height:40px;border-radius:8px;background:linear-gradient(135deg,#8a6d2f,#3d3014);border:1px solid #a98b42}
.lencana{border:1px solid var(--c);color:var(--c);border-radius:6px;padding:5px 12px;font-weight:800;font-size:13px;text-transform:uppercase}
.nomor{font-size:24px;letter-spacing:.14em}
.julukan{color:var(--c);font-weight:800;font-size:20px;margin-top:8px}
.kaki{display:flex;justify-content:space-between;gap:8px;border-top:1px solid #3a3222;padding-top:16px}
small{display:block;color:#8d877b;font-size:11px;text-transform:uppercase}
.kaki b{font-family:'JetBrains Mono',monospace;font-size:19px}
.chip{position:absolute;background:#17140F;border:1px solid #3a3222;border-radius:8px;padding:8px 14px;font-size:12px;z-index:3}
#porsi{top:-18px;right:-8px;color:#C9A24A}
.petunjuk{bottom:-36px;left:0;color:#9C968A}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:18px}
.stat{background:#17140F;border:1px solid #262118;border-radius:16px;padding:16px 20px;transition:.25s;animation:naik .8s both}
.stat:hover{border-color:#C9A24A;transform:translateY(-4px)}
.stat b{font:700 28px 'JetBrains Mono',monospace;color:#C9A24A;display:block;margin-top:6px}
@keyframes denyut{50%{opacity:.35}}
@keyframes kilau{to{background-position:100% 0}}
@keyframes apung{50%{translate:0 -10px}}
@keyframes sapu{0%{left:-60%}55%,100%{left:140%}}
@keyframes naik{from{opacity:0;translate:0 20px}}
body.diam *,body.diam *::after{animation:none!important;transition:none!important}
@media(max-width:850px){.hero{grid-template-columns:1fr;padding:26px 20px}.stats{grid-template-columns:1fr 1fr}
  .top{padding:12px 16px;font-size:12px}.kartu{height:260px}.sisi{padding:18px}.nomor{font-size:17px}
  .julukan{font-size:16px}#aksi{font-size:15px!important}.kaki b{font-size:15px}.stat b{font-size:20px}
  .petunjuk{display:none}#porsi{right:0}}
</style></head><body>
<div class="top"><div><span class="dot"></span>INTELIJEN KARTU KREDIT · 6M</div>
  <button id="gerak" class="ghost">● Motion on</button></div>
<div class="hero">
  <div>
    <div class="eye">TELEMETRI RISIKO &amp; SEGMENTASI KARTU KREDIT</div>
    <h1>Baca Pola Kartu Kredit. <span>Kelola Risiko Lebih Tajam.</span></h1>
    <p>Eksplorasi interaktif __N__ nasabah kartu kredit berbasis <b>log1p + Z-Score + K-Means (K=4) + PCA</b>.
    Pilih tab di bawah untuk berpindah halaman, atau klik kartu untuk membaliknya.</p>
    <div class="aksi"><button class="emas" id="ganti">Ganti Kartu Segmen ↻</button>
      <button class="ghost" id="balik">Balik Kartu ⇄</button></div>
  </div>
  <div class="panggung" id="panggung">
    <div class="chip" id="porsi"></div>
    <div class="miring" id="miring"><div class="putar" id="putar"><div class="kartu" id="kartu">
      <div class="sisi depan">
        <div class="baris"><div class="chipkartu"></div><div class="lencana" id="seg"></div></div>
        <div><div class="nomor mono" id="nomor"></div><div class="julukan" id="julukan"></div></div>
        <div class="kaki"><div><small>Limit rata-rata</small><b id="limit"></b></div>
          <div><small>Saldo rata-rata</small><b id="saldo"></b></div>
          <div><small>Utilisasi median</small><b id="util"></b></div></div>
      </div>
      <div class="sisi belakang">
        <div style="height:36px;background:#050403"></div>
        <div><small>Strategi yang disarankan</small><div class="julukan" id="aksi" style="font-size:19px;line-height:1.5"></div></div>
        <div class="kaki"><div><small>Jumlah nasabah</small><b id="jml"></b></div></div>
      </div>
    </div></div></div>
    <div class="chip petunjuk">HOVER 3D TILT · KLIK UNTUK BALIK</div>
  </div>
</div>
<div class="stats" id="stats"></div>
<script>
const K=__KARTU__, S=__STAT__, $=id=>document.getElementById(id);
let i=0, sibuk=false, gerak=!matchMedia('(prefers-reduced-motion: reduce)').matches;
function isi(){const d=K[i];document.body.style.setProperty('--c',d.warna);
  $('seg').textContent=d.nama.replace(' (Pelunas Tagihan)','');$('nomor').textContent='•••• •••• •••• '+d.nomor;
  $('julukan').textContent=d.julukan;$('porsi').textContent='PORSI: '+d.porsi;$('jml').textContent=d.n;
  for(const k of ['limit','saldo','util','aksi']) $(k).textContent=d[k];}
const balik=()=>$('kartu').classList.toggle('balik');
$('balik').onclick=balik;$('kartu').onclick=balik;
$('ganti').onclick=()=>{if(sibuk)return;const ganti=()=>{i=(i+1)%K.length;isi();};
  if(!gerak){ganti();return;} sibuk=true;const p=$('putar');p.style.transition='transform .22s';
  p.style.transform='rotateY(90deg)';
  setTimeout(()=>{ganti();p.style.transform='';setTimeout(()=>sibuk=false,240);},230);};
$('panggung').onmousemove=e=>{if(!gerak)return;const r=$('panggung').getBoundingClientRect();
  const x=(e.clientX-r.left)/r.width-.5,y=(e.clientY-r.top)/r.height-.5;
  $('miring').style.transform=`rotateY(${x*18}deg) rotateX(${-y*16}deg)`;};
$('panggung').onmouseleave=()=>$('miring').style.transform='';
const fmt=(v,d)=>v.toLocaleString('id-ID',{minimumFractionDigits:d,maximumFractionDigits:d});
$('stats').innerHTML=S.map((s,n)=>`<div class="stat" style="animation-delay:${n*.12}s"><small>${s[0]}</small><b id="s${n}"></b></div>`).join('');
const angka=p=>S.forEach((s,n)=>$('s'+n).textContent=s[3]+fmt(s[1]*p,s[2])+s[4]);
function hitung(){if(!gerak){angka(1);return;}const t0=performance.now();
  (function f(t){const p=Math.min(Math.max((t-t0)/1500,0),1);angka(1-(1-p)**3);if(p<1)requestAnimationFrame(f);})(t0);
  setTimeout(()=>angka(1),1700);}
function setel(){document.body.classList.toggle('diam',!gerak);$('gerak').textContent=gerak?'● Motion on':'○ Motion off';
  if(!gerak)$('miring').style.transform='';}
$('gerak').onclick=()=>{gerak=!gerak;setel();};
isi();setel();hitung();
</script></body></html>"""

st.iframe(HERO.replace("__KARTU__", json.dumps(kartu))
          .replace("__STAT__", json.dumps(statistik))
          .replace("__N__", ribuan(len(df))), height="content")

tab1, tab2, tab3 = st.tabs(["Ringkasan & Telemetri", "Direktori & Skrining", "Analisis & Metodologi"])

# ---------------------------------------------------------------- tab 1
with tab1:
    judul("Empat segmen nasabah")
    html = ""
    for n, s in enumerate(urutan):
        p = jumlah[s] / len(df)
        html += (f"<div class='seg' style='--c:{warna[s]};--d:{n * .12}s;--w:{p:.1%}'><div class='t'>{s}</div>"
                 f"<div class='n'>{p:.1%}</div><div class='bar'><i></i></div>"
                 f"<p><b>{ribuan(int(jumlah[s]))} nasabah.</b> {SEGMEN[s]['ciri']}</p>"
                 f"<p><b>Aksi:</b> {SEGMEN[s]['aksi']}</p></div>")
    st.markdown(f"<div class='grid4'>{html}</div>", unsafe_allow_html=True)

    judul("Peta nasabah 3D (PCA)")
    st.caption(f"Tekan ▶ Putar untuk memutar, atau seret dengan mouse. Tiga komponen ini mewakili "
               f"{var_ratio[:3].sum():.1%} varians.")
    fig = go.Figure()
    for s in urutan:
        m = (df["SEGMEN"] == s).to_numpy()
        fig.add_scatter3d(x=PC[m, 0], y=PC[m, 1], z=PC[m, 2], mode="markers", name=s,
                          text=df.index[m], hovertemplate="%{text}<extra>" + s + "</extra>",
                          marker=dict(size=2.2, color=warna[s], opacity=.75))
    fig.frames = [go.Frame(layout=dict(scene_camera_eye=dict(x=1.7 * np.cos(a), y=1.7 * np.sin(a), z=.8)))
                  for a in np.linspace(0, 2 * np.pi, 90)]
    sumbu = dict(backgroundcolor=BG, gridcolor="#2b261c", color=MUTED)
    fig.update_layout(
        scene=dict(xaxis=dict(title="PC1", **sumbu), yaxis=dict(title="PC2", **sumbu),
                   zaxis=dict(title="PC3", **sumbu), camera_eye=dict(x=1.7, y=0, z=.8)),
        updatemenus=[dict(type="buttons", direction="left", showactive=False, x=0, y=1.08, xanchor="left",
                          bgcolor=PANEL, font=dict(color=GOLD), buttons=[
            dict(label="▶ Putar", method="animate",
                 args=[None, dict(frame=dict(duration=80, redraw=True), transition=dict(duration=0),
                                  fromcurrent=True)]),
            dict(label="⏸ Jeda", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])])
    gaya(fig, 600).update_layout(legend=dict(orientation="h", y=0, itemsizing="constant"))
    grafik(fig)

    kiri, kanan = st.columns([2, 3])
    with kiri:
        judul("Komposisi nasabah")
        fig = go.Figure(go.Pie(labels=urutan, values=[jumlah[s] for s in urutan], hole=.68,
                               sort=False, marker=dict(colors=[warna[s] for s in urutan],
                                                       line=dict(color=BG, width=3))))
        fig.add_annotation(text=f"<b>{ribuan(len(df))}</b><br>nasabah", showarrow=False, font=dict(size=18))
        gaya(fig).update_layout(legend=dict(orientation="h", y=-.05))
        grafik(fig)
    with kanan:
        judul("Kontribusi terhadap portofolio (%)")
        kol = {"BALANCE": "Saldo", "PURCHASES": "Belanja", "CASH_ADVANCE": "Cash advance",
               "PAYMENTS": "Pembayaran", "CREDIT_LIMIT": "Limit"}
        porsi = df.groupby("SEGMEN")[list(kol)].sum() / df[list(kol)].sum() * 100
        panjang = porsi.loc[urutan].rename(columns=kol).reset_index().melt("SEGMEN")
        fig = px.bar(panjang, x="value", y="variable", color="SEGMEN", orientation="h",
                     color_discrete_map=warna, labels={"value": "", "variable": ""})
        fig.update_traces(texttemplate="%{x:.0f}", textposition="inside",
                          hovertemplate="%{y}: %{x:.1f}%<extra>%{fullData.name}</extra>")
        gaya(fig).update_layout(legend=dict(orientation="h", y=-.15), margin_l=110)
        grafik(fig)

# ---------------------------------------------------------------- tab 2
with tab2:
    judul("Direktori nasabah")
    a, b, c = st.columns([2, 2, 1])
    pilih = a.multiselect("Segmen", urutan, default=urutan)
    batas = float(np.ceil(df["CREDIT_UTIL"].max() * 100))
    util = b.slider("Utilisasi limit (%)", 0.0, batas, (0.0, batas))
    cari = c.text_input("Cari CUST_ID", placeholder="C10001")
    kolom = ["SEGMEN", "BALANCE", "CREDIT_LIMIT", "CREDIT_UTIL", "PURCHASES", "CASH_ADVANCE",
             "PAYMENTS", "PRC_FULL_PAYMENT"]
    hasil = df[df["SEGMEN"].isin(pilih) & (df["CREDIT_UTIL"] * 100).between(*util)]
    if cari:
        hasil = hasil[hasil.index.str.contains(cari.strip(), case=False, regex=False)]
    tabel = hasil[kolom].assign(CREDIT_UTIL=lambda d: d["CREDIT_UTIL"] * 100,
                                PRC_FULL_PAYMENT=lambda d: d["PRC_FULL_PAYMENT"] * 100)
    st.caption(f"{ribuan(len(tabel))} nasabah cocok")
    uang = st.column_config.NumberColumn(format="$%.0f")
    st.dataframe(tabel, width="stretch", height=380, column_config={
        "BALANCE": uang, "CREDIT_LIMIT": uang, "PURCHASES": uang, "CASH_ADVANCE": uang, "PAYMENTS": uang,
        "CREDIT_UTIL": st.column_config.ProgressColumn("Utilisasi", format="%.0f%%", min_value=0, max_value=100),
        "PRC_FULL_PAYMENT": st.column_config.NumberColumn("Lunas penuh", format="%.0f%%")})
    st.download_button("⬇ Unduh hasil filter (CSV)", hasil.to_csv().encode(), "segmen_terfilter.csv", "text/csv")

    judul("Skrining nasabah baru")
    st.caption("Isi perilaku nasabah. Model memetakannya ke segmen dengan pusat cluster terdekat.")
    with st.form("skrining"):
        a, b, c = st.columns(3)
        saldo = a.number_input("Saldo (BALANCE)", 0.0, value=1500.0, step=100.0)
        limit = a.number_input("Limit kredit", 50.0, value=3000.0, step=500.0)
        bayar = a.number_input("Total pembayaran", 0.0, value=850.0, step=100.0)
        belanja = b.number_input("Total belanja", 0.0, value=500.0, step=100.0)
        cicil = b.number_input("Belanja secara cicilan", 0.0, value=100.0, step=100.0)
        trx = b.number_input("Jumlah transaksi belanja", 0, value=8)
        tunai = b.number_input("Total cash advance", 0.0, value=0.0, step=100.0)
        f_saldo = c.slider("Frekuensi saldo berubah", 0.0, 1.0, 1.0)
        f_beli = c.slider("Frekuensi belanja", 0.0, 1.0, .5)
        f_tunai = c.slider("Frekuensi cash advance", 0.0, 1.0, 0.0)
        lunas = c.slider("Proporsi lunas penuh", 0.0, 1.0, 0.0)
        kirim = st.form_submit_button("Petakan segmen", type="primary")
    if kirim:
        if cicil > belanja:
            st.error("Belanja cicilan tidak boleh melebihi total belanja.")
        elif (belanja > 0) != (trx > 0):
            st.error("Total belanja dan jumlah transaksi harus sama-sama nol atau sama-sama terisi.")
        else:
            baru = pd.DataFrame([{
                "BALANCE": saldo, "BALANCE_FREQUENCY": f_saldo, "CREDIT_LIMIT": limit,
                "PURCHASES_FREQUENCY": f_beli, "CASH_ADVANCE_FREQUENCY": f_tunai,
                "PRC_FULL_PAYMENT": lunas, "CREDIT_UTIL": saldo / limit,
                "PAYMENT_RATIO": bayar / (saldo + 1),
                "CASH_SHARE": tunai / (tunai + belanja) if tunai + belanja else 0,
                "INST_SHARE": cicil / belanja if belanja else 0,
                "AVG_TICKET": belanja / trx if trx else 0}])[FITUR_FINAL]
            s = nama_segmen[int(km.predict(scaler.transform(np.log1p(baru)))[0])]
            st.success(f"**{s}**. {SEGMEN[s]['ciri']}\n\nSaran: {SEGMEN[s]['aksi']}")
            st.caption("Indikatif saja: dataset tidak memiliki label gagal bayar, jadi ini bukan skor risiko kredit.")

# ---------------------------------------------------------------- tab 3
with tab3:
    ev, tautan = evaluasi(Z)
    k4 = ev.set_index("k").loc[4]
    judul("Alur metode")
    st.markdown("Imputasi median → 5 fitur rasio → 11 fitur final → `log1p` → z-score → "
                "**K-Means (K=4)**, dibandingkan dengan Hierarchical Ward. PCA hanya untuk visualisasi.")
    a, b, c = st.columns(3)
    a.metric("Silhouette K-Means (K=4)", f"{k4['K-Means']:.3f}")
    b.metric("Silhouette Ward (K=4)", f"{k4['Hierarchical Ward']:.3f}")
    c.metric("Varians PC1 + PC2", f"{var_ratio[:2].sum():.1%}")

    a, b = st.columns(2)
    with a:
        judul("Elbow")
        grafik(gaya(px.line(ev, x="k", y="inertia", markers=True, color_discrete_sequence=[GOLD])))
    with b:
        judul("Silhouette: K-Means vs Ward")
        fig = gaya(px.line(ev, x="k", y=["K-Means", "Hierarchical Ward"], markers=True,
                           color_discrete_sequence=[GOLD, "#E0784F"], labels={"value": "silhouette"}))
        grafik(fig.update_layout(legend=dict(orientation="h", y=1.15)))

    judul("Dendrogram Ward (20 cabang terakhir)")
    d = dendrogram(tautan, truncate_mode="lastp", p=20, no_plot=True)
    fig = go.Figure()
    for x, y in zip(d["icoord"], d["dcoord"]):
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=GOLD), showlegend=False, hoverinfo="y")
    fig.update_xaxes(tickvals=list(range(5, 10 * len(d["ivl"]), 10)), ticktext=d["ivl"],
                     title="Jumlah nasabah di cabang")
    fig.update_yaxes(title="Jarak Ward")
    grafik(gaya(fig))

    judul("Profil z-score tiap segmen")
    zz = pd.DataFrame(Z, columns=FITUR_FINAL, index=df.index).groupby(df["SEGMEN"]).mean().loc[urutan]
    grafik(gaya(px.imshow(zz, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                          color_continuous_midpoint=0, labels=dict(x="", y="", color="z")), 460)
           .update_layout(margin=dict(l=190, b=170)).update_xaxes(tickangle=-40))

    judul("Aturan pembeda (decision tree, kedalaman 3)")
    Xtr, Xte, ytr, yte = train_test_split(pd.DataFrame(Z, columns=FITUR_FINAL), df["CLUSTER"].values,
                                          test_size=.2, stratify=df["CLUSTER"].values, random_state=42)
    pohon = DecisionTreeClassifier(max_depth=3, random_state=42).fit(Xtr, ytr)
    st.caption(f"Akurasi latih {accuracy_score(ytr, pohon.predict(Xtr)):.3f}, uji "
               f"{accuracy_score(yte, pohon.predict(Xte)):.3f}. Nilai ambang dalam z-score.")
    aturan = export_text(pohon, feature_names=FITUR_FINAL)
    for cl, s in nama_segmen.items():
        aturan = aturan.replace(f"class: {cl}\n", f"→ {s}\n")
    st.code(aturan, language=None)

    judul("Keterbatasan")
    st.markdown("- Silhouette sekitar 0,26: struktur cluster lemah, batas antar segmen tumpang tindih.\n"
                "- K=4 dipilih karena kegunaan bisnis; K=3 tetap alternatif yang sah.\n"
                "- Tidak ada label gagal bayar, sehingga klaim risiko hanya indikatif.\n"
                "- Data berupa potret satu periode.")
