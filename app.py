import base64, io, json, os, secrets, sqlite3
import numpy as np, tensorflow as tf
from flask import Flask, render_template, request, session, abort
from PIL import Image, ImageOps

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(16)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "plantguard")
model = tf.keras.models.load_model("model.keras")
CLASSES = json.load(open("metrics.json"))["classes"]

def info():
    return json.load(open("diseases.json", encoding="utf-8"))

def db(sql, args=()):
    con = sqlite3.connect("history.db")
    with con:
        con.execute("create table if not exists h(user, time default current_timestamp, name, confidence)")
        rows = con.execute(sql, args).fetchall()
    con.close()
    return rows

def page(view, **kw):
    return render_template("index.html", view=view, **kw)

@app.get("/")
def home():
    return page("home")

@app.post("/predict")
def predict():
    files = [f for f in request.files.getlist("image") if f.filename]
    if not files:
        return page("home", error="Choose a leaf photo first."), 400
    try:
        img = Image.open(files[0])
        if img.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        return page("home", error="That file is not a readable JPG, PNG or WEBP image."), 400
    hsv = np.array(img.resize((64, 64)).convert("HSV"))
    leafy = ((hsv[..., 0] > 14) & (hsv[..., 0] < 110) & (hsv[..., 1] > 50)).mean()
    if leafy < .12:
        return page("home", error="No leaf found. Photograph one leaf close up on a plain background."), 400
    probs = model.predict(np.array(img.resize((64, 64)))[None], verbose=0)[0]
    top = [(info()[CLASSES[i]], round(float(probs[i]) * 100, 1)) for i in probs.argsort()[::-1][:3]]
    if request.form.get("save"):
        session.setdefault("user", secrets.token_hex(8))
        db("insert into h(user,name,confidence) values(?,?,?)", (session["user"], top[0][0]["name"], top[0][1]))
    buf = io.BytesIO()
    img.thumbnail((600, 600))
    img.save(buf, "JPEG")
    return page("result", top=top, photo=base64.b64encode(buf.getvalue()).decode())

@app.get("/history")
def history():
    rows = db("select time,name,confidence from h where user=? order by rowid desc", (session.get("user", ""),))
    return page("history", rows=rows)

@app.route("/admin", methods=["GET", "POST"])
def admin():
    data, message = info(), ""
    if request.method == "POST":
        key = request.form.get("key")
        if key not in data:
            abort(400)
        if secrets.compare_digest(request.form.get("password", "").encode(), ADMIN_PASSWORD.encode()):
            for field in ("symptoms", "prevention"):
                data[key][field] = request.form[field]
            json.dump(data, open("diseases.json", "w", encoding="utf-8"), indent=1)
            message = "Saved."
        else:
            message = "Wrong password. Nothing was changed."
    return page("admin", data=data, message=message)

@app.get("/about")
def about():
    return page("about", m=json.load(open("metrics.json")), data=info())

@app.errorhandler(413)
def too_big(_):
    return page("home", error="Image is over 5 MB. Choose a smaller one."), 413

if __name__ == "__main__":
    app.run()
