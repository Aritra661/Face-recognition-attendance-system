from flask import Flask, render_template, request, jsonify, send_file
import cv2
import face_recognition
import numpy as np
import os, csv, pickle, base64
from datetime import datetime, date

app = Flask(__name__)

# ── Paths ──────────────────────────────────────────────
FACES_DIR    = "data/faces"          # stores face images
ENCODINGS    = "data/encodings.pkl"  # stores face encodings
ATTENDANCE   = "data/attendance.csv" # stores attendance log
os.makedirs(FACES_DIR, exist_ok=True)

# ── Helpers ────────────────────────────────────────────

def load_encodings():
    if os.path.exists(ENCODINGS):
        with open(ENCODINGS, "rb") as f:
            return pickle.load(f)
    return {}   # { "EMP001_John": encoding_array }

def save_encodings(data):
    with open(ENCODINGS, "wb") as f:
        pickle.dump(data, f)

def init_csv():
    if not os.path.exists(ATTENDANCE):
        with open(ATTENDANCE, "w", newline="") as f:
            csv.writer(f).writerow(["EmpID", "Name", "Date", "CheckIn", "CheckOut", "Status"])

def base64_to_image(b64_string):
    img_data = base64.b64decode(b64_string.split(",")[1])
    np_arr   = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

init_csv()

# ── Routes ─────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/admin")
def admin():
    return render_template("admin.html")

# Register a new employee with their face
@app.route("/register", methods=["POST"])
def register():
    data    = request.json
    emp_id  = data.get("emp_id", "").strip()
    name    = data.get("name", "").strip()
    image   = data.get("image")

    if not emp_id or not name or not image:
        return jsonify({"success": False, "message": "EmpID, Name and photo are required."})

    img  = base64_to_image(image)
    rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    encs = face_recognition.face_encodings(rgb)

    if not encs:
        return jsonify({"success": False, "message": "No face detected. Try again with better lighting."})

    encodings = load_encodings()
    key = f"{emp_id}_{name}"

    if key in encodings:
        return jsonify({"success": False, "message": "Employee already registered."})

    # Save face photo
    cv2.imwrite(f"{FACES_DIR}/{key}.jpg", img)
    encodings[key] = encs[0]
    save_encodings(encodings)

    return jsonify({"success": True, "message": f"{name} registered successfully!"})

# Mark attendance via face scan
@app.route("/mark", methods=["POST"])
def mark():
    data  = request.json
    image = data.get("image")
    mode  = data.get("mode", "checkin")   # "checkin" or "checkout"

    if not image:
        return jsonify({"success": False, "message": "No image received."})

    img  = base64_to_image(image)
    rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    encs = face_recognition.face_encodings(rgb)

    if not encs:
        return jsonify({"success": False, "message": "No face detected."})

    encodings = load_encodings()
    if not encodings:
        return jsonify({"success": False, "message": "No employees registered yet."})

    known_keys = list(encodings.keys())
    known_encs = list(encodings.values())
    distances  = face_recognition.face_distance(known_encs, encs[0])
    best_idx   = int(np.argmin(distances))
    confidence = round((1 - distances[best_idx]) * 100, 1)

    if distances[best_idx] > 0.50:
        return jsonify({"success": False, "message": "Face not recognized. Not registered?", "confidence": confidence})

    key    = known_keys[best_idx]
    emp_id, name = key.split("_", 1)
    today  = str(date.today())
    now    = datetime.now().strftime("%H:%M:%S")

    # Read existing records
    rows = []
    with open(ATTENDANCE, "r") as f:
        rows = list(csv.DictReader(f))

    # Find today's record for this employee
    existing = next((r for r in rows if r["EmpID"] == emp_id and r["Date"] == today), None)

    if mode == "checkin":
        if existing:
            return jsonify({"success": False, "message": f"{name} already checked in today at {existing['CheckIn']}."})
        rows.append({"EmpID": emp_id, "Name": name, "Date": today,
                     "CheckIn": now, "CheckOut": "", "Status": "Present"})
        msg = f"✅ Check-in recorded for {name} at {now}"
    else:
        if not existing:
            return jsonify({"success": False, "message": f"{name} hasn't checked in today."})
        if existing["CheckOut"]:
            return jsonify({"success": False, "message": f"{name} already checked out at {existing['CheckOut']}."})
        existing["CheckOut"] = now
        msg = f"👋 Check-out recorded for {name} at {now}"

    # Rewrite CSV
    with open(ATTENDANCE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["EmpID","Name","Date","CheckIn","CheckOut","Status"])
        w.writeheader()
        w.writerows(rows)

    return jsonify({"success": True, "message": msg, "name": name,
                    "emp_id": emp_id, "confidence": confidence})

# Get all attendance records
@app.route("/records")
def records():
    if not os.path.exists(ATTENDANCE):
        return jsonify([])
    with open(ATTENDANCE, "r") as f:
        rows = list(csv.DictReader(f))
    return jsonify(rows[::-1])   # newest first

# Get all registered employees
@app.route("/employees")
def employees():
    encodings = load_encodings()
    result = []
    for key in encodings:
        parts = key.split("_", 1)
        result.append({"emp_id": parts[0], "name": parts[1] if len(parts) > 1 else ""})
    return jsonify(result)

# Delete an employee
@app.route("/delete_employee", methods=["POST"])
def delete_employee():
    data   = request.json
    emp_id = data.get("emp_id")
    name   = data.get("name")
    key    = f"{emp_id}_{name}"

    encodings = load_encodings()
    if key not in encodings:
        return jsonify({"success": False, "message": "Employee not found."})

    del encodings[key]
    save_encodings(encodings)

    face_path = f"{FACES_DIR}/{key}.jpg"
    if os.path.exists(face_path):
        os.remove(face_path)

    return jsonify({"success": True, "message": f"{name} deleted successfully."})

# Download attendance CSV
@app.route("/download")
def download():
    return send_file(ATTENDANCE, as_attachment=True, download_name="attendance_report.csv")

if __name__ == "__main__":
    print("\n🚀 Face Attendance System running at http://127.0.0.1:5000\n")
    app.run(debug=True)