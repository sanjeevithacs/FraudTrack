import io
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from bson import ObjectId
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from mongo import get_db, utc_now
from ml import load_or_train, predict_claim, REQUIRED_INPUT_COLUMNS, normalize_column_name


BASE_DIR = Path(__file__).resolve().parents[1]
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "fraudtrack-secret-key")


def login_required(view_func):
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    wrapper.__name__ = view_func.__name__
    return wrapper


def role_required(*roles):
    def decorator(view_func):
        def wrapper(*args, **kwargs):
            if "user_id" not in session:
                return redirect(url_for("login"))
            if session.get("role") not in roles:
                flash("You do not have access to that page.", "warning")
                return redirect(url_for("home"))
            return view_func(*args, **kwargs)

        wrapper.__name__ = view_func.__name__
        return wrapper

    return decorator


@app.context_processor
def inject_user():
    return {
        "current_user": session.get("username"),
        "current_role": session.get("role"),
        "current_profile_image": session.get("profile_image"),
    }


@app.route("/")
def splash():
    return render_template("splash.html")


@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/features")
def features():
    return render_template("features.html")


@app.route("/route-after-login")
@login_required
def route_after_login():
    role = session.get("role")
    if role == "admin":
        return redirect(url_for("admin_dashboard"))
    if role == "analyst":
        return redirect(url_for("analyst_dashboard"))
    return redirect(url_for("submit_claim"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        payload = request.get_json(silent=True) or request.form
        email = payload.get("email", "").strip().lower()
        password = payload.get("password", "")

        user = get_db().users.find_one({"email": email})
        if user and check_password_hash(user["password"], password):
            if user.get("role") not in {"user", "analyst", "admin"}:
                if request.is_json:
                    return jsonify({"error": "Unauthorized role"}), 403
                flash("Your account role is not authorized.", "danger")
                return redirect(url_for("login"))
            session["user_id"] = str(user["_id"])
            session["username"] = user["name"]
            session["role"] = user["role"]
            session["profile_image"] = user.get("profile_image")

            if request.is_json:
                return jsonify({"message": "Login successful"}), 200

            flash("Welcome back!", "success")
            return redirect(url_for("route_after_login"))

        if request.is_json:
            return jsonify({"error": "Invalid email or password"}), 401
        flash("Invalid email or password.", "danger")

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        payload = request.get_json(silent=True) or request.form
        name = payload.get("name", "").strip()
        email = payload.get("email", "").strip().lower()
        password = payload.get("password", "")
        role = "user"

        if not name or not email or not password:
            if request.is_json:
                return jsonify({"error": "Missing required fields"}), 400
            flash("All fields are required.", "warning")
            return redirect(url_for("register"))

        existing = get_db().users.find_one({"email": email})
        if existing:
            if request.is_json:
                return jsonify({"error": "Email already registered"}), 409
            flash("An account with this email already exists.", "warning")
            return redirect(url_for("register"))

        get_db().users.insert_one(
            {
                "name": name,
                "email": email,
                "password": generate_password_hash(password),
                "role": role,
                "profile_image": None,
                "created_at": utc_now(),
            }
        )

        if request.is_json:
            return jsonify({"message": "Registration successful"}), 201
        flash("Registration successful. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    user_id = session.get("user_id")
    users = get_db().users
    user = users.find_one({"_id": ObjectId(user_id)})

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        updates = {}
        if name:
            updates["name"] = name
        if email:
            updates["email"] = email

        if "profile_image" in request.files:
            file = request.files["profile_image"]
            if file and file.filename:
                filename = f"{user_id}_{file.filename}"
                save_path = UPLOAD_DIR / filename
                file.save(save_path)
                updates["profile_image"] = f"uploads/{filename}"
                session["profile_image"] = updates["profile_image"]

        if updates:
            users.update_one({"_id": ObjectId(user_id)}, {"$set": updates})
            session["username"] = updates.get("name", session.get("username"))
            flash("Profile updated successfully.", "success")
        return redirect(url_for("profile"))

    return render_template("profile.html", user=user)


@app.route("/upload-profile-image", methods=["POST"])
@login_required
def upload_profile_image():
    user_id = session.get("user_id")
    if "profile_image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["profile_image"]
    if not file or not file.filename:
        return jsonify({"error": "No image uploaded"}), 400

    filename = f"{user_id}_{file.filename}"
    save_path = UPLOAD_DIR / filename
    file.save(save_path)
    image_path = f"uploads/{filename}"

    get_db().users.update_one(
        {"_id": ObjectId(user_id)}, {"$set": {"profile_image": image_path}}
    )
    session["profile_image"] = image_path
    return jsonify({"image_url": url_for("static", filename=image_path)}), 200

@app.route("/user-dashboard")
@login_required
def user_dashboard():
    return redirect(url_for("my_claims"))


@app.route("/analyst-dashboard")
@role_required("analyst", "admin")
def analyst_dashboard():
    db = get_db()
    total_claims = db.claims.count_documents({})
    pending_claims = db.claims.count_documents({"status": {"$in": ["Submitted", "Under Review"]}})
    fraud_count = db.fraud_claims.count_documents({})
    genuine_count = db.genuine_claims.count_documents({})
    stats = {
        "total_claims": total_claims,
        "pending_claims": pending_claims,
        "fraud_count": fraud_count,
        "genuine_count": genuine_count,
    }
    return render_template("analyst_dashboard.html", stats=stats)


@app.route("/admin-dashboard")
@role_required("admin")
def admin_dashboard():
    db = get_db()
    stats = {
        "total_users": db.users.count_documents({}),
        "total_claims": db.claims.count_documents({}),
        "fraud_claims": db.fraud_claims.count_documents({}),
        "genuine_claims": db.genuine_claims.count_documents({}),
    }
    return render_template("admin_dashboard.html", stats=stats)


@app.route("/add-analyst", methods=["GET", "POST"])
@role_required("admin")
def add_analyst():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            flash("All fields are required.", "warning")
            return redirect(url_for("add_analyst"))

        existing = get_db().users.find_one({"email": email})
        if existing:
            flash("An account with this email already exists.", "warning")
            return redirect(url_for("add_analyst"))

        get_db().users.insert_one(
            {
                "name": name,
                "email": email,
                "password": generate_password_hash(password),
                "role": "analyst",
                "profile_image": None,
                "created_at": utc_now(),
            }
        )
        flash("Analyst account created successfully", "success")
        return redirect(url_for("add_analyst"))

    return render_template("add_analyst.html")


@app.route("/submit-claim", methods=["GET", "POST"])
@role_required("user")
def submit_claim():
    if request.method == "GET":
        return render_template("submit_claim.html")

    payload = request.get_json(silent=True) or request.form
    claim_data = build_claim_payload(payload)
    user_id = session.get("user_id")

    claim_doc = {
        "user_id": user_id,
        "claim_data": claim_data,
        "status": "Submitted",
        "analyst_decision": None,
        "prediction_score": None,
        "explanation": None,
        "created_at": utc_now(),
        "updated_at": utc_now(),
    }
    get_db().claims.insert_one(claim_doc)

    if request.is_json:
        return jsonify({"message": "Claim submitted successfully. Under verification."}), 201
    flash("Claim submitted successfully. Under verification.", "success")
    return redirect(url_for("my_claims"))


@app.route("/my-claims")
@role_required("user")
def my_claims():
    user_id = session.get("user_id")
    claims = list(get_db().claims.find({"user_id": user_id}).sort("created_at", -1))
    return render_template("my_claims.html", claims=claims)


@app.route("/review-claims")
@role_required("analyst", "admin")
def review_claims():
    unprocessed = list(
        get_db()
        .claims.find({"status": {"$in": ["Submitted", "Under Review"]}})
        .sort("created_at", 1)
    )
    unprocessed = attach_ids(unprocessed)
    return render_template("review_claims.html", claims=unprocessed)


@app.route("/claims")
@role_required("analyst", "admin")
def get_claims():
    claims = list(
        get_db()
        .claims.find({"status": {"$in": ["Submitted", "Under Review"]}})
        .sort("created_at", 1)
    )
    if request.is_json:
        return jsonify(serialize_claims(claims))
    return redirect(url_for("analyst_dashboard"))


@app.route("/claims/<claim_id>")
@role_required("analyst", "admin")
def claim_detail(claim_id):
    claim = get_db().claims.find_one({"_id": ObjectId(claim_id)})
    if not claim:
        flash("Claim not found.", "warning")
        return redirect(url_for("analyst_dashboard"))
    claim["id"] = str(claim["_id"])
    return render_template("claim_detail.html", claim=claim)


@app.route("/analyze-claim", methods=["POST"])
@role_required("analyst", "admin")
def analyze_claim():
    payload = request.get_json(silent=True) or request.form
    claim_id = payload.get("claim_id")
    claim = get_db().claims.find_one({"_id": ObjectId(claim_id)})
    if not claim:
        return jsonify({"error": "Claim not found"}), 404

    model, _ = load_or_train()
    label, probability, explanation = predict_claim(model, claim["claim_data"])

    updates = {
        "prediction_score": probability,
        "explanation": explanation,
        "status": "Under Review",
        "analyst_decision": label,
        "updated_at": utc_now(),
    }
    get_db().claims.update_one({"_id": ObjectId(claim_id)}, {"$set": updates})

    if request.is_json:
        return jsonify({"probability": probability, "explanation": explanation})
    flash("Analysis completed.", "success")
    return redirect(url_for("claim_detail", claim_id=claim_id))


@app.route("/decide-claim", methods=["POST"])
@role_required("analyst", "admin")
def decide_claim():
    claim_id = request.form.get("claim_id")
    decision = request.form.get("decision")
    claim = get_db().claims.find_one({"_id": ObjectId(claim_id)})
    if not claim:
        flash("Claim not found.", "warning")
        return redirect(url_for("analyst_dashboard"))

    status = "Approved" if decision == "approve" else "Rejected"
    claim_update = {
        "status": status,
        "analyst_decision": status,
        "updated_at": utc_now(),
    }
    get_db().claims.update_one({"_id": ObjectId(claim_id)}, {"$set": claim_update})

    archive_doc = {
        "claim_id": claim_id,
        "user_id": claim["user_id"],
        "claim_data": claim["claim_data"],
        "status": status,
        "prediction_score": claim.get("prediction_score"),
        "explanation": claim.get("explanation"),
        "analyst_decision": status,
        "decided_at": utc_now(),
    }
    if decision == "approve":
        get_db().genuine_claims.insert_one(archive_doc)
    else:
        get_db().fraud_claims.insert_one(archive_doc)

    flash(f"Claim marked as {status}.", "success")
    return redirect(url_for("analyst_dashboard"))


@app.route("/genuine-claims")
@role_required("admin")
def genuine_claims():
    claims = list(get_db().genuine_claims.find().sort("decided_at", -1))
    claims = attach_ids(claims)
    if request.is_json:
        return jsonify(serialize_claims(claims))
    return render_template("genuine_claims.html", claims=claims)


@app.route("/manage-users")
@role_required("admin")
def manage_users():
    users = list(get_db().users.find().sort("created_at", -1))
    users = attach_ids(users)
    return render_template("manage_users.html", users=users)


@app.route("/download-genuine-claims")
@role_required("admin")
def download_genuine_claims():
    claims = list(get_db().genuine_claims.find().sort("decided_at", -1))
    rows = []
    for claim in claims:
        row = {
            "claim_id": str(claim.get("claim_id", "")),
            "user_id": claim.get("user_id"),
            "status": claim.get("status"),
            "prediction_score": claim.get("prediction_score"),
            "decision_time": claim.get("decided_at"),
        }
        row.update(claim.get("claim_data", {}))
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)
    return send_file(
        io.BytesIO(csv_buffer.getvalue().encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="genuine_claims.csv",
    )


@app.route("/download-fraud-claims")
@role_required("admin")
def download_fraud_claims():
    claims = list(get_db().fraud_claims.find().sort("decided_at", -1))
    rows = []
    for claim in claims:
        row = {
            "claim_id": str(claim.get("claim_id", "")),
            "user_id": claim.get("user_id"),
            "status": claim.get("status"),
            "prediction_score": claim.get("prediction_score"),
            "decision_time": claim.get("decided_at"),
        }
        row.update(claim.get("claim_data", {}))
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)
    return send_file(
        io.BytesIO(csv_buffer.getvalue().encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="fraud_claims.csv",
    )


@app.route("/admin/delete-user/<user_id>", methods=["POST"])
@role_required("admin")
def delete_user(user_id):
    if session.get("user_id") == user_id:
        flash("You cannot remove your own account.", "warning")
        return redirect(url_for("manage_users"))

    get_db().users.delete_one({"_id": ObjectId(user_id)})
    flash("User removed.", "success")
    return redirect(url_for("manage_users"))


@app.route("/analyst-stats")
@role_required("analyst", "admin")
def analyst_stats():
    db = get_db()
    fraud_count = db.fraud_claims.count_documents({})
    genuine_count = db.genuine_claims.count_documents({})
    total_claims = db.claims.count_documents({})
    pending_claims = db.claims.count_documents({"status": {"$in": ["Submitted", "Under Review"]}})

    timeline = build_timeline(db.claims.find())
    return jsonify(
        {
            "fraud_count": fraud_count,
            "genuine_count": genuine_count,
            "total_claims": total_claims,
            "pending_claims": pending_claims,
            "timeline": timeline,
        }
    )


@app.route("/admin-stats")
@role_required("admin")
def admin_stats():
    db = get_db()
    fraud_count = db.fraud_claims.count_documents({})
    genuine_count = db.genuine_claims.count_documents({})
    total_claims = db.claims.count_documents({})
    timeline = build_timeline(db.claims.find())
    return jsonify(
        {
            "fraud_count": fraud_count,
            "genuine_count": genuine_count,
            "total_claims": total_claims,
            "timeline": timeline,
        }
    )


def build_claim_payload(form_data):
    def to_float(value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    def to_int(value, default=0):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return int(default)

    normalized = {normalize_column_name(k): v for k, v in form_data.items()}
    payload = {
        "months_as_customer": to_int(normalized.get("months_as_customer")),
        "age": to_int(normalized.get("age")),
        "policy_state": normalized.get("policy_state", "OH"),
        "policy_csl": normalized.get("policy_csl", "250/500"),
        "policy_deductable": to_int(normalized.get("policy_deductable")),
        "policy_annual_premium": to_float(normalized.get("policy_annual_premium")),
        "umbrella_limit": to_int(normalized.get("umbrella_limit")),
        "insured_sex": normalized.get("insured_sex", "MALE"),
        "insured_education_level": normalized.get("insured_education_level", "College"),
        "insured_occupation": normalized.get("insured_occupation", "adm-clerical"),
        "insured_hobbies": normalized.get("insured_hobbies", "reading"),
        "insured_relationship": normalized.get("insured_relationship", "other-relative"),
        "capital_gains": to_int(normalized.get("capital_gains")),
        "capital_loss": to_int(normalized.get("capital_loss")),
        "incident_date": normalized.get(
            "incident_date", datetime.utcnow().date().isoformat()
        ),
        "incident_type": normalized.get("incident_type", "Single Vehicle Collision"),
        "collision_type": normalized.get("collision_type", "Front Collision"),
        "incident_severity": normalized.get("incident_severity", "Minor Damage"),
        "authorities_contacted": normalized.get("authorities_contacted", "Police"),
        "incident_state": normalized.get("incident_state", "OH"),
        "incident_city": normalized.get("incident_city", "Columbus"),
        "incident_hour_of_the_day": to_int(
            normalized.get("incident_hour_of_the_day")
        ),
        "number_of_vehicles_involved": to_int(
            normalized.get("number_of_vehicles_involved")
        ),
        "property_damage": normalized.get("property_damage", "NO"),
        "bodily_injuries": to_int(normalized.get("bodily_injuries")),
        "witnesses": to_int(normalized.get("witnesses")),
        "police_report_available": normalized.get("police_report_available", "NO"),
        "total_claim_amount": to_float(normalized.get("total_claim_amount")),
        "injury_claim": to_float(normalized.get("injury_claim")),
        "property_claim": to_float(normalized.get("property_claim")),
        "vehicle_claim": to_float(normalized.get("vehicle_claim")),
        "auto_make": normalized.get("auto_make", "Ford"),
        "auto_model": normalized.get("auto_model", "Fusion"),
        "auto_year": to_int(normalized.get("auto_year", 2010)),
    }

    missing = [col for col in REQUIRED_INPUT_COLUMNS if payload.get(col) is None]
    if missing:
        for col in missing:
            payload[col] = "" if col not in ["incident_hour_of_the_day"] else 0
    return payload


def serialize_claims(claims):
    serialized = []
    for claim in claims:
        claim_copy = dict(claim)
        claim_copy["_id"] = str(claim_copy["_id"])
        serialized.append(claim_copy)
    return serialized


def attach_ids(docs):
    for doc in docs:
        doc["id"] = str(doc["_id"])
    return docs


def build_timeline(claims_cursor):
    buckets = {}
    for claim in claims_cursor:
        created_at = claim.get("created_at")
        if not created_at:
            continue
        try:
            date_obj = datetime.fromisoformat(created_at)
        except ValueError:
            continue
        key = f"{date_obj.year}-{date_obj.month:02d}"
        buckets[key] = buckets.get(key, 0) + 1
    timeline = [{"month": k, "count": buckets[k]} for k in sorted(buckets.keys())]
    return timeline


if __name__ == "__main__":
    app.run(debug=True)
