"""Application entry point for Workshop Machine Failure Forecaster."""
import os
from flask import Flask, jsonify

from backend.database import init_db
from backend.predictor import PredictionEngine
from backend.routes import _load_active_dataset_into_state, bp
from config import DB_PATH, MAX_CONTENT_LENGTH, SECRET_KEY, STATIC_DIR, TEMPLATES_DIR


def create_app(db_path=None, load_data=True):
    app = Flask(
        __name__,
        template_folder=str(TEMPLATES_DIR),
        static_folder=str(STATIC_DIR),
    )
    app.config["SECRET_KEY"] = SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    app.config["DB_PATH"] = str(db_path or DB_PATH)

    init_db(app.config["DB_PATH"])

    app.extensions["forecaster_state"] = {
        "engine": PredictionEngine(),
        "scored_df": None,
        "dataset_id": None,
        "dataset_meta": None,
    }

    app.register_blueprint(bp)

    @app.errorhandler(413)
    def file_too_large(_err):
        mb = MAX_CONTENT_LENGTH / (1024 * 1024)
        return jsonify(error=f"File exceeds the maximum allowed upload size of {mb:.0f} MB."), 413

    @app.errorhandler(404)
    def not_found(_err):
        return jsonify(error="Requested resource was not found."), 404

    @app.errorhandler(500)
    def server_error(_err):
        return jsonify(error="An unexpected internal server error occurred."), 500

    if load_data:
        with app.app_context():
            _load_active_dataset_into_state(app)

    return app


app = create_app(load_data=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0" if os.environ.get("PORT") else "127.0.0.1", port=port, debug=False)
