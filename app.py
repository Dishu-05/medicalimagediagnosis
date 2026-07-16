from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

model = tf.keras.models.load_model("model/medical_model.keras")

UPLOAD_FOLDER = "static"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(224,224))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img/255.0

    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        result = "PNEUMONIA"
    else:
        result = "NORMAL"

    return render_template(
        "index.html",
        prediction=result,
        image=file.filename
    )


if __name__ == "__main__":
    app.run(debug=True)