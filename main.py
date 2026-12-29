import cv2
import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException
from insightface.app import FaceAnalysis

app = FastAPI()

# CPU mode for your initial Mac development setup
face_engine = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

face_engine.prepare(
    ctx_id=-1,
    det_size=(640, 640)
)

@app.post("/embedding")
async def create_embedding(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise HTTPException(400, "Invalid image")

    faces = face_engine.get(image)

    if len(faces) != 1:
        raise HTTPException(
            400,
            "Please submit a photo containing exactly one detectable face."
        )

    embedding = faces[0].normed_embedding

    return {
        "embedding": embedding.tolist()
    }