import cv2
import os
import numpy as np
import insightface

# Load the face analysis model
detector = insightface.app.FaceAnalysis(name='buffalo_l')
detector.prepare(ctx_id=-1)  # Use -1 for CPU, 0 for GPU

# Load and encode known faces
known_embeddings = []
known_names = []
known_dir = 'known_faces'

for filename in os.listdir(known_dir):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        img = cv2.imread(os.path.join(known_dir, filename))
        faces = detector.get(img)
        if faces:
            known_embeddings.append(faces[0].embedding)
            known_names.append(os.path.splitext(filename)[0])
        else:
            print(f"No face found in {filename}")

# Start webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = detector.get(frame)
    for face in faces:
        box = face.bbox.astype(int)
        name = "Unknown"
        if known_embeddings:
            # Compute cosine similarity with known faces
            sims = np.dot(known_embeddings, face.embedding) / (
                np.linalg.norm(known_embeddings, axis=1) * np.linalg.norm(face.embedding) + 1e-5
            )
            idx = np.argmax(sims)
            if sims[idx] > 0.5:  # Threshold, adjust as needed
                name = known_names[idx]
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        cv2.putText(frame, name, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("InsightFace Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
