# Face Recognition with InsightFace on Fedora

This project demonstrates real-time face detection and recognition using the [InsightFace](https://github.com/deepinsight/insightface) library and your webcam. It is set up for use on Fedora Linux, but can be adapted for other systems.

## Features
- **Real-time face detection** using state-of-the-art deep learning models (RetinaFace).
- **Face recognition**: Identify known people by comparing live webcam faces to a folder of known images.
- **Robust to small/far faces** thanks to modern models.

---

## Setup Instructions

### 1. Install System Dependencies (Fedora)

To enable OpenCV GUI support:
```bash
sudo dnf install gtk3-devel pkgconfig
```

### 2. Install Python Dependencies

```bash
pip install insightface opencv-python onnxruntime numpy
```

> If you previously installed `opencv-python-headless`, uninstall it first:
> ```bash
> pip uninstall opencv-python-headless -y
> ```

### 3. Prepare Known Faces

- Create a folder named `known_faces` in your project directory.
- Add clear, front-facing images of people you want to recognize. Name each file as the person's name (e.g., `alice.jpg`, `bob.png`).

### 4. Run the Webcam Recognition Script

Run the provided `webcam.py` script:
```bash
python webcam.py
```
- The script will open your webcam, detect faces, and label them if they match any known faces.
- Press `q` to quit.

---

## How It Works

1. **Model Loading**: The script uses `insightface.app.FaceAnalysis` with the `buffalo_l` model for both detection and recognition.
2. **Known Faces**: All images in `known_faces/` are processed at startup. The script extracts a face embedding for each and stores it with the filename as the label.
3. **Recognition**: For each detected face in the webcam feed, the script computes the cosine similarity with all known embeddings. If the similarity is above a threshold (default 0.5), the name is displayed; otherwise, "Unknown" is shown.

---

## Troubleshooting & What Happened Here

### Common Issues & Solutions

- **ONNXRuntime CUDA Warnings**: If you see errors about missing CUDA libraries, InsightFace is trying to use GPU. The script is set to use CPU (`ctx_id=-1`), so these are just warnings and can be ignored if you don't have a GPU.
- **OpenCV GUI Error**: If you get an error about `cv2.imshow` not being implemented, it means OpenCV was installed without GUI support. On Fedora, install `gtk3-devel` and `pkgconfig`, then reinstall `opencv-python`.
- **No module named 'onnxruntime'**: Install it with `pip install onnxruntime`.
- **No face found in known image**: Make sure your known face images are clear and front-facing.

### What was done in this project
- Switched from the `face_recognition` library to the more accurate and robust `insightface` library.
- Fixed missing dependencies (`onnxruntime`, OpenCV GUI support) and explained how to resolve them on Fedora.
- Provided a script that supports both detection and recognition, and instructions for adding new known faces.

---

## References
- [InsightFace GitHub](https://github.com/deepinsight/insightface)
- [InsightFace Documentation](https://insightface.ai/)
- [RetinaFace Paper](https://arxiv.org/abs/1905.00641)
- [ArcFace Paper](https://arxiv.org/abs/1801.07698)

---

## License
This project is for educational purposes and uses the MIT-licensed InsightFace library. 