import cv2
import numpy as np
import pickle
import os
import time
from insightface.app import FaceAnalysis
from numpy.linalg import norm

# ================= CONFIG =================
DB_PATH = "faces_db_insight.pkl"
DET_SIZE = (320, 320)
VIDEO_PATHS = ["camvid1.mp4", "camvid3.mp4"]

NO_FACE_RESET_TIME = 1
SIMILARITY_THRESHOLD = 0.5
FREEZE_TIME = 2

MAX_EMBEDDINGS = 20
FRAME_GAP = 10

MIN_WIDTH = 80
MIN_HEIGHT = 90
# ==========================================


def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))


def load_db():

    if not os.path.exists(DB_PATH):

        with open(DB_PATH, "wb") as f:
            pickle.dump({}, f)

        return {}

    with open(DB_PATH, "rb") as f:
        return pickle.load(f)


def save_db(db):

    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)


def recognize(embedding, db):

    best_name = "Unknown"
    best_score = 0.0

    for name, cams in db.items():

        for cam_embeddings in cams.values():

            for e in cam_embeddings:

                score = cosine_similarity(embedding, e)

                if score > best_score:
                    best_score = score
                    best_name = name

    if best_score >= SIMILARITY_THRESHOLD:
        return best_name

    return "Unknown"


def get_next_person_id(db):

    existing_people = []

    for name in db.keys():

        if name.startswith("Person_"):

            split_name = name.split("_")

            if len(split_name) == 2 and split_name[1].isdigit():

                existing_people.append(int(split_name[1]))

    next_id = max(existing_people, default=0) + 1

    return f"Person_{next_id}"


def main():

    db = load_db()

    embedding_counts = {}

    for person, cams in db.items():

        embedding_counts[person] = {
            "cam1": len(cams.get("cam1", [])),
            "cam3": len(cams.get("cam3", []))
        }

    last_added_frame = {}

    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    app.prepare(ctx_id=0, det_size=DET_SIZE)

    caps = [cv2.VideoCapture(v) for v in VIDEO_PATHS]

    last_face_seen_time = time.time()

    recognized_active = False
    allow_new_person = True

    frame_counter = 0

    while True:

        frame_counter += 1

        ret1, frame1 = caps[0].read()

        if not ret1:
            print("camvid1 ended")
            break

        ret3, frame3 = caps[1].read()

        if not ret3:
            frame3 = None

        current_time = time.time()

        face_detected = False

        faces1 = app.get(frame1)

        faces3 = app.get(frame3) if frame3 is not None else []

        cam3_emb = None

        if len(faces3) > 0:

            cam3_face = faces3[0]

            cam3_emb = cam3_face.embedding / norm(cam3_face.embedding)

            x1_3, y1_3, x2_3, y2_3 = map(int, cam3_face.bbox)

            cv2.rectangle(
                frame3,
                (x1_3, y1_3),
                (x2_3, y2_3),
                (255, 255, 0),
                2
            )

        if len(faces1) > 0:

            face_detected = True
            last_face_seen_time = current_time

        for face in faces1:

            emb1 = face.embedding / norm(face.embedding)

            identity = recognize(emb1, db)

            x1, y1, x2, y2 = map(int, face.bbox)

            yaw, pitch, roll = face.pose

            w = x2 - x1
            h = y2 - y1

            all_ok = (
                w > MIN_WIDTH and
                h > MIN_HEIGHT and
                face.det_score > 0.7 and
                abs(yaw) < 20 and
                abs(pitch) < 20 and
                abs(roll) < 15
            )

            # ================= RECOGNIZED =================
            if identity != "Unknown":

                if identity not in embedding_counts:

                    embedding_counts[identity] = {
                        "cam1": 0,
                        "cam3": 0
                    }

                cam1_count = embedding_counts[identity]["cam1"]
                cam3_count = embedding_counts[identity]["cam3"]

                cv2.rectangle(
                    frame1,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame1,
                    f"{identity} C1:{cam1_count}/{MAX_EMBEDDINGS}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                if frame3 is not None and cam3_emb is not None:

                    cv2.putText(
                        frame3,
                        f"{identity} C3:{cam3_count}/{MAX_EMBEDDINGS}",
                        (x1_3, y1_3 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                recognized_active = True
                allow_new_person = False

                if all_ok:

                    last_frame = last_added_frame.get(
                        identity,
                        -FRAME_GAP
                    )

                    if frame_counter - last_frame >= FRAME_GAP:

                        if cam1_count < MAX_EMBEDDINGS:

                            db[identity]["cam1"].append(emb1)

                            embedding_counts[identity]["cam1"] += 1

                        if (
                            cam3_emb is not None and
                            cam3_count < MAX_EMBEDDINGS
                        ):

                            db[identity]["cam3"].append(cam3_emb)

                            embedding_counts[identity]["cam3"] += 1

                        last_added_frame[identity] = frame_counter

                        save_db(db)

            # ================= UNKNOWN =================
            else:

                conditions = {
                    "SIZE": (
                        w > MIN_WIDTH and h > MIN_HEIGHT,
                        f"{w}x{h}"
                    ),

                    "SCORE": (
                        face.det_score > 0.7,
                        f"{face.det_score:.2f}"
                    ),

                    "YAW": (
                        abs(yaw) < 20,
                        f"{yaw:.1f}"
                    ),

                    "PITCH": (
                        abs(pitch) < 20,
                        f"{pitch:.1f}"
                    ),

                    "ROLL": (
                        abs(roll) < 15,
                        f"{roll:.1f}"
                    )
                }

                box_color = (0, 255, 0) if all_ok else (0, 255, 255)

                cv2.rectangle(
                    frame1,
                    (x1, y1),
                    (x2, y2),
                    box_color,
                    2
                )

                start_y = y1 - 90

                for idx, (key, value_data) in enumerate(conditions.items()):

                    passed = value_data[0]
                    value = value_data[1]

                    text_color = (
                        (0, 255, 0)
                        if passed
                        else (0, 255, 255)
                    )

                    cv2.putText(
                        frame1,
                        f"{key}: {value}",
                        (x1, start_y + idx * 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        text_color,
                        1
                    )

                if allow_new_person and all_ok:

                    new_id = get_next_person_id(db)

                    db[new_id] = {
                        "cam1": [emb1],
                        "cam3": []
                    }

                    if cam3_emb is not None:

                        db[new_id]["cam3"].append(cam3_emb)

                    embedding_counts[new_id] = {
                        "cam1": 1,
                        "cam3": 1 if cam3_emb is not None else 0
                    }

                    save_db(db)

                    allow_new_person = False
                    recognized_active = True

                    freeze_start = time.time()

                    while time.time() - freeze_start < FREEZE_TIME:

                        cv2.imshow("camvid1.mp4", frame1)

                        if frame3 is not None:
                            cv2.imshow("camvid3.mp4", frame3)

                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

            break

        if (
            not face_detected and
            (current_time - last_face_seen_time > NO_FACE_RESET_TIME)
        ):

            if recognized_active:

                recognized_active = False
                allow_new_person = True

        cv2.imshow("camvid1.mp4", frame1)

        if frame3 is not None:
            cv2.imshow("camvid3.mp4", frame3)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    for cap in caps:
        cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
