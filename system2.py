import cv2
import numpy as np
import pickle
from insightface.app import FaceAnalysis
from numpy.linalg import norm


# CONFIG
REGISTERED_DB_PATH = "faces_db_insight.pkl"
UNKNOWN_DB_PATH = "unknown_faces.pkl"

FACE_SCAN_INTERVAL = 3

SIMILARITY_THRESHOLD = 0.5
UNKNOWN_THRESHOLD = 0.55

UNKNOWN_MAX_EMBEDDINGS = 20
UNKNOWN_FRAME_GAP = 15


# STRICT CONDITIONS
STRICT_MIN_WIDTH = 80
STRICT_MIN_HEIGHT = 90
STRICT_MIN_DET_SCORE = 0.7

STRICT_MAX_YAW = 20
STRICT_MAX_PITCH = 20
STRICT_MAX_ROLL = 15


# LENIENT CONDITIONS
LENIENT_MIN_WIDTH = 30
LENIENT_MIN_HEIGHT = 40
LENIENT_MIN_DET_SCORE = 0.45

LENIENT_MAX_YAW = 40
LENIENT_MAX_PITCH = 30
LENIENT_MAX_ROLL = 20


DET_SIZE = (640, 640)

VIDEO_PATHS = {
    "Cam_1": "video1.1.mp4",
    "Cam_2": "video2.mp4",
    "Cam_3": "video3.mp4",
    "Cam_4": "video4.mp4",
}

TRANSITION_RULES = {
    "Cam_1": ["Cam_2"],
    "Cam_2": ["Cam_1", "Cam_3", "Cam_4"],
    "Cam_3": ["Cam_2"],
    "Cam_4": ["Cam_2"],
}


def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))


def load_pickle(path):

    try:

        with open(path, "rb") as f:
            return pickle.load(f)

    except:
        return {}


def save_pickle(path, data):

    with open(path, "wb") as f:
        pickle.dump(data, f)



# LOAD DATABASES
registered_db = load_pickle(REGISTERED_DB_PATH)
unknown_db = load_pickle(UNKNOWN_DB_PATH)

unknown_embedding_counts = {}

for person, embeds in unknown_db.items():
    unknown_embedding_counts[person] = len(embeds)

last_unknown_add_frame = {}


# RECOGNITION
def recognize_registered(embedding, db):

    best_name = "Unknown"
    best_score = 0.0

    for name, data in db.items():

        if isinstance(data, list):

            embeddings = data

        elif isinstance(data, dict):

            embeddings = []

            for cam_list in data.values():

                if isinstance(cam_list, list):
                    embeddings.extend(cam_list)

        else:
            continue

        for e in embeddings:

            if not isinstance(e, np.ndarray):
                continue

            score = cosine_similarity(embedding, e)

            if score > best_score:

                best_score = score
                best_name = name

    if best_score >= SIMILARITY_THRESHOLD:
        return best_name

    return "Unknown"


def recognize_unknown(embedding, db):

    best_name = None
    best_score = 0.0

    for name, embeds in db.items():

        for e in embeds:

            if not isinstance(e, np.ndarray):
                continue

            score = cosine_similarity(embedding, e)

            if score > best_score:

                best_score = score
                best_name = name

    if best_score >= UNKNOWN_THRESHOLD:
        return best_name

    return None


def is_face_clear(face):

    x1, y1, x2, y2 = map(int, face.bbox)

    w = x2 - x1
    h = y2 - y1

    yaw, pitch, roll = face.pose

    conditions = [

        w > STRICT_MIN_WIDTH,
        h > STRICT_MIN_HEIGHT,

        face.det_score > STRICT_MIN_DET_SCORE,

        abs(yaw) < STRICT_MAX_YAW,
        abs(pitch) < STRICT_MAX_PITCH,
        abs(roll) < STRICT_MAX_ROLL
    ]

    return all(conditions)


def is_lenient_good(face):

    x1, y1, x2, y2 = map(int, face.bbox)

    w = x2 - x1
    h = y2 - y1

    yaw, pitch, roll = face.pose

    conditions = [

        w > LENIENT_MIN_WIDTH,
        h > LENIENT_MIN_HEIGHT,

        face.det_score > LENIENT_MIN_DET_SCORE,

        abs(yaw) < LENIENT_MAX_YAW,
        abs(pitch) < LENIENT_MAX_PITCH,
        abs(roll) < LENIENT_MAX_ROLL
    ]

    return all(conditions)


def reset_row():

    return {
        cam: 0
        for cam in VIDEO_PATHS.keys()
    }


def main():

    global registered_db
    global unknown_db

    app = FaceAnalysis(
        name="buffalo_l",
        providers=[
            "CUDAExecutionProvider",
            "CPUExecutionProvider"
        ]
    )

    app.prepare(
        ctx_id=0,
        det_size=DET_SIZE
    )

    cameras = {}
    frame_counts = {}
    fps_values = {}

    for cam_name, path in VIDEO_PATHS.items():

        cap = cv2.VideoCapture(path)

        if cap.isOpened():

            cameras[cam_name] = cap

            frame_counts[cam_name] = 0

            fps_values[cam_name] = (
                cap.get(cv2.CAP_PROP_FPS)
                or 25
            )

    person_table = {}
    last_known_camera = {}

    visible_persons = {
        cam: set()
        for cam in VIDEO_PATHS.keys()
    }

    summary = {}

    while cameras:
        true_unknowns_per_cam = {
            cam: 0
            for cam in VIDEO_PATHS.keys()
        }

        frame_face_storage = {}

        for cam_name in list(cameras.keys()):

            cap = cameras[cam_name]

            ret, frame = cap.read()

            if not ret:

                cap.release()
                del cameras[cam_name]
                continue

            frame_counts[cam_name] += 1

            current_time = round(
                frame_counts[cam_name]
                / fps_values[cam_name],
                2
            )

            if frame_counts[cam_name] % FACE_SCAN_INTERVAL == 0:
            	faces = app.get(frame)
            else:
            	faces = []	
            	

            frame_face_storage[cam_name] = (
                frame,
                faces,
                current_time
            )

            for face in faces:

                emb = face.embedding
                emb = emb / norm(emb)

                reg_name = recognize_registered(
                    emb,
                    registered_db
                )

                unk_name = recognize_unknown(
                    emb,
                    unknown_db
                )

                if (
                    reg_name == "Unknown"
                    and
                    unk_name is None
                ):

                    true_unknowns_per_cam[
                        cam_name
                    ] += 1


        for cam_name in list(frame_face_storage.keys()):

            frame, faces, current_time = (
                frame_face_storage[cam_name]
            )

            current_visible = set()
            recognized_this_frame = set()

            truly_unknown_faces = []

            for face in faces:

                emb = face.embedding
                emb = emb / norm(emb)

                reg_name = recognize_registered(
                    emb,
                    registered_db
                )

                unk_name = recognize_unknown(
                    emb,
                    unknown_db
                )

                if reg_name != "Unknown":

                    name = reg_name

                elif unk_name is not None:

                    name = unk_name

                else:

                    name = None
                    truly_unknown_faces.append(face)

                if name is not None:

                    if name not in person_table:

                        person_table[name] = reset_row()

                    person_table[name] = reset_row()

                    person_table[name][cam_name] = 2

                    last_known_camera[name] = cam_name

                    current_visible.add(name)

                    recognized_this_frame.add(name)

                    summary.setdefault(name, {})

                    if cam_name not in summary[name]:

                        summary[name][cam_name] = {
                            "first": current_time,
                            "last": current_time
                        }

                    else:

                        summary[name][cam_name]["last"] = (
                            current_time
                        )


            for face in faces:

                emb = face.embedding
                emb = emb / norm(emb)

                registered_name = recognize_registered(
                    emb,
                    registered_db
                )

                unknown_name = recognize_unknown(
                    emb,
                    unknown_db
                )

                if registered_name != "Unknown":

                    label = registered_name
                    color = (0, 255, 0)

                elif unknown_name is not None:

                    label = (
                        f"{unknown_name} "
                        f"({unknown_embedding_counts.get(unknown_name,0)}/20)"
                    )

                    color = (255, 0, 255)

                    if is_lenient_good(face):

                        current_count = (
                            unknown_embedding_counts.get(
                                unknown_name,
                                0
                            )
                        )

                        last_frame = (
                            last_unknown_add_frame.get(
                                unknown_name,
                                -UNKNOWN_FRAME_GAP
                            )
                        )

                        if (
                            current_count
                            < UNKNOWN_MAX_EMBEDDINGS
                            and
                            frame_counts[cam_name]
                            - last_frame
                            >= UNKNOWN_FRAME_GAP
                        ):

                            unknown_db[
                                unknown_name
                            ].append(emb)

                            unknown_embedding_counts[
                                unknown_name
                            ] = current_count + 1

                            last_unknown_add_frame[
                                unknown_name
                            ] = frame_counts[cam_name]

                            save_pickle(
                                UNKNOWN_DB_PATH,
                                unknown_db
                            )

                else:

                    tracked_people = list(
                        person_table.keys()
                    )

                    all_people_visible = True

                    for person in tracked_people:

                        if person not in current_visible:

                            all_people_visible = False
                            break

                    nobody_near = True

                    for person in tracked_people:

                        if person in current_visible:
                            continue

                        row = person_table.get(
                            person,
                            {}
                        )

                        if row.get(cam_name, 0) >= 1:

                            nobody_near = False
                            break


                    if is_face_clear(face):

                        create_unknown = False

                        if (
                            all_people_visible
                            or
                            nobody_near
                        ):

                            create_unknown = True


                        if create_unknown:

                            new_id = (
                                f"Unknown_{len(unknown_db)+1}"
                            )

                            unknown_db[new_id] = [emb]

                            unknown_embedding_counts[
                                new_id
                            ] = 1

                            last_unknown_add_frame[
                                new_id
                            ] = frame_counts[cam_name]

                            save_pickle(
                                UNKNOWN_DB_PATH,
                                unknown_db
                            )

                            if new_id not in person_table:

                                person_table[new_id] = (
                                    reset_row()
                                )

                            person_table[new_id][cam_name] = 2

                            last_known_camera[
                                new_id
                            ] = cam_name

                            summary.setdefault(
                                new_id,
                                {}
                            )

                            summary[new_id][cam_name] = {

                                "first": current_time,
                                "last": current_time
                            }

                            label = (
                                f"{new_id} "
                                f"(1/20)"
                            )

                            color = (255, 0, 255)

                        else:

                            maybe_candidates = []

                            for person, row in person_table.items():

                                if row.get(cam_name, 0) >= 1:

                                    maybe_candidates.append(
                                        person
                                    )

                            allow_maybe = False

                            candidate_person = None

                            if len(maybe_candidates) == 1:

                                candidate_person = (
                                    maybe_candidates[0]
                                )

                            if candidate_person is not None:

                                total_possible_unknowns = 0

                                candidate_row = (
                                    person_table.get(
                                        candidate_person,
                                        {}
                                    )
                                )

                                for possible_cam, value in candidate_row.items():

                                    if value >= 1:

                                        total_possible_unknowns += (
                                            true_unknowns_per_cam[
                                                possible_cam
                                            ]
                                        )

                                if total_possible_unknowns == 1:

                                    allow_maybe = True

                            if (
                                allow_maybe
                                and
                                len(maybe_candidates) == 1
                            ):

                                label = (
                                    f"Maybe "
                                    f"{maybe_candidates[0]}"
                                )

                                color = (0, 255, 255)

                            else:

                                label = "Unknown"

                                color = (0, 0, 255)

                    else:

                        maybe_candidates = []

                        for person, row in person_table.items():

                            if (
                                row.get(cam_name, 0) >= 1
                                and
                                person not in recognized_this_frame
                            ):

                                maybe_candidates.append(
                                    person
                                )

                        allow_maybe = False

                        candidate_person = None

                        if len(maybe_candidates) == 1:

                            candidate_person = (
                                maybe_candidates[0]
                            )

                        if candidate_person is not None:

                            total_possible_unknowns = 0

                            candidate_row = (
                                person_table.get(
                                    candidate_person,
                                    {}
                                )
                            )

                            for possible_cam, value in candidate_row.items():

                                if value >= 1:

                                    total_possible_unknowns += (
                                        true_unknowns_per_cam[
                                            possible_cam
                                        ]
                                    )

                            if total_possible_unknowns == 1:

                                allow_maybe = True

                        if (
                            allow_maybe
                            and
                            len(maybe_candidates) == 1
                        ):

                            label = (
                                f"Maybe "
                                f"{maybe_candidates[0]}"
                            )

                            color = (0, 255, 255)

                        else:

                            label = "Unknown"

                            color = (0, 0, 255)

                x1, y1, x2, y2 = map(
                    int,
                    face.bbox
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )


            for person in visible_persons[cam_name]:

                if person not in current_visible:

                    if person in last_known_camera:

                        last_cam = (
                            last_known_camera[person]
                        )

                        if person not in person_table:

                            person_table[person] = (
                                reset_row()
                            )

                        person_table[person] = reset_row()

                        person_table[person][last_cam] = 1

                        for neighbor in TRANSITION_RULES[last_cam]:

                            person_table[person][neighbor] = 1

            visible_persons[cam_name] = current_visible

            cv2.imshow(cam_name, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()

    print("\n========== FINAL SUMMARY ==========\n")

    for person, cams in summary.items():

        print(f"{person}:")

        for cam, times in cams.items():

            print(
                f"   {cam} -> "
                f"First Detected: {times['first']}s | "
                f"Last Detected: {times['last']}s"
            )

        print()


if __name__ == "__main__":
    main()
