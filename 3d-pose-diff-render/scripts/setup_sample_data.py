import os
import pickle
import urllib.request
import cv2
import numpy as np


def download_if_missing(url: str, dest_path: str) -> bool:
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"[OK] Already exists: {dest_path}")
        return True
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    print(f"[Downloading] {url} -> {dest_path}")
    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"[Done] Saved {dest_path}")
        return True
    except Exception as e:
        print(f"[Warning] Could not download {url}: {e}")
        return False


def create_smpl_stub(smpl_path: str) -> None:
    os.makedirs(os.path.dirname(smpl_path), exist_ok=True)
    num_verts, num_joints = 6890, 24

    # Approximate T-pose SMPL 24 joint coordinates (meters, Y-up)
    joint_coords = np.array([
        [ 0.00,  0.00,  0.00],  # 0: Pelvis
        [ 0.10, -0.08,  0.00],  # 1: L_Hip
        [-0.10, -0.08,  0.00],  # 2: R_Hip
        [ 0.00,  0.12,  0.00],  # 3: Spine1
        [ 0.10, -0.48,  0.00],  # 4: L_Knee
        [-0.10, -0.48,  0.00],  # 5: R_Knee
        [ 0.00,  0.26,  0.00],  # 6: Spine2
        [ 0.10, -0.88,  0.00],  # 7: L_Ankle
        [-0.10, -0.88,  0.00],  # 8: R_Ankle
        [ 0.00,  0.40,  0.00],  # 9: Spine3
        [ 0.10, -0.93,  0.10],  # 10: L_Foot
        [-0.10, -0.93,  0.10],  # 11: R_Foot
        [ 0.00,  0.52,  0.00],  # 12: Neck
        [ 0.08,  0.46,  0.00],  # 13: L_Collar
        [-0.08,  0.46,  0.00],  # 14: R_Collar
        [ 0.00,  0.65,  0.00],  # 15: Head
        [ 0.18,  0.46,  0.00],  # 16: L_Shoulder
        [-0.18,  0.46,  0.00],  # 17: R_Shoulder
        [ 0.44,  0.46,  0.00],  # 18: L_Elbow
        [-0.44,  0.46,  0.00],  # 19: R_Elbow
        [ 0.68,  0.46,  0.00],  # 20: L_Wrist
        [-0.68,  0.46,  0.00],  # 21: R_Wrist
        [ 0.76,  0.46,  0.00],  # 22: L_Hand
        [-0.76,  0.46,  0.00],  # 23: R_Hand
    ], dtype=np.float64)

    # Place vertices around their assigned joints with small spherical offsets so triangles have area
    rng = np.random.default_rng(42)
    assigned_joint = np.arange(num_verts) % num_joints
    v_template = joint_coords[assigned_joint] + rng.normal(0.0, 0.04, size=(num_verts, 3))
    v_template[:num_joints] = joint_coords

    J_regressor = np.zeros((num_joints, num_verts), dtype=np.float64)
    for j in range(num_joints):
        J_regressor[j, j] = 1.0

    weights = np.zeros((num_verts, num_joints), dtype=np.float64)
    weights[np.arange(num_verts), assigned_joint] = 1.0

    # Valid non-degenerate triangle indices across vertices
    faces = np.column_stack([
        np.arange(0, 13776) % num_verts,
        (np.arange(0, 13776) + 24) % num_verts,
        (np.arange(0, 13776) + 48) % num_verts,
    ]).astype(np.int32)

    smpl_stub = {
        "v_template": v_template,
        "shapedirs": np.zeros((num_verts, 3, 10), dtype=np.float64),
        "posedirs": np.zeros((num_verts, 3, 207), dtype=np.float64),
        "J_regressor": J_regressor,
        "weights": weights,
        "kintree_table": np.vstack([
            np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]),
            np.arange(num_joints),
        ]),
        "f": faces,
    }
    with open(smpl_path, "wb") as f:
        pickle.dump(smpl_stub, f)
    print(f"[Created] Non-degenerate T-pose SMPL_NEUTRAL.pkl at {smpl_path}")


def create_3dpw_sample(dataset_path: str, sequence_name: str, split: str) -> None:
    seq_pkl_path = os.path.join(dataset_path, "sequenceFiles", split, f"{sequence_name}.pkl")
    img_path = os.path.join(dataset_path, "imageFiles", sequence_name, "image_00000.jpg")

    os.makedirs(os.path.dirname(seq_pkl_path), exist_ok=True)
    os.makedirs(os.path.dirname(img_path), exist_ok=True)

    if not (os.path.exists(img_path) and os.path.getsize(img_path) > 0):
        download_if_missing(
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/messi5.jpg",
            img_path,
        )

    img = cv2.imread(img_path)
    h, w = img.shape[:2] if img is not None else (342, 548)
    focal = float(max(h, w))

    dummy_seq = {
        "sequence": sequence_name,
        "cam_intrinsics": np.array(
            [[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
        "cam_poses": np.eye(4, dtype=np.float32)[None, :, :],
        "jointPositions": [np.zeros((1, 72), dtype=np.float32)],
        "poses": [np.zeros((1, 72), dtype=np.float32)],
        "betas": [np.zeros((10,), dtype=np.float32)],
        "trans": [np.array([[0.0, 0.0, 2.5]], dtype=np.float32)],
        "poses2D": [np.zeros((1, 3, 18), dtype=np.float32)],
        "campose_valid": [np.ones((1,), dtype=np.int32)],
    }
    with open(seq_pkl_path, "wb") as f:
        pickle.dump(dummy_seq, f)
    print(f"[Created] Sample 3DPW sequence with jointPositions at {seq_pkl_path}")


def setup_all(
    dataset_path: str = "/content/data/3DPW",
    sequence_name: str = "sample_seq_00",
    split: str = "test",
    smpl_model_path: str = "/content/models/smpl/SMPL_NEUTRAL.pkl",
    pose_task_path: str = "/content/models/pose_landmarker_heavy.task",
) -> dict:
    task_url = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    )
    download_if_missing(task_url, pose_task_path)
    create_smpl_stub(smpl_model_path)
    create_3dpw_sample(dataset_path, sequence_name, split)

    return {
        "DATASET_PATH": dataset_path,
        "SEQUENCE_NAME": sequence_name,
        "SPLIT": split,
        "SMPL_MODEL_PATH": smpl_model_path,
        "POSE_TASK_PATH": pose_task_path,
    }
