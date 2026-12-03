# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Construct QA pairs for fine-tuning.

The QA pairs are constructed based on the prompts defined in `prompts.py`.
The QA pairs are stored in a JSON file, which will be used for fine-tuning the model. The QA pairs are constructed
for each sample in the dataset, and the answers are generated based on the ground truth labels of the dataset.
The QA pairs are constructed for both the training and validation sets, and the generated QA pairs are stored in
separate JSON files for training and validation.

Template:
{
    "question": "<question_text>",
    "answer": "<answer_text>",
    "image": "<image_path>",
    "head_bbox": [x1, y1, x2, y2],
}

Questions:
A. For inout query:
1) "Is the gaze target of <PERSON> inside the frame?",
2) "Is <PERSON> looking at something in the scene?",
3) "What is the probability that the focus of <PERSON> lies inside the current image area?",
4) "How probable is it that <PERSON> is looking at something within the boundaries of the scene?",
5) "How certain are you that what <PERSON> is looking at is shown in the image?",
6) "Estimate the probability that the gaze point of <PERSON> lies within the frame.",
7) "Rate the likelihood that the gaze of <PERSON> is directed at something within the frame.",
8) "Assign a probability representing the chance that the visual target of <PERSON> lies inside the frame.",
9) "Determine the probability that the focus of <PERSON> is contained within the scene.",
10)"Evaluate the chance that <PERSON> is looking at something that is in this photograph.",

Answer:
```json
[
  {"inout": 1.0}
]
```

B. For gaze point query:
1) "Where is <PERSON> looking at?",
2) "What is the gaze point of <PERSON>?",
3) "Where is the focus of <PERSON>?",
4) "Estimate the gaze point of <PERSON>.",
5) "Localize the gaze point of <PERSON> within the image.",
6) "Where is the visual target of <PERSON> in the image?",
7) "Where is the attention of <PERSON> currently directed?",
8) "Find the point of interest for <PERSON>.",
9) "Determine the gaze destination of <PERSON>.",
10) "What are the coordinates of the gaze target for <PERSON> within the frame?",

Answer:
```json
[
  {"gaze_point": [x, y]}
]
```

<PERSON>
The placeholder for the person can be replaced with different expressions to increase the diversity of the questions. Here are some variations:

- For Coord:
1) the <person> whose head is within the bounding box [x1, y1, x2, y2]
2) the <person> located at [x1, y1, x2, y2]
3) the <person> whose head is enclosed by the bounding box [x1, y1, x2, y2]
4) the <person> whose head is bounded by [x1, y1, x2, y2]
5) the <person> whose head is identified in the region [x1, y1, x2, y2]

- For BBox:
1) the <person> whose head is within the red bounding box
2) the <person> located in the red bounding box
3) the <person> whose head is enclosed by the red bounding box
4) the <person> whose head is bounded by the red bounding box
5) the <person> whose head is identified in the red bounding box

<person>
The placeholder for <person> can be replaced with different expressions to increase the diversity of the questions. Here are some variations:
1) person
2) subject
3) individual
4) human

"""

import argparse
import json
import os
import random

import numpy as np
import pandas as pd
from tqdm import tqdm


# Inout question templates (use <PERSON> placeholder)
INOUT_QUESTIONS = [
    "Is the gaze target of <PERSON> inside the frame?",
    "Is <PERSON> looking at something in the scene?",
    "What is the probability that the focus of <PERSON> lies inside the current image area?",
    "How probable is it that <PERSON> is looking at something within the boundaries of the scene?",
    "How certain are you that what <PERSON> is looking at is shown in the image?",
    "Estimate the probability that the gaze point of <PERSON> lies within the frame.",
    "Rate the likelihood that the gaze of <PERSON> is directed at something within the frame.",
    "Assign a probability representing the chance that the visual target of <PERSON> lies inside the frame.",
    "Determine the probability that the focus of <PERSON> is contained within the scene.",
    "Evaluate the chance that <PERSON> is looking at something that is in this photograph.",
]

# Gaze point question templates (use <PERSON> placeholder)
GAZE_QUESTIONS = [
    "Where is <PERSON> looking at?",
    "What is the gaze point of <PERSON>?",
    "Where is the focus of <PERSON>?",
    "Estimate the gaze point of <PERSON>.",
    "Localize the gaze point of <PERSON> within the image.",
    "Where is the visual target of <PERSON> in the image?",
    "Where is the attention of <PERSON> currently directed?",
    "Find the point of interest for <PERSON>.",
    "Determine the gaze destination of <PERSON>.",
    "What are the coordinates of the gaze target for <PERSON> within the frame?",
]

# <PERSON> for coord mode (with bbox coordinates, use {bbox} placeholder)
COORD_PERSON_TEMPLATES = [
    "the <person> whose head is within the bounding box {bbox}",
    "the <person> located at {bbox}",
    "the <person> whose head is enclosed by the bounding box {bbox}",
    "the <person> whose head is bounded by {bbox}",
    "the <person> whose head is identified in the region {bbox}",
]

# <PERSON> for bbox mode (with red bounding box)
BBOX_PERSON_TEMPLATES = [
    "the <person> whose head is within the red bounding box",
    "the <person> located in the red bounding box",
    "the <person> whose head is enclosed by the red bounding box",
    "the <person> whose head is bounded by the red bounding box",
    "the <person> whose head is identified in the red bounding box",
]

# <person> = person | subject | individual | human
PERSON = ["person", "subject", "individual", "human"]


def replace_person_placeholder(text, replacement):
    """Replace person placeholder in a template.

    Supports both `<person>` and `<PERSON>` styles used in templates.
    """
    return text.replace("<PERSON>", replacement).replace("<person>", replacement)


def format_bbox(bbox, target_model="default"):
    """Format bounding box coordinates.

    Args:
        bbox: Normalized bbox coordinates [x1, y1, x2, y2] in range [0, 1]
        target_model: Target model type ('qwen' or 'default')
            - 'qwen': Scale to [0, 1000] range (Qwen's coordinate system)
            - 'default': Keep [0, 1] range with 3 decimal places

    Returns:
        Formatted bbox string
    """
    if target_model == "qwen":
        # Qwen uses [0, 1000] coordinate system
        scaled = [int(round(x * 1000)) for x in bbox]
        return f"[{scaled[0]}, {scaled[1]}, {scaled[2]}, {scaled[3]}]"
    else:
        # Default: [0, 1] with 3 decimal places
        return f"[{bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f}, {bbox[3]:.3f}]"


def format_point(point, target_model="default"):
    """Format gaze point coordinates.

    Args:
        point: Normalized point coordinates [x, y] in range [0, 1]
        target_model: Target model type ('qwen' or 'default')
            - 'qwen': Scale to [0, 1000] range (Qwen's coordinate system)
            - 'default': Keep [0, 1] range with 3 decimal places

    Returns:
        Formatted point as list
    """
    if target_model == "qwen":
        # Qwen uses [0, 1000] coordinate system
        return [int(round(point[0] * 1000)), int(round(point[1] * 1000))]
    else:
        # Default: [0, 1] with 3 decimal places
        return [round(float(point[0]), 3), round(float(point[1]), 3)]


def apply_bbox_jitter(bbox, jitter_range=(-0.1, 0.1)):
    """Apply random jitter to normalized bounding box coordinates.

    Args:
        bbox: Normalized bbox coordinates [x1, y1, x2, y2] in range [0, 1]
        jitter_range: Tuple (min, max) for jitter factor. Default (-0.1, 0.1)
                     The jitter is applied as a fraction of bbox width/height

    Returns:
        Jittered bbox coordinates clipped to [0, 1] range
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1

    # Generate random jitter for each coordinate
    jitter = np.random.uniform(jitter_range[0], jitter_range[1], size=4)

    # Apply jitter (negative for x1,y1 and positive for x2,y2 to maintain consistency)
    x1_new = x1 - w * jitter[0]
    y1_new = y1 - h * jitter[1]
    x2_new = x2 + w * jitter[2]
    y2_new = y2 + h * jitter[3]

    # Clip to [0, 1] range
    x1_new = np.clip(x1_new, 0.0, 1.0)
    y1_new = np.clip(y1_new, 0.0, 1.0)
    x2_new = np.clip(x2_new, 0.0, 1.0)
    y2_new = np.clip(y2_new, 0.0, 1.0)

    return [x1_new, y1_new, x2_new, y2_new]


def set_random_seed(seed):
    """Set Python and NumPy RNG seeds for reproducible QA generation.

    Args:
        seed: Integer random seed.
    """
    random.seed(seed)
    np.random.seed(seed)


def resolve_generation_seeds(num_sampling, random_seeds):
    """Resolve the random seed used by each generation pass.

    Args:
        num_sampling: Number of sampling passes to execute.
        random_seeds: Optional list of integer seeds.

    Returns:
        List of per-pass seeds. `None` means use the current RNG state.
    """
    if random_seeds is None:
        return [None] * num_sampling

    if len(random_seeds) < num_sampling:
        raise ValueError(
            f"--random_seeds must provide at least {num_sampling} seed(s) when --num_sampling={num_sampling}, "
            f"got {len(random_seeds)}."
        )

    return list(random_seeds[:num_sampling])


def generate_person_description(mode, bbox=None, target_model="default"):
    """Generate a random person description to replace the <person> placeholder.

    Args:
        mode: 'coord' or 'bbox'
        bbox: Bounding box coordinates (only needed for coord mode)
        target_model: Target model type ('qwen' or 'default')

    Returns:
        A randomly selected person description string
    """
    if mode == "coord":
        template = random.choice(COORD_PERSON_TEMPLATES)
        person_desc = template.format(bbox=format_bbox(bbox, target_model))
    else:  # bbox mode
        person_desc = random.choice(BBOX_PERSON_TEMPLATES)

    # Randomly choose how to refer to the person (person/subject/individual/human).
    person_ref = random.choice(PERSON)
    return replace_person_placeholder(person_desc, person_ref)


def generate_inout_question(person_desc):
    """Generate a random inout question by replacing <person> with the given description.

    Args:
        person_desc: Person description string

    Returns:
        A randomly selected inout question string
    """
    template = random.choice(INOUT_QUESTIONS)
    return replace_person_placeholder(template, person_desc)


def generate_gaze_question(person_desc):
    """Generate a random gaze point question by replacing <person> with the given description.

    Args:
        person_desc: Person description string

    Returns:
        A randomly selected gaze point question string
    """
    template = random.choice(GAZE_QUESTIONS)
    return replace_person_placeholder(template, person_desc)


def generate_inout_answer(inout):
    """Generate answer for the inout query.

    Args:
        inout: 0 (looking outside) or 1 (looking inside)

    Returns:
        JSON formatted answer as a list with dict containing inout probability
    """
    return [{"inout": float(inout)}]


def generate_gaze_answer(inout, gaze_point=None, target_model="default"):
    """Generate answer for the gaze point query.

    Args:
        inout: 0 (looking outside) or 1 (looking inside)
        gaze_point: Gaze point coordinates (only used when inout == 1)
        target_model: Target model type ('qwen' or 'default')

    Returns:
        JSON formatted answer as a list with dict containing gaze_point
    """
    if inout == 1:  # Looking inside
        return [{"gaze_point": format_point(gaze_point, target_model)}]
    else:  # Looking outside (inout == 0)
        return [{"gaze_point": None}]


def process_gazefollow(
    data_root, ann_root, split, mode="coord", max_samples=None, jitter_bbox=False, target_model="default"
):
    """Process GazeFollow dataset to generate QA pairs.

    Args:
        data_root: Root directory of GazeFollow dataset
        ann_root: Annotation directory
        split: 'train', 'val', or 'test'
        mode: 'coord' or 'bbox'
        max_samples: Maximum number of samples to process (None for all)
        jitter_bbox: Whether to apply bbox jittering for data augmentation (only for train split)
        target_model: Target model type ('qwen' or 'default')
    """
    print(f"Processing GazeFollow {split} set with {mode} mode...")
    if max_samples:
        print(f"  (Limited to first {max_samples} samples)")
    if jitter_bbox and split == "train":
        print("  (Applying bbox jitter for data augmentation)")
    if target_model == "qwen":
        print("  (Using Qwen coordinate system: [0, 1000])")

    # Load annotations from HDF5 file
    annotations = pd.read_hdf(os.path.join(ann_root, f"gazefollow_{split}.h5"), "data")

    inout_qa_pairs = []
    gaze_qa_pairs = []

    # Create progress bar description
    desc = f"GazeFollow {split} ({mode} mode)"
    for idx, ann in enumerate(tqdm(annotations.itertuples(), total=len(annotations), desc=desc)):
        # Stop if we've reached max_samples
        if max_samples is not None and len(inout_qa_pairs) >= max_samples:
            break

        # Get image path (don't load the image, just store the path)
        frame_path = os.path.join(data_root, ann.path)
        if not os.path.exists(frame_path):
            print(f"Warning: Image {frame_path} not found, skipping...")
            continue

        # Get annotation arrays
        # Note: First entry (index 0) is always a zero box (placeholder) - ignore it
        head_bboxes = ann.head_bboxes
        person_ids = ann.person_ids
        inout = ann.inout

        # Get gaze_points - check both singular form (train/val) and plural form (test uses gaze_points_p1)
        # For test set, we'll use gaze_points_p1 later to get multi-annotations
        gaze_points = None
        if hasattr(ann, "gaze_points"):
            gaze_points = ann.gaze_points
        elif split == "test" and hasattr(ann, "gaze_points_p1"):
            # For test set, we don't have single gaze_points, will use gaze_points_p1 later
            # Create a placeholder - will be replaced with averaged points
            gaze_points = np.zeros((len(person_ids), 2))
        else:
            # If no gaze_points field at all, skip this sample
            continue

        if len(person_ids) < 2:
            continue

        # For GazeFollow test set: only use the last person (original logic)
        # For GazeFollow train/val: use all valid targets
        if split == "test":
            # Test set: use only the last person
            target_indices = [len(person_ids) - 1]
        else:
            # Train/val: use all valid targets (inout != -1, excluding index 0 placeholder)
            target_indices = [i for i in range(1, len(person_ids)) if inout[i] != -1]

        # Process each target person
        for target_idx in target_indices:
            # Get target person's data
            head_bbox = head_bboxes[target_idx]
            gaze_pt = gaze_points[target_idx]
            inout_val = inout[target_idx]

            # For test set, check if there are multiple annotations in gaze_points_p1
            multi_gaze_points = None
            gaze_pt_for_answer = gaze_pt  # Default: use single gaze point

            if split == "test" and hasattr(ann, "gaze_points_p1"):
                gaze_points_p1 = ann.gaze_points_p1
                # Filter out padding values [-1, -1] first, then clip to [0, 1]
                multi_gaze_points = [
                    np.clip(np.array(pt), 0.0, 1.0).tolist()
                    for pt in gaze_points_p1
                    if not np.allclose(pt, -1.0)  # Filter padding before clipping
                ]
                # If we have valid multiple annotations, use their average for the answer
                if len(multi_gaze_points) > 0:
                    # Calculate average of all valid gaze points
                    multi_gaze_array = np.array(multi_gaze_points)
                    gaze_pt_for_answer = np.mean(multi_gaze_array, axis=0)
                else:
                    multi_gaze_points = None

            # Skip if inout is unknown (-1)
            if inout_val == -1:
                continue

            # Skip if head bbox is padding value [0, 0, 0, 0]
            if np.allclose(head_bbox, 0.0):
                continue

            # GazeFollow data is already normalized, just clip to [0, 1]
            head_bbox_normalized = np.clip(np.array(head_bbox), 0.0, 1.0)
            has_valid_gaze_point = not np.allclose(gaze_pt_for_answer, -1.0)
            gaze_pt_normalized = np.clip(np.array(gaze_pt_for_answer), 0.0, 1.0) if has_valid_gaze_point else None

            # Apply jitter for training data augmentation (if enabled)
            if jitter_bbox and split == "train":
                head_bbox_for_question = apply_bbox_jitter(head_bbox_normalized)
            else:
                head_bbox_for_question = head_bbox_normalized

            # Generate person description (shared for both inout and gaze questions)
            person_desc = generate_person_description(mode, bbox=head_bbox_for_question, target_model=target_model)

            # Generate inout and gaze point questions separately
            inout_question = generate_inout_question(person_desc)
            gaze_question = generate_gaze_question(person_desc)

            # Generate answers separately
            inout_val_int = int(inout_val)
            inout_answer = generate_inout_answer(inout_val_int)
            gaze_answer = None
            if inout_val_int == 1 and gaze_pt_normalized is not None:
                gaze_answer = generate_gaze_answer(
                    inout_val_int, gaze_point=gaze_pt_normalized, target_model=target_model
                )

            # Format head bbox to 3 decimal places [x1, y1, x2, y2]
            # Store original (non-jittered) bbox in metadata
            head_bbox_formatted = [round(float(x), 3) for x in head_bbox_normalized]

            # If jittered, also store the jittered bbox used in the question
            if jitter_bbox and split == "train":
                head_bbox_jittered = [round(float(x), 3) for x in head_bbox_for_question]
            else:
                head_bbox_jittered = None

            # Shared metadata fields
            shared_meta = {
                "image": frame_path,
                "head_bbox": head_bbox_formatted,
                "head_bbox_jittered": head_bbox_jittered,
                "mode": mode,
                "inout": inout_val_int,
                "dataset": "gazefollow",
                "person_id": int(person_ids[target_idx]),
            }

            # For test set, add multiple gaze point annotations if available
            if split == "test" and multi_gaze_points is not None:
                multi_gaze_points_formatted = [
                    [round(float(pt[0]), 3), round(float(pt[1]), 3)] for pt in multi_gaze_points
                ]
                shared_meta["multi_gaze_points"] = multi_gaze_points_formatted
                shared_meta["num_annotations"] = len(multi_gaze_points_formatted)

            # Create inout QA pair
            inout_qa_pairs.append(
                {
                    "question": inout_question,
                    "answer": inout_answer,
                    **shared_meta,
                }
            )

            # Create gaze point QA pair (only when inout == 1, i.e., gaze target is inside the frame)
            if inout_val_int == 1 and gaze_answer is not None:
                gaze_qa_pairs.append(
                    {
                        "question": gaze_question,
                        "answer": gaze_answer,
                        **shared_meta,
                    }
                )

    return inout_qa_pairs, gaze_qa_pairs


def process_vat(data_root, ann_root, split, mode="coord", max_samples=None, jitter_bbox=False, target_model="default"):
    """Process VAT dataset to generate QA pairs.

    Args:
        data_root: Root directory of VAT dataset
        ann_root: Annotation directory
        split: 'train' or 'val'
        mode: 'coord' or 'bbox'
        max_samples: Maximum number of samples to process (None for all)
        jitter_bbox: Whether to apply bbox jittering for data augmentation (only for train split)
        target_model: Target model type ('qwen' or 'default')
    """
    print(f"Processing VAT {split} set with {mode} mode...")
    if max_samples:
        print(f"  (Limited to first {max_samples} samples)")
    if jitter_bbox and split == "train":
        print("  (Applying bbox jitter for data augmentation)")
    if target_model == "qwen":
        print("  (Using Qwen coordinate system: [0, 1000])")

    # Load annotations
    annotations = pd.read_hdf(os.path.join(ann_root, f"vat_{split}.h5"), "data")

    inout_qa_pairs = []
    gaze_qa_pairs = []

    # Create progress bar description
    desc = f"VAT {split} ({mode} mode)"
    for idx, ann in enumerate(tqdm(annotations.itertuples(), total=len(annotations), desc=desc)):
        # Stop if we've reached max_samples
        if max_samples is not None and len(inout_qa_pairs) >= max_samples:
            break

        # Get image path (don't load the image, just store the path)
        frame_path = os.path.join(data_root, ann.path)
        if not os.path.exists(frame_path):
            print(f"Warning: Image {frame_path} not found, skipping...")
            continue

        # Get annotation arrays
        # Note: First entry (index 0) is always a zero box (placeholder) - ignore it
        head_bboxes = ann.head_bboxes
        person_ids = ann.person_ids
        gaze_points = ann.gaze_points
        inout = ann.inout

        if len(person_ids) < 2:
            continue

        # For VAT: use all valid targets (inout != -1, excluding index 0 placeholder)
        target_indices = [i for i in range(1, len(person_ids)) if inout[i] != -1]

        # Process each target person
        for target_idx in target_indices:
            # Get target person's data
            head_bbox = head_bboxes[target_idx]
            gaze_pt = gaze_points[target_idx]
            inout_val = inout[target_idx]

            # Skip if inout is unknown (-1) - should not happen due to filtering above
            if inout_val == -1:
                continue

            # Skip if head bbox is padding value [0, 0, 0, 0]
            if np.allclose(head_bbox, 0.0):
                continue

            # VAT data is already normalized, just clip to [0, 1]
            head_bbox_normalized = np.clip(np.array(head_bbox), 0.0, 1.0)
            has_valid_gaze_point = not np.allclose(gaze_pt, -1.0)
            gaze_pt_normalized = np.clip(np.array(gaze_pt), 0.0, 1.0) if has_valid_gaze_point else None

            # Apply jitter for training data augmentation (if enabled)
            if jitter_bbox and split == "train":
                head_bbox_for_question = apply_bbox_jitter(head_bbox_normalized)
            else:
                head_bbox_for_question = head_bbox_normalized

            # Generate person description (shared for both questions)
            person_desc = generate_person_description(mode, bbox=head_bbox_for_question, target_model=target_model)

            # Generate inout and gaze point questions separately
            inout_question = generate_inout_question(person_desc)
            gaze_question = generate_gaze_question(person_desc)

            # Generate answers separately
            inout_val_int = int(inout_val)
            inout_answer = generate_inout_answer(inout_val_int)
            gaze_answer = None
            if inout_val_int == 1 and gaze_pt_normalized is not None:
                gaze_answer = generate_gaze_answer(
                    inout_val_int, gaze_point=gaze_pt_normalized, target_model=target_model
                )

            # Format head bbox to 3 decimal places [x1, y1, x2, y2]
            head_bbox_formatted = [round(float(x), 3) for x in head_bbox_normalized]

            # If jittered, also store the jittered bbox used in the question
            if jitter_bbox and split == "train":
                head_bbox_jittered = [round(float(x), 3) for x in head_bbox_for_question]
            else:
                head_bbox_jittered = None

            # Shared metadata fields
            shared_meta = {
                "image": frame_path,
                "head_bbox": head_bbox_formatted,
                "head_bbox_jittered": head_bbox_jittered,
                "mode": mode,
                "inout": inout_val_int,
                "dataset": "vat",
                "person_id": int(person_ids[target_idx]),
            }

            inout_qa_pairs.append({"question": inout_question, "answer": inout_answer, **shared_meta})
            # Only include gaze point QA pairs when inout == 1 and gaze point is valid
            if inout_val_int == 1 and gaze_answer is not None:
                gaze_qa_pairs.append({"question": gaze_question, "answer": gaze_answer, **shared_meta})

    return inout_qa_pairs, gaze_qa_pairs


def process_childplay(
    data_root, ann_root, split, mode="coord", max_samples=None, jitter_bbox=False, target_model="default"
):
    """Process ChildPlay dataset to generate QA pairs.

    Args:
        data_root: Root directory of ChildPlay dataset
        ann_root: Annotation directory
        split: 'train' or 'val'
        mode: 'coord' or 'bbox'
        max_samples: Maximum number of samples to process (None for all)
        jitter_bbox: Whether to apply bbox jittering for data augmentation (only for train split)
        target_model: Target model type ('qwen' or 'default')
    """
    print(f"Processing ChildPlay {split} set with {mode} mode...")
    if max_samples:
        print(f"  (Limited to first {max_samples} samples)")
    if jitter_bbox and split == "train":
        print("  (Applying bbox jitter for data augmentation)")
    if target_model == "qwen":
        print("  (Using Qwen coordinate system: [0, 1000])")

    # Load annotations
    annotations = pd.read_hdf(os.path.join(ann_root, f"childplay_{split}.h5"), "data")

    inout_qa_pairs = []
    gaze_qa_pairs = []

    # Create progress bar description
    desc = f"ChildPlay {split} ({mode} mode)"
    for idx, ann in enumerate(tqdm(annotations.itertuples(), total=len(annotations), desc=desc)):
        # Stop if we've reached max_samples
        if max_samples is not None and len(inout_qa_pairs) >= max_samples:
            break

        # Get image path (don't load the image, just store the path)
        frame_path = os.path.join(data_root, ann.path)
        if not os.path.exists(frame_path):
            print(f"Warning: Image {frame_path} not found, skipping...")
            continue

        # Get annotation arrays
        # Note: First entry (index 0) is always a zero box (placeholder) - ignore it
        head_bboxes = ann.head_bboxes
        person_ids = ann.person_ids
        gaze_points = ann.gaze_points
        inout = ann.inout

        if len(person_ids) < 2:
            continue

        # For ChildPlay: use all valid targets (inout != -1, excluding index 0 placeholder)
        target_indices = [i for i in range(1, len(person_ids)) if inout[i] != -1]

        # Process each target person
        for target_idx in target_indices:
            # Get target person's data
            head_bbox = head_bboxes[target_idx]
            gaze_pt = gaze_points[target_idx]
            inout_val = inout[target_idx]

            # Skip if inout is unknown (-1) - should not happen due to filtering above
            if inout_val == -1:
                continue

            # Skip if head bbox is padding value [0, 0, 0, 0]
            if np.allclose(head_bbox, 0.0):
                continue

            # ChildPlay data is already normalized, just clip to [0, 1]
            head_bbox_normalized = np.clip(np.array(head_bbox), 0.0, 1.0)
            has_valid_gaze_point = not np.allclose(gaze_pt, -1.0)
            gaze_pt_normalized = np.clip(np.array(gaze_pt), 0.0, 1.0) if has_valid_gaze_point else None

            # Apply jitter for training data augmentation (if enabled)
            if jitter_bbox and split == "train":
                head_bbox_for_question = apply_bbox_jitter(head_bbox_normalized)
            else:
                head_bbox_for_question = head_bbox_normalized

            # Generate person description (shared for both questions)
            person_desc = generate_person_description(mode, bbox=head_bbox_for_question, target_model=target_model)

            # Generate inout and gaze point questions separately
            inout_question = generate_inout_question(person_desc)
            gaze_question = generate_gaze_question(person_desc)

            # Generate answers separately
            inout_val_int = int(inout_val)
            inout_answer = generate_inout_answer(inout_val_int)
            gaze_answer = None
            if inout_val_int == 1 and gaze_pt_normalized is not None:
                gaze_answer = generate_gaze_answer(
                    inout_val_int, gaze_point=gaze_pt_normalized, target_model=target_model
                )

            # Format head bbox to 3 decimal places [x1, y1, x2, y2]
            head_bbox_formatted = [round(float(x), 3) for x in head_bbox_normalized]

            # If jittered, also store the jittered bbox used in the question
            if jitter_bbox and split == "train":
                head_bbox_jittered = [round(float(x), 3) for x in head_bbox_for_question]
            else:
                head_bbox_jittered = None

            # Shared metadata fields
            shared_meta = {
                "image": frame_path,
                "head_bbox": head_bbox_formatted,
                "head_bbox_jittered": head_bbox_jittered,
                "mode": mode,
                "inout": inout_val_int,
                "dataset": "childplay",
                "person_id": int(person_ids[target_idx]),
            }

            inout_qa_pairs.append({"question": inout_question, "answer": inout_answer, **shared_meta})
            # Only include gaze point QA pairs when inout == 1 and gaze point is valid
            if inout_val_int == 1 and gaze_answer is not None:
                gaze_qa_pairs.append({"question": gaze_question, "answer": gaze_answer, **shared_meta})

    return inout_qa_pairs, gaze_qa_pairs


def convert_to_sharegpt_format(qa_pairs, max_samples=None):
    """Convert QA pairs to ShareGPT format for multi-modal fine-tuning.

    ShareGPT format structure:
    {
        "conversations": [
            {"from": "human", "value": "question with <image> tag"},
            {"from": "gpt", "value": "answer in JSON format"}
        ],
        "images": ["image_path"],
        "metadata": {
            "head_bbox": [...],
            "head_bbox_jittered": [...],  // Optional, only if jitter was applied
            "mode": "coord/bbox",
            "inout": 0/1,
            "dataset": "..."
        }
    }

    Args:
        qa_pairs: List of QA pair dictionaries
        max_samples: Maximum number of samples to convert (None for all)

    Returns:
        List of dictionaries in ShareGPT format
    """
    sharegpt_data = []

    # Limit samples if specified
    samples_to_process = qa_pairs[:max_samples] if max_samples else qa_pairs

    for qa_pair in tqdm(samples_to_process, desc="Converting to ShareGPT format"):
        # Construct the question with <image> tag
        # For bbox mode, the image already contains the red box (in future processing)
        # For coord mode, the image is original
        question = qa_pair["question"]

        # Add <image> tag at the beginning of the question
        question_with_image = f"<image>{question}"

        # Convert answer to string (it's already in JSON list format)
        # answer is like: [{"inout": 1, "gaze_point": [x, y]}]
        answer = json.dumps(qa_pair["answer"], ensure_ascii=False)

        # Create ShareGPT format entry
        sharegpt_entry = {
            "conversations": [{"from": "human", "value": question_with_image}, {"from": "gpt", "value": answer}],
            "images": [qa_pair["image"]],  # Single image path
            "metadata": {  # Additional metadata for reference
                "head_bbox": qa_pair["head_bbox"],
                "mode": qa_pair["mode"],
                "inout": qa_pair["inout"],
                "dataset": qa_pair["dataset"],
            },
        }

        # Add jittered bbox to metadata if it exists
        if "head_bbox_jittered" in qa_pair and qa_pair["head_bbox_jittered"] is not None:
            sharegpt_entry["metadata"]["head_bbox_jittered"] = qa_pair["head_bbox_jittered"]

        # Add multiple gaze points to metadata if available (test set)
        if "multi_gaze_points" in qa_pair:
            sharegpt_entry["metadata"]["multi_gaze_points"] = qa_pair["multi_gaze_points"]
            sharegpt_entry["metadata"]["num_annotations"] = qa_pair["num_annotations"]

        # Add person_id to metadata if available
        if "person_id" in qa_pair:
            sharegpt_entry["metadata"]["person_id"] = qa_pair["person_id"]

        # Track which sampling pass produced this entry when multi-sampling is enabled.
        if "sample_iteration" in qa_pair:
            sharegpt_entry["metadata"]["sample_iteration"] = qa_pair["sample_iteration"]
        if "sample_seed" in qa_pair:
            sharegpt_entry["metadata"]["sample_seed"] = qa_pair["sample_seed"]

        sharegpt_data.append(sharegpt_entry)

    return sharegpt_data


def main():
    parser = argparse.ArgumentParser(description="Generate QA pairs for gaze estimation fine-tuning")
    parser.add_argument(
        "--dataset",
        type=str,
        nargs="+",
        default=["all"],
        help="Which dataset(s) to process (e.g., --dataset vat gazefollow)",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val", "test", "both", "all"],
        default="both",
        help="Which split to process (both=train+val, all=train+val+test)",
    )
    parser.add_argument(
        "--mode", type=str, choices=["coord", "bbox", "both"], default="both", help="Coordinate or bounding box mode"
    )
    parser.add_argument(
        "--jitter_bbox", action="store_true", help="Apply bbox jittering for data augmentation (only for train split)"
    )
    parser.add_argument(
        "--target_model",
        type=str,
        choices=["qwen", "default"],
        default="default",
        help='Target model type: "qwen" uses [0,1000] coordinate system, "default" uses [0,1]',
    )

    # Dataset paths
    parser.add_argument(
        "--gazefollow_root",
        type=str,
        default=os.environ.get("GAZEFOLLOW_ROOT", "data/raw/gazefollow_extended"),
        help="GazeFollow dataset root",
    )
    parser.add_argument(
        "--gazefollow_ann",
        type=str,
        default=os.environ.get("GAZE_ANN_ROOT", "data/raw/annotations"),
        help="GazeFollow annotations directory",
    )
    parser.add_argument(
        "--vat_root",
        type=str,
        default=os.environ.get("VAT_IMAGE_ROOT", "data/raw/videoattentiontarget/images"),
        help="VAT dataset root",
    )
    parser.add_argument(
        "--vat_ann",
        type=str,
        default=os.environ.get("GAZE_ANN_ROOT", "data/raw/annotations"),
        help="VAT annotations directory",
    )
    parser.add_argument(
        "--childplay_root",
        type=str,
        default=os.environ.get("CHILDPLAY_ROOT", "data/raw/childplay"),
        help="ChildPlay dataset root",
    )
    parser.add_argument(
        "--childplay_ann",
        type=str,
        default=os.environ.get("GAZE_ANN_ROOT", "data/raw/annotations"),
        help="ChildPlay annotations directory",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to process per dataset/split/mode (for testing)",
    )
    parser.add_argument(
        "--num_sampling",
        type=int,
        default=1,
        help="Number of independent random sampling passes per dataset/split/mode",
    )
    parser.add_argument(
        "--random_seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional random seed list. Sampling pass i uses random_seeds[i-1]. "
        "Must provide at least --num_sampling seeds when set.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output files even if they already exist")

    args = parser.parse_args()
    if args.num_sampling < 1:
        parser.error("--num_sampling must be >= 1")
    try:
        sampling_seeds = resolve_generation_seeds(args.num_sampling, args.random_seeds)
    except ValueError as exc:
        parser.error(str(exc))

    output_name_suffix = f"_sampling{args.num_sampling}"
    sharegpt_dir = "./data"
    os.makedirs(sharegpt_dir, exist_ok=True)

    # Determine which datasets to process
    if "all" in args.dataset:
        datasets_to_process = ["gazefollow", "vat", "childplay"]
    else:
        datasets_to_process = args.dataset

    # Determine which splits to process
    if args.split == "both":
        splits_to_process = ["train", "val"]
    elif args.split == "all":
        splits_to_process = ["train", "val", "test"]
    else:
        splits_to_process = [args.split]

    # Determine which modes to process
    modes_to_process = ["coord", "bbox"] if args.mode == "both" else [args.mode]

    # Datasets that require train-set subsampling (keep every 3rd sample: index 0, 3, 6, ...)
    SUBSAMPLE_DATASETS = {"vat", "childplay"}
    SUBSAMPLE_STEP = 3

    # Stats dict: stats[dataset][split][mode] = {before, after, subsampled}
    stats = {}

    # Process each combination
    for dataset in datasets_to_process:
        stats.setdefault(dataset, {})
        for split in splits_to_process:
            stats[dataset].setdefault(split, {})
            for mode in modes_to_process:
                try:
                    # Only save final ShareGPT outputs in ./data
                    inout_sharegpt_filename = (
                        f"{dataset}_{split}_{mode}_{args.target_model}_inout_sharegpt{output_name_suffix}.json"
                    )
                    gaze_sharegpt_filename = (
                        f"{dataset}_{split}_{mode}_{args.target_model}_gaze_sharegpt{output_name_suffix}.json"
                    )
                    inout_sharegpt_path = os.path.join(sharegpt_dir, inout_sharegpt_filename)
                    gaze_sharegpt_path = os.path.join(sharegpt_dir, gaze_sharegpt_filename)

                    if (
                        (not args.overwrite)
                        and os.path.exists(inout_sharegpt_path)
                        and os.path.exists(gaze_sharegpt_path)
                    ):
                        print(f"⊙ Skipping {dataset} {split} {mode} - ShareGPT files already exist")
                        continue
                    if args.overwrite and (os.path.exists(inout_sharegpt_path) or os.path.exists(gaze_sharegpt_path)):
                        print(f"⊙ Overwriting existing ShareGPT files for {dataset} {split} {mode}")
                    do_subsample = (dataset in SUBSAMPLE_DATASETS) and (split == "train")
                    if args.num_sampling > 1:
                        print(f"⊙ Running {args.num_sampling} sampling passes for {dataset} {split} {mode}")

                    inout_qa_pairs = []
                    gaze_qa_pairs = []
                    before_counts = []
                    after_counts = []

                    for sample_iteration in range(1, args.num_sampling + 1):
                        sample_seed = sampling_seeds[sample_iteration - 1]
                        if sample_seed is not None:
                            set_random_seed(sample_seed)

                        if args.num_sampling > 1 or sample_seed is not None:
                            pass_desc = f"  Sampling pass {sample_iteration}/{args.num_sampling}"
                            if sample_seed is not None:
                                pass_desc += f" [seed={sample_seed}]"
                            print(pass_desc)

                        # Process the dataset — all processors return (inout_pairs, gaze_pairs)
                        if dataset == "gazefollow":
                            current_inout_qa_pairs, current_gaze_qa_pairs = process_gazefollow(
                                args.gazefollow_root,
                                args.gazefollow_ann,
                                split,
                                mode,
                                args.max_samples,
                                args.jitter_bbox,
                                args.target_model,
                            )
                        elif dataset == "vat":
                            current_inout_qa_pairs, current_gaze_qa_pairs = process_vat(
                                args.vat_root,
                                args.vat_ann,
                                split,
                                mode,
                                args.max_samples,
                                args.jitter_bbox,
                                args.target_model,
                            )
                        elif dataset == "childplay":
                            current_inout_qa_pairs, current_gaze_qa_pairs = process_childplay(
                                args.childplay_root,
                                args.childplay_ann,
                                split,
                                mode,
                                args.max_samples,
                                args.jitter_bbox,
                                args.target_model,
                            )

                        before_count = len(current_inout_qa_pairs)

                        # Apply subsampling for vat/childplay train split: keep indices 0, 3, 6, ...
                        if do_subsample:
                            current_inout_qa_pairs = current_inout_qa_pairs[::SUBSAMPLE_STEP]
                            current_gaze_qa_pairs = current_gaze_qa_pairs[::SUBSAMPLE_STEP]
                            print(
                                f"  (Subsampled train set: {before_count} → {len(current_inout_qa_pairs)} "
                                f"[step={SUBSAMPLE_STEP}] on sampling pass {sample_iteration})"
                            )

                        after_count = len(current_inout_qa_pairs)
                        before_counts.append(before_count)
                        after_counts.append(after_count)

                        if args.num_sampling > 1:
                            for qa_pair in current_inout_qa_pairs:
                                qa_pair["sample_iteration"] = sample_iteration
                                if sample_seed is not None:
                                    qa_pair["sample_seed"] = sample_seed
                            for qa_pair in current_gaze_qa_pairs:
                                qa_pair["sample_iteration"] = sample_iteration
                                if sample_seed is not None:
                                    qa_pair["sample_seed"] = sample_seed
                        elif sample_seed is not None:
                            for qa_pair in current_inout_qa_pairs:
                                qa_pair["sample_seed"] = sample_seed
                            for qa_pair in current_gaze_qa_pairs:
                                qa_pair["sample_seed"] = sample_seed

                        inout_qa_pairs.extend(current_inout_qa_pairs)
                        gaze_qa_pairs.extend(current_gaze_qa_pairs)

                    # Record stats for this combination
                    stats[dataset][split][mode] = {
                        "num_sampling": args.num_sampling,
                        "before_subsampling": sum(before_counts),
                        "after_subsampling": sum(after_counts),
                        "subsampled": do_subsample,
                        "subsample_step": SUBSAMPLE_STEP if do_subsample else None,
                    }
                    if args.num_sampling > 1:
                        stats[dataset][split][mode]["before_subsampling_per_sampling"] = before_counts
                        stats[dataset][split][mode]["after_subsampling_per_sampling"] = after_counts
                    if args.random_seeds is not None:
                        stats[dataset][split][mode]["sampling_seeds"] = sampling_seeds

                    # Save only ShareGPT outputs
                    inout_sharegpt = convert_to_sharegpt_format(inout_qa_pairs)
                    with open(inout_sharegpt_path, "w") as f:
                        json.dump(inout_sharegpt, f, indent=2, ensure_ascii=False)
                    print(f"✓ Saved {len(inout_sharegpt)} ShareGPT (inout) entries to {inout_sharegpt_path}")

                    gaze_sharegpt = convert_to_sharegpt_format(gaze_qa_pairs)
                    with open(gaze_sharegpt_path, "w") as f:
                        json.dump(gaze_sharegpt, f, indent=2, ensure_ascii=False)
                    print(f"✓ Saved {len(gaze_sharegpt)} ShareGPT (gaze) entries to {gaze_sharegpt_path}")

                except Exception as e:
                    print(f"✗ Error processing {dataset} {split} {mode}: {str(e)}")
                    import traceback

                    traceback.print_exc()

    # Save sample count statistics to JSON
    stats_path = os.path.join("./qa_generation", f"sample_counts_q2{output_name_suffix}.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Saved sample count statistics to {stats_path}")

    # Print sample count statistics summary
    if stats:
        print("\n" + "=" * 80)
        print(f"{'Dataset':<15} {'Split':<8} {'Mode':<8} {'Sampling':>8} {'Before':>10} {'After':>10} {'Subsampled'}")
        print("-" * 80)
        for ds, splits in stats.items():
            for sp, modes in splits.items():
                for md, info in modes.items():
                    flag = f"✓ (step={info['subsample_step']})" if info["subsampled"] else "-"
                    print(
                        f"{ds:<15} {sp:<8} {md:<8} {info['num_sampling']:>8} {info['before_subsampling']:>10} "
                        f"{info['after_subsampling']:>10} {flag}"
                    )
        print("=" * 80)

    print("\n" + "=" * 80)
    print("QA pairs generation completed!")
    print(f"Output directory: {sharegpt_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
