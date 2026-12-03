# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any


PERSON_EXPRESSIONS = ("person", "subject", "individual", "human")
PERSONS_EXPRESSIONS = ("people", "subjects", "individuals", "humans")

TWO_PERSON_TEMPLATES = (
    "<persons> whose heads are within the bounding boxes {box1_fmt} and {box2_fmt}",
    "<persons> located at {box1_fmt} and {box2_fmt}",
    "<persons> whose heads are enclosed by the bounding boxes {box1_fmt} and {box2_fmt}",
    "<persons> whose heads are bounded by {box1_fmt} and {box2_fmt}",
    "<persons> whose heads are identified in the regions {box1_fmt} and {box2_fmt}",
)

ONE_PERSON_TEMPLATES = (
    "the <person> whose head is within the bounding box {box_fmt}",
    "the <person> located at {box_fmt}",
    "the <person> whose head is enclosed by the bounding box {box_fmt}",
    "the <person> whose head is bounded by {box_fmt}",
    "the <person> whose head is identified in the region {box_fmt}",
)

LAEO_PROMPT_TEMPLATES = (
    "Are the {people_prompt} in the image looking at each other?",
    "Is there eye contact between the {people_prompt}?",
    "There are {people_prompt} in the image. Do {pair_reference} appear to be making eye contact?",
    "We can see {people_prompt} in the image. Are their gazes directed toward one another?",
    "Are the {people_prompt} mutually looking at each other?",
    "Estimate the probability that the {people_prompt} are engaged in eye contact.",
    "What is the chance that {person1_prompt} and {person2_prompt} are looking at each other?",
    "Is there eye contact between {person1_prompt} and {person2_prompt}?",
    "Do the {people_prompt} appear to be looking at each other?",
    "Would you say the {people_prompt} are making eye contact?",
)

SA_PROMPT_TEMPLATES = (
    "Are the {people_prompt} sharing attention?",
    "Is there shared attention between the {people_prompt}?",
    "There are {people_prompt} in the image. Do {pair_reference} appear to be sharing attention?",
    "We can see {people_prompt} in the image. Are they attending to the same target?",
    "Are the {people_prompt} engaged in shared attention?",
    "Estimate the probability that the {people_prompt} are sharing attention.",
    "What is the chance that {person1_prompt} and {person2_prompt} are sharing attention?",
    "Is there shared attention between {person1_prompt} and {person2_prompt}?",
    "Do the {people_prompt} appear to share attention toward the same object or person?",
    "Would you say the {people_prompt} are sharing attention?",
)

LAH_PROMPT_TEMPLATES = (
    "Is {person1_prompt} looking at {person2_prompt}?",
    "There are {people_prompt} in the image. Does {person1_prompt} appear to be looking at {person2_prompt}?",
    "We can see {people_prompt} in the image. Is {person1_prompt} looking at {person2_prompt}?",
    "Estimate the probability that {person1_prompt} is looking at {person2_prompt}.",
    "What is the chance that {person1_prompt} is looking at {person2_prompt}?",
    "Does {person1_prompt} seem to be looking toward {person2_prompt}?",
    "How likely is it that {person1_prompt} is looking at {person2_prompt}?",
    "Give a probability that {person1_prompt} is looking at {person2_prompt}.",
    "There are {people_prompt} visible in the image. Does {person1_prompt} seem to be looking at {person2_prompt}?",
    "Would you say {person1_prompt} is looking at {person2_prompt}?",
)

TASK_TO_PROMPT_TEMPLATES = {
    "laeo": LAEO_PROMPT_TEMPLATES,
    "lah": LAH_PROMPT_TEMPLATES,
    "sa": SA_PROMPT_TEMPLATES,
}


def _randrange(rng: random.Random | Any, upper: int) -> int:
    return int(rng.randrange(upper))


def _choose(rng: random.Random | Any, items: Sequence[str]) -> tuple[int, str]:
    index = _randrange(rng, len(items))
    return index, items[index]


def _box_to_list(box: Sequence[float]) -> list[float]:
    if hasattr(box, "detach"):
        values = box.detach().cpu().tolist()
    elif hasattr(box, "tolist"):
        values = box.tolist()
    else:
        values = list(box)

    if len(values) != 4:
        raise ValueError(f"Expected 4 box coordinates, got {len(values)}: {values}")

    return [float(value) for value in values]


def format_box_1000(box: Sequence[float]) -> list[int]:
    return [int(float(value) * 1000) for value in _box_to_list(box)]


def _replace_entity_placeholders(template: str, *, person_word: str | None, persons_word: str | None) -> str:
    if "<persons>" in template:
        template = template.replace("<persons>", persons_word or "people")
    if "<person>" in template:
        template = template.replace("<person>", person_word or "person")
    return template


def _render_prompt(
    template: str,
    *,
    person_word: str | None = None,
    persons_word: str | None = None,
    **fields: str | list[int],
) -> str:
    return _replace_entity_placeholders(
        template.format(**fields),
        person_word=person_word,
        persons_word=persons_word,
    )


def _render_people_prompt(
    box1: Sequence[float],
    box2: Sequence[float],
    *,
    rng: random.Random | Any,
    persons_word: str,
) -> tuple[str, int]:
    template_index, template = _choose(rng, TWO_PERSON_TEMPLATES)
    return (
        _render_prompt(
            template,
            box1_fmt=format_box_1000(box1),
            box2_fmt=format_box_1000(box2),
            persons_word=persons_word,
        ),
        template_index,
    )


def _render_person_prompt(
    box: Sequence[float],
    *,
    rng: random.Random | Any,
    person_word: str,
) -> tuple[str, int]:
    template_index, template = _choose(rng, ONE_PERSON_TEMPLATES)
    return (
        _render_prompt(
            template,
            box_fmt=format_box_1000(box),
            person_word=person_word,
        ),
        template_index,
    )


def render_social_prompt(
    task: str,
    box1: Sequence[float],
    box2: Sequence[float],
    *,
    rng: random.Random | Any | None = None,
    return_metadata: bool = False,
) -> str | tuple[str, dict[str, Any]]:
    if task not in TASK_TO_PROMPT_TEMPLATES:
        raise ValueError(f"Unsupported social gaze task: {task}")

    rng = rng or random
    _, persons_word = _choose(rng, PERSONS_EXPRESSIONS)
    _, person1_word = _choose(rng, PERSON_EXPRESSIONS)
    _, person2_word = _choose(rng, PERSON_EXPRESSIONS)
    people_prompt, people_template_index = _render_people_prompt(box1, box2, rng=rng, persons_word=persons_word)
    person1_prompt, person1_template_index = _render_person_prompt(box1, rng=rng, person_word=person1_word)
    person2_prompt, person2_template_index = _render_person_prompt(box2, rng=rng, person_word=person2_word)
    question_template_index, question_template = _choose(rng, TASK_TO_PROMPT_TEMPLATES[task])
    prompt = _render_prompt(
        question_template,
        people_prompt=people_prompt,
        pair_reference=f"these two {persons_word}",
        person1_prompt=person1_prompt,
        person2_prompt=person2_prompt,
    )

    if not return_metadata:
        return prompt

    metadata = {
        "task": task,
        "question_template_index": question_template_index,
        "people_template_index": people_template_index,
        "person1_template_index": person1_template_index,
        "person2_template_index": person2_template_index,
        "persons_word": persons_word,
        "person1_word": person1_word,
        "person2_word": person2_word,
        "pair_direction": "source->target" if task == "lah" else "bidirectional",
    }
    return prompt, metadata
