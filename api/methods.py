"""The search methods of the API.

Member 6: to add the CNN, write a function like `classical` below and put it in METHODS
in place of None. Nothing else in the API has to change.

A method gets an RGB image (height, width, 3), a box (x1, y1, x2, y2) in pixels or None,
and the number of items k. It returns the same dictionary as stylematch.pipeline.search:
box, route, garment_type, results (item_id, category, photo, score, inliers).
`inliers` may be None for a method without RANSAC.
"""
from stylematch import pipeline

CATALOGUE = "demo_catalogue"


def classical(image, box, k):
    return pipeline.search(image, box, k, catalogue=CATALOGUE)


METHODS = {
    "classical": classical,
    "resnet": None,  # Member 6: put the function of the fine-tuned ResNet here
}


def match_strength(inliers):
    """A word for the evidence from RANSAC. The limits come from stage 5A on validation:
    15 or more inliers were correct in 90% of the cases, 8 to 14 in 58%, 4 to 7 in 16%.

    "none" does not mean wrong: 74% of the correct photos had no inliers.
    "strong" does not mean right: on the demo catalogue 12 of 19 were correct (stage5b_match_strength.py).
    """
    if not inliers:
        return "none"
    return "strong" if inliers >= 15 else "medium" if inliers >= 8 else "weak"
