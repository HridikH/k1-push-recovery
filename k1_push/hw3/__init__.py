"""CS 498 HW3 baseline walker: withheld from the public repo.

Every project task starts from the HW3 K1 walking policy. Its reward functions
(`rewards.py`) and reward weights/terms (`solution.py`) are graded coursework, so
they are not published. Code is available on request for reviewers.

To run the project, drop those two files into this folder. Everything that is
ours (push events, curricula, domain randomization, benchmark, checks) lives in
the rest of `k1_push/` and is public.
"""
try:
    from .solution import (CANDIDATE_OMISSIONS, STUDENT_BASELINE_TERMS, STUDENT_TERMS,
                           STUDENT_WEIGHTS, course_env_cfg)
    from . import rewards
except ModuleNotFoundError as err:
    raise ImportError(
        "k1_push/hw3/solution.py and k1_push/hw3/rewards.py are CS 498 HW3 coursework "
        "and are not in the public repo. See k1_push/hw3/__init__.py."
    ) from err
