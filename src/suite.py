"""Score, reconstruct and audit all candidates in one pass over independent groups."""

from common.data import STAGES
from common.execution import map_groups
from common.experts import SharedTrees
from common.validation import compare, summarize
from .run import groups, _predict_group
from .rebuild import _verify_group, check_count
from .check import _audit_group, report_grid


def _combined(files):
    shared = SharedTrees()
    scores = list(summarize(_predict_group(files, shared=shared)))
    model = _verify_group(files, shared=shared)
    grid = _audit_group(files, shared=shared)
    return scores, model, grid, shared.stats


def main():
    batches = list(map_groups(_combined, groups(STAGES)))
    compare(STAGES, (score for scores, _, _, _ in batches for score in scores))
    check_count(model for _, model, _, _ in batches)
    report_grid([entry for _, _, grid, _ in batches for entry in grid])
    fits, hits = (sum(s[k] for _, _, _, s in batches) for k in ("fits", "hits"))
    if fits + hits != 710:
        raise ValueError("unexpected number of CatBoost models")
    print(f"CatBoost fits={fits} cache_hits={hits}")


if __name__ == "__main__":
    main()
