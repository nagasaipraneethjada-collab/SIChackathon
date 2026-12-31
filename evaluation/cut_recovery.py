import torch


def cut_recovery_time(sal_stitched, sal_alone, cut_idx, tol=0.02, consecutive=3):
    """Frames after a cut until the stitched-video output matches the same shot run alone.

    sal_stitched : (T, 1, H, W) saliency for the full stitched video (shot A then shot B)
    sal_alone    : (T2, 1, H, W) saliency for shot B processed alone from a fresh state
    cut_idx      : index in the stitched video where shot B starts
    tol          : max mean |difference| to count as 'matching'
    consecutive  : how many matching frames in a row are required (proposal: 3)
    Returns the number of frames after the cut before it stays matched (0 = instant),
    or None if it never recovers.
    """
    n = min(sal_stitched.shape[0] - cut_idx, sal_alone.shape[0])
    err = (sal_stitched[cut_idx:cut_idx + n] - sal_alone[:n]).abs().mean(dim=(1, 2, 3))
    ok = err < tol
    for j in range(n - consecutive + 1):
        if bool(ok[j:j + consecutive].all()):
            return j
    return None
