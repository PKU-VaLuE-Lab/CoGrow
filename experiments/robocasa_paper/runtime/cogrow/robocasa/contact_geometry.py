"""Read-only contact-surface measurements; not enabled by any training adapter.

MuJoCo 3.3.1 requires its native CCD path for reliable distant convex queries:
https://mujoco.readthedocs.io/en/3.3.1/APIreference/APIfunctions.html#mj-geomdistance
This helper refuses an incompatible pipeline instead of changing native physics.
Surface distance is not a replacement for the environment's contact/success test.
"""
import math
import mujoco
import numpy as np


def native_ccd_enabled(model):
    # This installation is MuJoCo 3.3.1, where native CCD is enabled by default.
    bit = getattr(mujoco.mjtDisableBit, 'mjDSBL_NATIVECCD', None)
    if bit is not None:
        return not bool(int(model.opt.disableflags) & int(bit))
    bit = getattr(mujoco.mjtEnableBit, 'mjENBL_NATIVECCD', None)
    if bit is not None:
        return bool(int(model.opt.enableflags) & int(bit))
    return False


def collision_mask_allows(model, first, second):
    # Explicit pairs may override bit masks. Native contact queries themselves
    # use the actual contact list, which remains the authoritative contact flag.
    if any((int(a),int(b)) in ((first,second),(second,first))
           for a,b in zip(model.pair_geom1,model.pair_geom2)):
        return True
    return bool((int(model.geom_contype[first]) & int(model.geom_conaffinity[second]))
                or (int(model.geom_contype[second]) & int(model.geom_conaffinity[first])))


def closest_contact_surface(model, data, source_ids, target_id, cutoff=2.0):
    """Query native geoms without moving bodies or changing collision settings.

Use the native gripper's contact_geoms as source_ids. A capped distance only
establishes distance >= cutoff; it is not an exact distant measurement. This
function does not reproduce body exclusion or contact-margin semantics and
does not infer native contact from a zero/negative returned distance.
"""
    if not native_ccd_enabled(model):
        raise ValueError('Reliable surface query requires native CCD; physics was not changed')
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('cutoff must be finite and positive')
    source_ids = tuple(dict.fromkeys(int(gid) for gid in source_ids))
    if not source_ids or any(not 0 <= gid < model.ngeom for gid in (*source_ids,target_id)):
        raise ValueError('Expected existing native geom ids')
    pairs=[]
    for gid in source_ids:
        if gid == target_id or not collision_mask_allows(model,gid,target_id):
            continue
        segment=np.zeros(6,dtype=np.float64)
        distance=float(mujoco.mj_geomDistance(model,data,gid,int(target_id),float(cutoff),segment))
        if not math.isfinite(distance):
            raise RuntimeError('Non-finite native surface distance')
        measured=distance < cutoff
        # MuJoCo 3.3.1 convex-mesh queries can return DBL_MAX when beyond
        # distmax. Both that sentinel and distmax mean a censored distance.
        raw_distance=distance
        if not measured:
            distance=float(cutoff)
        pairs.append(dict(source_id=gid,source_name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,gid),
                          signed_distance_m=distance,capped=not measured,
                          raw_query_distance_m=raw_distance,
                          fromto=segment.tolist() if measured else None))
    if not pairs:
        raise ValueError('No contact-mask-compatible source geom')
    best=min(pairs,key=lambda row:row['signed_distance_m'])
    return dict(**best,cutoff_m=float(cutoff),pairs=pairs,
                distance_is_native_contact=False)
